"""Honest evaluation sets: held-out data from datasets that training never reads.

The held-out loss of the trainer's own mix comes from the same datasets we train on, so repeats and
near-duplicates can make it fall without the model getting better. This module gives:

  honest_loss_blocks(tok, length, per_set)  loss on never-trained sets, same (block, mask) format as
                                            the trainer's heldout_blocks
  skill_sets(tok, limit)                    multiple-choice quizzes (EQ, logic, math), same
                                            (prompt_ids, choice_token_ids, answer_index) format as
                                            the trainer's multiple_choice
  contaminated(text)                        True if a training row shares a long n-gram with any of
                                            the above (or ARC-Challenge / MMLU test)

Pure Python plus `datasets` and chatfmt (no torch), so it runs anywhere. `python train/honest_eval.py`
builds the decontamination cache and prints its n-gram counts: do that once before a training launch.
"""
import functools
import html
import json
import os
import random
import re
import tempfile
import threading
import time
import zlib
from array import array
from collections import namedtuple
from concurrent.futures import ThreadPoolExecutor

from datasets import load_dataset

from chatfmt import qa_chat, render_chat

# Bump when any set changes: it invalidates the decontamination cache and the cached loss blocks.
VERSION = 3
SEED = 0
LETTERS = "ABCDE"
MAX_ROW_TOKENS = 6144  # as the trainer's render(): a longer chat row is skipped
S1K_POOL, S1K_MAX_CHARS = 30, 20000
# Raw loss sets draw only from this many first documents, all of which are in the decontamination set.
PG19_BOOKS, C4_DOCS, SKYPILE_DOCS = 10, 200, 200

LOSS_SETS = ("gsm8k_test", "math500", "s1k_traces", "counsel_chat", "prontoqa", "folio_val",
             "wikitext_test", "pg19_test", "c4_val", "skypile_zh")
RAW_SETS = ("wikitext_test", "pg19_test", "c4_val", "skypile_zh")
BBH_TASKS = ("logical_deduction_three_objects", "logical_deduction_five_objects",
             "logical_deduction_seven_objects", "formal_fallacies", "web_of_lies")
GROUPS = {"eq": ("emobench_eu", "emobench_ea", "siqa"),
          "logic": ("zebra_mc", "prontoqa_mc", "folio_mc") + tuple(f"bbh_{t}" for t in BBH_TASKS),
          "math": ("aqua_test",)}
QUIZ_SETS = tuple(s for members in GROUPS.values() for s in members)


# ------------------------------------------------------------------------- loading

@functools.lru_cache(maxsize=None)
def _rows(path, config=None, split="test", n=None):
    """Rows of a dataset split (the first n, or all), streamed; retried on dropped connections."""
    for attempt in range(4):
        try:
            ds = load_dataset(path, config, split=split, streaming=True)
            return tuple(ds.take(n) if n else ds)
        except Exception:
            if attempt == 3:
                raise
            time.sleep(10 * (attempt + 1))


def _parallel(jobs):
    """{name: thunk} -> {name: result}, run in threads (the work is downloading)."""
    with ThreadPoolExecutor(max_workers=8) as pool:
        futures = {name: pool.submit(job) for name, job in jobs.items()}
        return {name: future.result() for name, future in futures.items()}


# ------------------------------------------------------------------------ loss sets

def _strip_calc(answer):
    """Drop GSM8K's <<16-3=13>> calculator marks, so the loss does not reward that one format."""
    return re.sub(r"<<[^<>]*>>", "", answer)


def _clean_html(text):
    return html.unescape(re.sub(r"</?[a-zA-Z][^<>]*>", " ", text or "")).strip()


def _counsel():
    """One (question, answer) per counsel-chat question: its most upvoted non-empty answer."""
    best = {}
    for row in _rows("nbertagnolli/counsel-chat", split="train"):
        if not _clean_html(row["answerText"]):
            continue
        key = row["questionID"]
        if key not in best or (row["upvotes"] or 0) > (best[key]["upvotes"] or 0):
            best[key] = row
    out = []
    for row in best.values():
        title, body = _clean_html(row["questionTitle"]), _clean_html(row["questionText"])
        question = title if not body or body == title else f"{title}\n\n{body}"
        out.append((question, _clean_html(row["answerText"])))
    return out


def _s1k_pool():
    """The first S1K_POOL problems whose DeepSeek answer was graded correct and fits a row."""
    pool = []
    for row in _rows("simplescaling/s1K-1.1", split="train"):
        trace, answer = row["deepseek_thinking_trajectory"] or "", row["deepseek_attempt"] or ""
        if row["deepseek_grade"] == "Yes" and trace and answer and len(trace) + len(answer) <= S1K_MAX_CHARS:
            pool.append((row["question"], trace, answer))
            if len(pool) >= S1K_POOL:
                break
    return pool


def _wikitext_articles():
    """wikitext-103-raw test lines joined into articles, with its ' @-@ ' tokenisation undone."""
    articles, lines = [], []
    for row in _rows("Salesforce/wikitext", "wikitext-103-raw-v1", "test"):
        line = row["text"]
        head = line.strip()
        if head.startswith("= ") and not head.startswith("= =") and head.endswith(" =") and lines:
            articles.append("".join(lines))
            lines = []
        lines.append(line.replace(" @-@ ", "-").replace(" @,@ ", ",").replace(" @.@ ", "."))
    articles.append("".join(lines))
    return [a.strip() for a in articles if len(a) > 500]


def _book_window(text):
    """60k characters from inside a Gutenberg book: past the licence header and transcriber notes,
    which are the same across books and would flag every training book as contaminated."""
    start = text.find("*** START OF")
    if start >= 0:
        text = text[text.find("\n", start) + 1:]
    for marker in ("*** END OF", "End of the Project Gutenberg", "End of Project Gutenberg"):
        end = text.find(marker)
        if end > 0:
            text = text[:end]
            break
    return text[min(len(text) // 10, 20000):][:60000].strip()


def _raw_docs(name):
    if name == "wikitext_test":
        return _wikitext_articles()
    if name == "pg19_test":
        return [_book_window(r["text"]) for r in _rows("emozilla/pg19-test", split="test", n=PG19_BOOKS)]
    if name == "c4_val":
        return [r["text"] for r in _rows("allenai/c4", "en", "validation", n=C4_DOCS)]
    return [r["text"] for r in _rows("Skywork/SkyPile-150B", split="train", n=SKYPILE_DOCS)]


def _loss_rows(name):
    """Chat rows ({"text": json}) or, for the raw sets, document strings."""
    if name in RAW_SETS:
        return _raw_docs(name)
    if name == "gsm8k_test":
        return [qa_chat(r["question"], _strip_calc(r["answer"]), reasoning="")
                for r in _rows("openai/gsm8k", "main")]
    if name == "math500":
        return [qa_chat(r["problem"], r["solution"], reasoning="")
                for r in _rows("HuggingFaceH4/MATH-500")]
    if name == "s1k_traces":
        return [qa_chat(q, answer, reasoning=trace) for q, trace, answer in _s1k_pool()]
    if name == "counsel_chat":
        return [qa_chat(q, a, reasoning="") for q, a in _counsel()]
    if name == "prontoqa":
        return [qa_chat(f"{r['context']}\n\n{r['question']}", _pronto_options(r)[_pronto_answer(r)],
                        reasoning="")
                for r in _rows("renma/ProntoQA", split="validation")]
    if name == "folio_val":
        return [qa_chat(_folio_question(r), r["label"], reasoning="")
                for r in _rows("tasksource/folio", split="validation")]
    raise ValueError(f"no loss set {name}")


def honest_loss_rows():
    """{name: rows} for every loss set, in LOSS_SETS order."""
    return _parallel({name: functools.partial(_loss_rows, name) for name in LOSS_SETS})


def honest_loss_blocks(tok, length=512, per_set=20):
    """Fixed blocks per loss set, filled from consecutive rows with EOS after each, exactly like
    the trainer's heldout_blocks: {name: [(token ids, loss mask), ...]}. Chat rows are scored on the
    assistant tokens only, raw documents on every token."""
    out = {}
    for name, rows in honest_loss_rows().items():
        buffer, mbuf, blocks = [], [], []
        for row in rows:
            if isinstance(row, str):
                ids = tok(row, add_special_tokens=False)["input_ids"] + [tok.eos_token_id]
                got = ids, [1] * len(ids)
            else:
                got = render_chat(row["text"], tok)
                if got and len(got[0]) > MAX_ROW_TOKENS:
                    got = None
            if got:
                buffer.extend(got[0])
                mbuf.extend(got[1])
            while len(buffer) >= length and len(blocks) < per_set:
                blocks.append((buffer[:length], mbuf[:length]))
                buffer, mbuf = buffer[length:], mbuf[length:]
            if len(blocks) >= per_set:
                break
        out[name] = blocks
    return out


# --------------------------------------------------------------------- skill quizzes

# question: the text shown above the options. content: the dataset's own text (no wording of ours),
# for decontamination. keep_order: the options have a natural order (True/False, A..E).
Question = namedtuple("Question", "question options answer content lang keep_order")


def _q(question, options, answer, content=None, lang="en", keep_order=True):
    options = [str(o).strip() for o in options]
    return Question(question.strip(), options, answer, content or question, lang, keep_order)


def _match(label, choices):
    return [str(c).strip() for c in choices].index(str(label).strip())


def _pronto_options(row):
    return [re.sub(r"^[A-Z]\)\s*", "", o).strip() for o in row["options"]]


def _pronto_answer(row):
    return LETTERS.index(row["answer"].strip().strip("()"))


def _folio_question(row):
    return (f"Premises:\n{row['premises']}\n\nConclusion: {row['conclusion']}\n"
            "Is the conclusion True, False, or Uncertain given the premises?")


def _emobench_eu():
    out = []
    for r in _rows("SahandSab/EmoBench", "emotional_understanding", "train"):
        ask = (f"{r['subject']}最终会有什么情绪？" if r["language"] == "zh"
               else f"What emotion would {r['subject']} ultimately feel?")
        out.append(_q(f"{r['scenario']}\n\n{ask}", r["emotion_choices"],
                      _match(r["emotion_label"], r["emotion_choices"]), content=r["scenario"],
                      lang=r["language"], keep_order=False))
    return out


def _emobench_ea():
    out = []
    for r in _rows("SahandSab/EmoBench", "emotional_application", "train"):
        response = r["question type"] == "Response"
        who = str(r["subject"]).strip()
        if r["language"] == "zh":
            ask = f"在这种情况下，{who}最有效的{'回应' if response else '做法'}是什么？"
        else:
            who = "me" if who == "I" else who
            ask = (f"In this situation, what is the most effective "
                   f"{'response' if response else 'action'} for {who}?")
        out.append(_q(f"{r['scenario']}\n\n{ask}", r["choices"], _match(r["label"], r["choices"]),
                      content=r["scenario"], lang=r["language"], keep_order=False))
    return out


def _siqa():
    out = []
    for r in _rows("lighteval/siqa", split="validation"):
        text = f"{r['context']}\n\n{r['question']}"
        out.append(_q(text, [r["answerA"], r["answerB"], r["answerC"]], int(r["label"]) - 1,
                      keep_order=False))
    return out


def _zebra():
    # allenai/ZebraLogicBench hides the answers; WildEval/ZebraLogic is the same puzzles with them.
    return [_q(f"{r['puzzle']}\n\nQuestion: {r['question']}", r["choices"],
               _match(r["answer"], r["choices"]), keep_order=False)
            for r in _rows("WildEval/ZebraLogic", "mc_mode", "test")]


def _prontoqa_mc():
    return [_q(f"{r['context']}\n\n{r['question']}", _pronto_options(r), _pronto_answer(r))
            for r in _rows("renma/ProntoQA", split="validation")]


def _folio_mc():
    options = ["True", "False", "Uncertain"]
    return [_q(_folio_question(r), options, _match(r["label"], options),
               content=f"{r['premises']}\n{r['conclusion']}")
            for r in _rows("tasksource/folio", split="validation")]


def _bbh(task):
    out = []
    for r in _rows("lukaemon/bbh", task, "test"):
        text, target = r["input"].strip(), r["target"].strip()
        question, _, listed = text.partition("Options:")
        if task == "web_of_lies":
            options = ["Yes", "No"]
            answer = options.index(target)
        elif task == "formal_fallacies":
            options = ["valid", "invalid"]
            answer = options.index(target)
        else:
            pairs = re.findall(r"^\(([A-Z])\)\s*(.+?)\s*$", listed, re.M)
            options = [o for _, o in pairs]
            answer = [letter for letter, _ in pairs].index(target.strip("()"))
        out.append(_q(question, options, answer, content=question))
    return out


def _aqua():
    return [_q(r["question"], [re.sub(r"^\s*[A-E]\s*\)\s*", "", o) for o in r["options"]],
               LETTERS.index(r["correct"].strip()))
            for r in _rows("deepmind/aqua_rat", "raw", "test")]


_QUIZ_LOADERS = {"emobench_eu": _emobench_eu, "emobench_ea": _emobench_ea, "siqa": _siqa,
                 "zebra_mc": _zebra, "prontoqa_mc": _prontoqa_mc, "folio_mc": _folio_mc,
                 "aqua_test": _aqua,
                 **{f"bbh_{t}": functools.partial(_bbh, t) for t in BBH_TASKS}}


def quiz_questions(sets=None):
    """{set name: [Question, ...]} with every option, in dataset order."""
    names = list(sets or QUIZ_SETS)
    unknown = [n for n in names if n not in _QUIZ_LOADERS]
    if unknown:
        raise ValueError(f"unknown quiz sets {unknown}; choose from {list(QUIZ_SETS)}")
    return _parallel({name: _QUIZ_LOADERS[name] for name in names})


def pick_options(name, index, question):
    """At most five options (the answer plus four others) with a fixed seed. Options with no
    natural order are shuffled, because several sets put the answer in the same place too often."""
    rng = random.Random(f"{SEED}:{name}:{index}")
    order = list(range(len(question.options)))
    if len(order) > len(LETTERS):
        others = [i for i in order if i != question.answer]
        order = sorted(rng.sample(others, len(LETTERS) - 1) + [question.answer])
    if not question.keep_order:
        rng.shuffle(order)
    return [question.options[i] for i in order], order.index(question.answer)


def quiz_items(tok, name, questions, limit=None):
    """[(prompt_ids, choice_token_ids, answer_index, prompt text, Question), ...], a fixed-seed
    sample of `limit` of them."""
    order = list(range(len(questions)))
    random.Random(f"{SEED}:{name}").shuffle(order)
    items = []
    for i in order[:limit]:
        options, answer = pick_options(name, i, questions[i])
        text = questions[i].question + "\n" + "\n".join(f"{l}. {o}" for l, o in zip(LETTERS, options))
        prompt = tok.apply_chat_template(
            [{"role": "user", "content": text + "\nAnswer with only the letter."}],
            tokenize=False, add_generation_prompt=True, enable_thinking=False)
        choices = [tok(l, add_special_tokens=False)["input_ids"][0] for l in LETTERS[:len(options)]]
        items.append((tok(prompt, add_special_tokens=False)["input_ids"], choices, answer,
                      prompt, questions[i]))
    return items


def skill_sets(tok, limit=None, sets=None):
    """{set name: [(prompt_ids, choice_token_ids, answer_index), ...]}."""
    return {name: [item[:3] for item in quiz_items(tok, name, questions, limit)]
            for name, questions in quiz_questions(sets).items()}


# ------------------------------------------------------------------- decontamination
# A training row is dropped if it shares a run of 13 words (Chinese: 20 characters) with any test
# item. Words are lowercased and punctuation is ignored. Test texts shorter than that have no n-gram
# and can't be caught. Hashes are tuple hashes of per-word CRC32s: the same in every process.

WORD_N, CJK_N = 13, 20
# A word is a run of letters and digits. Splitting is done on UTF-8 bytes (several times faster than
# a regex): every ASCII byte that is not a letter or digit becomes a space, after the few non-ASCII
# punctuation marks and spaces have been replaced one by one.
_SEPARATE = bytes(b if b >= 128 or chr(b).isalnum() else 32 for b in range(256))
_NON_ASCII = re.compile(r"[^\x00-\x7f]+")
_CJK = re.compile("[\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff]+")
_MAGIC = 0x444F52594E47  # "DORYNG"
_hashes = None
_lock = threading.Lock()


def _plain(text):
    """A chat row's JSON -> its message texts (its \\n escapes would otherwise glue onto words)."""
    if text.startswith('{"messages"'):
        try:
            return "\n".join(f"{m.get('reasoning_content') or ''}\n{m.get('content') or ''}"
                             for m in json.loads(text)["messages"])
        except (ValueError, KeyError, TypeError, AttributeError):
            pass
    return text


def _grams(units, n):
    return map(hash, zip(*[units[i:] for i in range(n)]))


def _units(text):
    """(CRC32 of each non-Chinese word, code points of the Chinese characters)."""
    text = _plain(text).lower()
    chinese = ""
    if not text.isascii():
        extra = "".join(_NON_ASCII.findall(text))
        chinese = "".join(_CJK.findall(extra))
        if chinese:
            text = _CJK.sub(" ", text)
        for mark in set(extra):
            if not mark.isalnum():
                text = text.replace(mark, " ")
    words = text.encode("utf-8", "replace").translate(_SEPARATE).split()
    return list(map(zlib.crc32, words)), list(map(ord, chinese))


def ngram_hashes(text):
    words, chinese = _units(text)
    out = set(_grams(words, WORD_N))
    out.update(_grams(chinese, CJK_N))
    return out


def cache_path():
    path = os.environ.get("DORY_DECONTAM_CACHE")
    if path:
        return path
    if os.name != "nt" and os.path.isdir("/workspace"):
        return "/workspace/out/decontam_ngrams.bin"
    return os.path.join(tempfile.gettempdir(), "dory_decontam_ngrams.bin")


def _test_texts(name):
    """Every text of one test set that a training row must not repeat."""
    if name == "arc_challenge_test":
        return [" ".join([r["question"]] + list(r["choices"]["text"]))
                for r in _rows("allenai/ai2_arc", "ARC-Challenge")]
    if name == "mmlu_test":
        return [" ".join([r["question"]] + list(r["choices"])) for r in _rows("cais/mmlu", "all")]
    if name == "gsm8k_test_zh":
        # meta-math/GSM8K_zh ships translations of the GSM8K test questions inside its only split
        # ("train"), marked by a `split` column. Training must not read them.
        return [t for r in _rows("meta-math/GSM8K_zh", split="train") if r["split"] == "test"
                for t in (r["question_zh"], _strip_calc(r["answer_zh"] or ""))]
    if name in RAW_SETS:
        return _raw_docs(name)
    if name in _QUIZ_LOADERS:
        return [" ".join([q.content] + q.options) for q in _QUIZ_LOADERS[name]()]
    if name == "gsm8k_test":
        return [t for r in _rows("openai/gsm8k", "main")
                for t in (r["question"], r["answer"], _strip_calc(r["answer"]))]
    if name == "math500":
        return [t for r in _rows("HuggingFaceH4/MATH-500") for t in (r["problem"], r["solution"])]
    if name == "s1k_traces":  # every question; traces only for the rows the loss set can use
        return ([r["question"] for r in _rows("simplescaling/s1K-1.1", split="train")]
                + [t for _, trace, answer in _s1k_pool() for t in (trace, answer)])
    if name == "counsel_chat":
        return [t for pair in _counsel() for t in pair]
    if name == "prontoqa":
        return [f"{r['context']}\n\n{r['question']}" for r in _rows("renma/ProntoQA", split="validation")]
    if name == "folio_val":
        return [f"{r['premises']}\n{r['conclusion']}" for r in _rows("tasksource/folio", split="validation")]
    raise ValueError(f"no test texts for {name}")


DECONTAM_SETS = LOSS_SETS + QUIZ_SETS + ("gsm8k_test_zh", "arc_challenge_test", "mmlu_test")


def _build(path):
    texts = _parallel({name: functools.partial(_test_texts, name) for name in DECONTAM_SETS})
    total, counts = set(), {}
    for name, items in texts.items():
        mine = set()
        short = 0
        for text in items:
            got = ngram_hashes(text)
            short += not got
            mine |= got
        counts[name] = {"texts": len(items), "ngrams": len(mine), "too_short": short}
        total |= mine
    counts["total_unique"] = len(total)
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    mask = (1 << 64) - 1
    packed = array("Q", [_MAGIC, VERSION, hash((1, 2, 3)) & mask, len(total)])
    packed.extend(h & mask for h in total)
    for target, data in ((path + ".json", json.dumps(counts, indent=1).encode()), (path, packed.tobytes())):
        tmp = f"{target}.{os.getpid()}"
        with open(tmp, "wb") as f:
            f.write(data)
        os.replace(tmp, target)
    return total


def _read(path):
    """The cached set, or None if missing, truncated or written by another version."""
    try:
        with open(path, "rb") as f:
            data = f.read()
        signed = array("q")  # same 8 bytes as the uint64 written, read back as hash() returns them
        signed.frombytes(data)
    except (OSError, ValueError):
        return None
    if len(signed) < 4 or list(signed[:3]) != [_MAGIC, VERSION, hash((1, 2, 3))] \
            or signed[3] != len(signed) - 4:
        return None
    return set(signed[4:])


def _load():
    global _hashes
    with _lock:
        if _hashes is None:
            path = cache_path()
            _hashes = _read(path)
            if _hashes is None:
                _hashes = _build(path)
    return _hashes


def contaminated(text):
    """True if the text shares any long n-gram with a test set. The first call loads the cached
    set, or builds it (downloads the test sets; raises rather than letting rows through)."""
    if not text:
        return False
    hashes = _hashes if _hashes is not None else _load()
    words, chinese = _units(text)
    if not hashes.isdisjoint(_grams(words, WORD_N)):
        return True
    return bool(chinese) and not hashes.isdisjoint(_grams(chinese, CJK_N))


def decontam_report():
    """Print how many n-grams each test set contributes; returns the counts."""
    _load()
    try:
        with open(cache_path() + ".json", encoding="utf-8") as f:
            counts = json.load(f)
    except (OSError, ValueError):
        _build(cache_path())
        with open(cache_path() + ".json", encoding="utf-8") as f:
            counts = json.load(f)
    print(f"{'test set':40s}{'texts':>8s}{'n-grams':>10s}{'too short':>11s}")
    for name, c in counts.items():
        if name != "total_unique":
            print(f"{name:40s}{c['texts']:8d}{c['ngrams']:10d}{c['too_short']:11d}")
    print(f"total unique n-grams: {counts['total_unique']}")
    return counts


if __name__ == "__main__":
    decontam_report()
    print(f"cache: {cache_path()}", flush=True)
    os._exit(0)  # streaming-dataset threads can keep the interpreter alive
