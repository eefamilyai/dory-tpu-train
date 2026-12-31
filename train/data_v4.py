"""DORY_MIX=v4 training data (2026-12-31): no repeats, held-out split by group, exact resume.

A source is a list of parts (one dataset, config or split each). Per source and per rank:
  - parts are mixed by a seeded weighted sampler; a part that runs out is dropped, never restarted;
  - every row has a group key (same question, theory or problem). group_hash % 1000 < 10 is held out
    and never trained on; group_hash % world picks the one rank that may see the group; at most `cap`
    rows of a group are used per part, and exact duplicates are dropped within a source;
  - rows that honest_eval.contaminated() flags (overlap with a test set) are dropped;
  - each part streams in a fixed seeded order, so state() (rows read per part) is enough to resume
    at the row where the save was made.
Chat sources give {"text": chat JSON} rows (chatfmt: loss on the assistant tokens only), raw sources
plain text. Pure Python plus `datasets` and chatfmt (no torch), so it runs anywhere.
"""
import collections
import hashlib
import io
import itertools
import json
import os
import random
import re
import time
from bisect import bisect_right
from concurrent.futures import ThreadPoolExecutor

from datasets import load_dataset

from chatfmt import messages_chat, qa_chat, render_chat, split_think, turns_chat

SEED = 4                    # changing it changes every part's row order (and breaks resume)
BUFFER = 1000               # shuffle buffer, rows
HELDOUT_PERMILLE = 10       # groups with hash % 1000 < this are never trained on
MAX_CHAT_TOKENS = 6144      # a longer chat row is skipped (a trace cut off before its answer)
# A chat row this long is surely over MAX_CHAT_TOKENS: it is dropped before it can use up its
# group's place (many datasets hold several solutions per problem, some of them short enough).
MAX_CHAT_CHARS = 30000
RESERVE_BLOCKS = int(os.environ.get("DORY_V4_RESERVE", "48"))  # blocks each source keeps ahead
MAX_BAD = 5000              # this many empty or unrenderable rows in a row: the mapper is broken
MAX_STREAM_FAILS = 20       # consecutive failed reopens (about 30 minutes) before a part is given up
FIELDS = ("resume_at", "rows_read", "selected", "capped", "heldout", "dup", "empty", "long", "contaminated", "unrendered")


class MapperError(Exception):
    """A row the mapper can't handle: a wrong column or format, never retried."""


# ------------------------------------------------------------------------- JSON reader fix

MAX_JSON_ROW_BYTES = 990_000        # pyarrow 27 parses rows up to 999,898 bytes, whatever the block
MAX_WHOLE_FILE_CHARS = 256 << 20    # the biggest file the whole-file JSON fallback may load


def _cut(value, cap):
    if isinstance(value, str):
        return value[:cap]
    if isinstance(value, list):
        return [_cut(v, cap) for v in value[:cap]]
    if isinstance(value, dict):
        return {k: _cut(v, cap) for k, v in value.items()}
    return value


def _shorten(line):
    """A JSON-lines row cut to MAX_JSON_ROW_BYTES: same keys, long strings and lists cut off."""
    row, cap = json.loads(line), 200_000
    while True:
        out = json.dumps(_cut(row, cap), ensure_ascii=False).encode("utf-8", "replace")
        if len(out) <= MAX_JSON_ROW_BYTES or cap <= 1:
            return out
        cap //= 2


def _patch_json_reader():
    """datasets' streaming JSON reader on pyarrow 27 (the TPU VM, 2026-12-31).

    pyarrow 27 fails on any row of about 1 MB or more ("CAPACITY: This parser can't support a
    document that big"). datasets does not retry that error and goes to its fallback: the whole file
    through pandas. On AM-Thinking code.jsonl and codeparrot one process grew past 200 GB and was
    OOM-killed. So: shorten the rows that are too long (the row count, and with it the resume
    position, stays the same), read each chunk as one block, and bound the fallback."""
    try:
        import pyarrow.json as paj
        from datasets.packaged_modules.json import json as builder
    except ImportError:
        return
    if not (hasattr(builder, "paj") and hasattr(builder, "pandas_read_json")):
        print("data: WARNING: this datasets version has another JSON reader, the fix is not applied",
              flush=True)
        return

    class Reader:
        """pyarrow.json for JSON-lines chunks (each an io.BytesIO) with over-long rows shortened."""

        def __getattr__(self, name):
            return getattr(paj, name)

        def read_json(self, source, read_options=None, **kwargs):
            data = source.getvalue()
            if len(data) > MAX_JSON_ROW_BYTES and not data.startswith(b"["):
                lines = data.split(b"\n")
                if max(map(len, lines)) > MAX_JSON_ROW_BYTES:
                    data = b"\n".join(x if len(x) <= MAX_JSON_ROW_BYTES else _shorten(x) for x in lines)
            options = paj.ReadOptions(block_size=len(data) + 1)
            return paj.read_json(io.BytesIO(data), read_options=options, **kwargs)

    whole_file = builder.pandas_read_json

    def bounded(f, **kwargs):
        data = f.read(MAX_WHOLE_FILE_CHARS + 1)
        if len(data) > MAX_WHOLE_FILE_CHARS:
            raise ValueError("file too big for the whole-file JSON fallback")
        return whole_file(io.StringIO(data), **kwargs)

    builder.paj, builder.pandas_read_json = Reader(), bounded


_patch_json_reader()


def _patch_parquet_reader():
    """A data process holds all 65 parts open at once. datasets reads each parquet stream a whole row
    group at a time, pre-buffered: one process then needs over 80 GB. Read 200 rows at a time and
    don't pre-buffer: 48 GB (measured 2026-12-31). The rows and their order stay the same."""
    try:
        import pyarrow.dataset as pads
        from datasets.packaged_modules.parquet import parquet as builder
        original = builder.Parquet._generate_tables
    except (ImportError, AttributeError):
        return

    def slim(self, *args, **kwargs):
        self.config.batch_size = self.config.batch_size or 200
        if self.config.fragment_scan_options is None:
            self.config.fragment_scan_options = pads.ParquetFragmentScanOptions(
                pre_buffer=False, use_buffered_stream=True, buffer_size=4 << 20)
        return original(self, *args, **kwargs)

    builder.Parquet._generate_tables = slim


_patch_parquet_reader()


# ------------------------------------------------------------------------- group keys

_DIGITS = re.compile(r"\d")
_DROPPED = re.compile(r"[^\w\s]|_")


def normalise(text):
    """Lowercase, every digit -> "0", only letters, digits and CJK kept, whitespace collapsed."""
    return " ".join(_DROPPED.sub("", _DIGITS.sub("0", (text or "").lower())).split())


def hash64(text):
    return int.from_bytes(hashlib.md5(text.encode("utf-8", "replace")).digest()[:8], "big")


def _messages(row):
    return json.loads(row["text"])["messages"]


def first_user_key(row):
    """Default for chat sources: the first user message."""
    return next((m["content"] for m in _messages(row) if m["role"] == "user"), row["text"])


def all_user_key(row):
    """For dialogues: thousands open with the same "hi", so all the user turns together."""
    return "\n".join(m["content"] for m in _messages(row) if m["role"] == "user")


def head_key(row):
    """Default for raw sources: the first 400 characters."""
    return row["text"][:400]


def group_column(row):
    """The group the mapper chose (a theory, the original question, ...)."""
    return row["group"]


def code_key(row):
    """Source files often share a licence header and imports: key on the 400 characters after them."""
    lines, i, quote = row["text"].split("\n"), 0, None
    while i < len(lines):
        line = lines[i].strip()
        if quote:
            quote = None if quote in line else quote
        elif line.startswith(('"""', "'''")):
            quote = None if line[:3] in line[3:] else line[:3]
        elif line and not line.startswith(("#", "import ", "from ")):
            break
        i += 1
    rest = "\n".join(lines[i:])[:400]
    return rest if len(rest) >= 100 else row["text"]


def is_heldout(group_hash):
    return group_hash % 1000 < HELDOUT_PERMILLE


# ------------------------------------------------------------------------- mappers
# Each returns {"text": ...} and optionally "group". An empty text means "skip this row".

_SKIP = {"text": ""}
_CALC = re.compile(r"<<[^<>]*>>")  # GSM8K's <<48/2=24>> calculator marks


def _qa(question, answer, reasoning="", group=""):
    return dict(qa_chat(question, answer, reasoning=reasoning), group=group or "")


def _traced(question, solution):
    """An answer carrying its own "<think>...</think>" trace (the opening tag may be missing)."""
    if solution and "<think>" in solution and "</think>" not in solution:
        return _SKIP  # cut off inside the trace
    return qa_chat(question, solution)


def traced_messages(row):
    msgs = row.get("messages") or []
    if any(m.get("role") == "assistant" and "<think>" in (m.get("content") or "")
           and "</think>" not in m["content"] for m in msgs):
        return _SKIP
    return messages_chat(row)


def omr_map(row):
    return _traced(row["problem"], row["generated_solution"])


def deepmath_map(row):
    question, trace, final = row["question"], row["r1_solution_1"], (row["final_answer"] or "").strip()
    if not trace:
        return _SKIP
    if "</think>" in trace:
        return qa_chat(question, trace)
    if not final:
        return _SKIP
    return qa_chat(question, f"\\boxed{{{final}}}", reasoning=trace.replace("<think>", ""))


def science_map(row):
    return _traced(row["input"], row["output"])


def code_trace_map(row):
    """OpenCodeReasoning, as the v3 code_chat: the trace and answer, plus the solution if missing."""
    answer = row.get("output") or ""
    if "<think>" in answer and "</think>" not in answer:
        return _SKIP
    if row.get("solution") and row["solution"] not in answer:
        answer = f"{answer}\n\n{row['solution']}"
    return qa_chat(row.get("input"), answer)


def glaive_map(row):
    return _traced(row["prompt"], row["response"])


_ANSWER_TAG = re.compile(r"</?answer>")


def am_map(row):
    """AM-Thinking: the human turn and the final assistant turn; system prompt and tags dropped."""
    said = {}
    for turn in row["conversations"]:
        role = turn.get("from") or turn.get("role")
        said[role] = turn.get("value") or turn.get("content") or ""
    question = said.get("human") or said.get("user")
    answer = said.get("assistant") or said.get("gpt") or ""
    if "<think>" in answer and "</think>" not in answer:
        return _SKIP
    trace, final = split_think(answer)
    return qa_chat(question, _ANSWER_TAG.sub("", final), reasoning=trace)


def natural_map(row):
    responses = row.get("responses") or []
    return _qa(row["question"], responses[0]["response"] if responses else "")


def proofwriter_map(row):
    proof = (row.get("allProofs") or "").strip()
    answer = f"{proof}\n\nAnswer: {row['answer']}" if proof else f"Answer: {row['answer']}"
    return _qa(f"{row['theory']}\n\nQuestion: {row['question']}", answer, group=row["theory"])


def logi_glue_map(row):
    context = row.get("context") or ""
    question = row.get("input") or f"Context: {context}\nQuestion: {row.get('question', '')}"
    proof, answer = (row.get("proof") or "").strip(), row["answer_text"]
    if not str(answer).strip():
        return _SKIP
    # the theory or premise without the statement asked about it: those come in many variants
    shared = context.split("statement:")[0].split("hypothesis:")[0]
    return _qa(question, f"{proof}\n\nAnswer: {answer}" if proof else f"Answer: {answer}",
               group=shared if len(shared) > 20 else context or question)


_FLD_LABEL = {"PROVED": "proved", "DISPROVED": "disproved", "UNKNOWN": "unknown"}


def fld_map(row):
    proofs = row.get("proofs") or []
    steps = "\n".join(s.strip() for s in (proofs[0] if proofs else "").split(";") if s.strip())
    label = _FLD_LABEL[row["proof_label"]]
    question = (f"{row['context']}\n\nHypothesis: {row['hypothesis']}\n"
                "Using only these sentences, is the hypothesis proved, disproved, or unknown?")
    return _qa(question, f"{steps}\n\nAnswer: {label}" if steps else f"Answer: {label}")


def knights_map(row):
    steps = [row["cot_head"]] + list(row["cot_repeat_steps"]) + [row["cot_foot"]]
    return _qa(row["quiz"], "\n".join(s for s in steps if s) + f"\n\nAnswer: {row['solution_text']}")


def krynex_map(row):
    return qa_chat(row["problem"], f"Answer: {row['answer']}", reasoning=row.get("reasoning") or "")


def plain_map(row):
    return {"text": row.get("text") or ""}


def orca_map(row):
    return _qa(row["question"], row["answer"])


def metamath_map(row):
    return _qa(row["query"], row["response"], group=row["original_question"])


def gsm8k_map(row):
    return _qa(row["question"], _CALC.sub("", row["answer"]))


def gsm8k_zh_map(row):
    # grouped by the English question, so it is held out together with GSM8K and MetaMath
    return _qa(row["question_zh"], _CALC.sub("", row["answer_zh"] or ""), group=row["question"])


def calc_ape_map(row):
    equation, result = (row.get("equation") or "").strip(), str(row.get("result") or "").strip()
    if not equation or not result:
        return _SKIP
    return _qa(row["question_chinese"], f"列式：{equation}\n答案：{result}")


def empathetic_map(row):
    return turns_chat([(x.get("role"), x.get("content")) for x in row.get("conversations") or []])


def prosocial_map(row):
    return _qa(row["context"], row["response"])


def mentalchat_map(row):
    return _qa(row["input"], row["output"])


def augesc_map(row):
    turns = json.loads(row["text"])
    return turns_chat([({"usr": "user", "sys": "assistant"}.get(who), said) for who, said in turns])


def nart_map(row):
    return turns_chat([({"human": "user", "gpt": "assistant"}.get(x.get("from")), x.get("value"))
                       for x in row.get("conversations") or []])


def cpsycoun_map(row):
    turns = []
    for user, reply in row.get("history") or []:
        turns += [("user", user), ("assistant", reply)]
    last = "\n".join(x for x in (row.get("instruction"), row.get("input")) if x)
    return turns_chat(turns + [("user", last), ("assistant", row.get("output"))])


def exploretom_map(row):
    story = row["infilled_story"]
    return _qa(f"{story}\n\n{row['question']}", row["expected_answer"], group=story)


def emotions_map(names):
    def fn(row):
        labels = ", ".join(names[i] for i in row["labels"])
        return _qa(f"Which emotions does this message express?\n\n{row['text']}", f"Emotions: {labels}")
    return fn


def zh_distill_map(row):
    return qa_chat(row["input"], row["content"], reasoning=row.get("reasoning_content") or "")


def cqia_map(row):
    question = "\n".join(x for x in (row.get("instruction"), row.get("input")) if x)
    return _qa(question, row.get("output"))


def wiki_map(row):
    return {"text": f"{row['title']}\n\n{row['text']}"}


def book_map(row):
    """Project Gutenberg book: licence header and trailer dropped, one 60k-character window."""
    text = row.get("text") or ""
    start = text.find("*** START OF")
    text = text[text.find("\n", start) + 1:] if start >= 0 else text[1500:]
    for marker in ("*** END OF", "End of the Project Gutenberg", "End of Project Gutenberg"):
        end = text.find(marker)
        if end > 0:
            text = text[:end]
            break
    offset = (hash64(str(row.get("id", ""))) % (len(text) - 60000)) if len(text) > 60000 else 0
    return {"text": text[offset:offset + 60000].strip()}


def content_map(row):
    return {"text": row.get("content") or ""}


# ------------------------------------------------------------------------- loaders

def mapped(ds, fn):
    """ds -> {"text", "group"} rows; a mapper exception becomes MapperError."""
    def wrapped(row):
        try:
            out = fn(row)
            return {"text": out.get("text") or "", "group": out.get("group") or ""}
        except Exception as error:
            raise MapperError(f"{type(error).__name__}: {error}; columns {sorted(row)}") from error
    return ds.map(wrapped, remove_columns=ds.column_names)


def hub(path, fn, config=None, split="train", where=None, **kw):
    """Zero-arg loader of one streaming dataset, mapped."""
    def load():
        ds = load_dataset(path, config, split=split, streaming=True, **kw)
        if where:
            ds = ds.filter(where)
        return mapped(ds, fn)
    return load


AM_REPO = "datasets/a-m-team/AM-Thinking-v1-Distilled"


def _am_rows(files):
    """The turns of every row of AM-Thinking's JSON-lines files, one line at a time (bounded memory)."""
    from huggingface_hub import HfFileSystem
    fs = HfFileSystem()
    for path in files:
        with fs.open(path, "rb", block_size=8 << 20) as f:
            tail = b""
            while True:
                chunk = f.read(8 << 20)
                lines = (tail + chunk).split(b"\n")
                tail = lines.pop() if chunk else b""
                for line in lines:
                    if line.strip():
                        turns = json.loads(line).get("conversations") or []
                        yield {"conversations": [{"from": t.get("from"), "value": t.get("value")}
                                                 for t in turns]}
                if not chunk:
                    break


def _am_thinking():
    """Not through load_dataset: its files are 1-15 GB and differ in their nested "info" columns, which
    the JSON reader can neither cast (schema error) nor, on pyarrow 27, fall back from in bounded
    memory. One file is one shard, so shuffle() orders the files and mixes rows in its buffer."""
    def load():
        from datasets import Features, IterableDataset, Value
        from huggingface_hub import HfFileSystem
        files = sorted(HfFileSystem().glob(f"{AM_REPO}/*.jsonl"))
        if not files:
            raise OSError(f"no .jsonl files found in {AM_REPO}")
        features = Features({"conversations": [{"from": Value("string"), "value": Value("string")}]})
        ds = IterableDataset.from_generator(_am_rows, features=features, gen_kwargs={"files": files})
        return mapped(ds, am_map)
    return load


def _go_emotions():
    ds = load_dataset("google-research-datasets/go_emotions", "simplified", split="train", streaming=True)
    return mapped(ds, emotions_map(ds.features["labels"].feature.names))


class Part:
    """weight: the part's share of its source, set to its usable size in millions of tokens (table()
    cuts it to what the whole source needs in one run). row_tokens: typical rendered tokens per drawn
    row. Rows are drawn with probability weight / row_tokens, so each part's token share follows its
    weight and parts that can run out do so at about the same time."""

    def __init__(self, name, load, weight, row_tokens=1, limit=None, key=None, cap=1, passes=1):
        self.name, self.load, self.weight, self.row_tokens = name, load, weight, row_tokens
        self.limit, self.key, self.cap, self.passes = limit, key, cap, passes


# ------------------------------------------------------------------------- the v4 table

SHARES = [
    # distilled reasoning traces 25%
    ("nemo_chat", 0.06), ("d_math", 0.08), ("d_science", 0.04), ("d_code", 0.04), ("d_general", 0.03),
    # logic 25%
    ("logic", 0.25),
    # math 19%
    ("math", 0.07), ("math_sft", 0.10), ("zh_math", 0.02),
    # EQ 10%
    ("eq", 0.04), ("eq_counsel", 0.04), ("eq_social", 0.02),
    # Chinese 7%
    ("zh_distill", 0.03), ("zh_chat", 0.01), ("zh_web", 0.02), ("zh_wiki", 0.01),
    # everything else 14%
    ("web", 0.04), ("wiki", 0.01), ("books", 0.01), ("teach", 0.03), ("code", 0.03), ("chat", 0.02),
]
assert abs(sum(s for _, s in SHARES) - 1) < 1e-9, sum(s for _, s in SHARES)
RUN_MTOK = 880  # one 20-hour run at about 12k tokens/s, in millions of tokens
CHAT_SOURCES = {"nemo_chat", "d_math", "d_science", "d_code", "d_general", "logic", "math_sft",
                "zh_math", "eq", "eq_counsel", "eq_social", "zh_distill", "zh_chat", "chat"}
GATED_SOURCES = {"nemo_chat"}  # needs the owner's acceptance on Hugging Face and HF_TOKEN


def _nemo(split, row_tokens):
    return Part(split, hub("nvidia/Nemotron-Post-Training-Dataset-v2", messages_chat, split=split),
                1000, row_tokens)


def _logi(config, usable, row_tokens):
    return Part(config, hub("logicreasoning/logi_glue", logi_glue_map, config), usable, row_tokens,
                key=group_column, cap=2)


def _knights(people, usable, row_tokens):
    return Part(f"knights_{people}",
                hub("K-and-K/knights-and-knaves", knights_map, "train", split=f"{people}ppl"),
                usable, row_tokens)


def _finemath(config):
    return Part(config, hub("HuggingFaceTB/finemath", plain_map, config), 10000, 1600)


def _cqia(config, usable, row_tokens):
    return Part(config, hub("m-a-p/COIG-CQIA", cqia_map, config), usable, row_tokens)


def _cosmopedia(config, usable, row_tokens):
    return Part(config, hub("HuggingFaceTB/cosmopedia", plain_map, config), usable, row_tokens)


def _parts():
    """{source: [Part, ...]}. The two numbers are usable Mtok (rows left after grouping, caps, limits
    and the length limit, times tokens per row) and tokens per row, both estimated on 2026-12-31
    (docs/RESEARCH.md 4.11)."""
    return {
        "nemo_chat": [_nemo("chat", 1150), _nemo("math", 780), _nemo("code", 1490), _nemo("stem", 425)],
        "d_math": [
            Part("openmath", hub("nvidia/OpenMathReasoning", omr_map, "default", split="cot"), 600, 2000),
            Part("openr1", hub("open-r1/OpenR1-Math-220k", traced_messages, "default"), 205, 2200),
            Part("deepmath", hub("zwhe99/DeepMath-103K", deepmath_map), 270, 2650),
        ],
        "d_science": [
            Part("openscience", hub("nvidia/OpenScience", science_map, "OS-Q3-235B-4"), 120, 1525),
            Part("mot_science", hub("open-r1/Mixture-of-Thoughts", traced_messages, "science"), 105, 1700),
        ],
        "d_code": [
            Part("opencode", hub("nvidia/OpenCodeReasoning", code_trace_map, "split_0", split="split_0"),
                 58, 2050),
            Part("mot_code", hub("open-r1/Mixture-of-Thoughts", traced_messages, "code"), 63, 2400),
        ],
        "d_general": [
            Part("glaive", hub("glaiveai/reasoning-v1-20m", glaive_map), 446, 1490, limit=300000),
            Part("am_thinking", _am_thinking(), 1500, 1980),
            Part("natural", hub("facebook/natural_reasoning", natural_map), 171, 856, limit=200000),
        ],
        "logic": [
            Part("proofwriter", hub("tasksource/proofwriter", proofwriter_map), 31.6, 359,
                 key=group_column, cap=2),
            _logi("logiQA", 1.6, 214), _logi("logicNLI", 0.52, 327), _logi("cluttr", 1.0, 103),
            _logi("abduction_animal", 1.65, 358), _logi("alpha_nli", 3.5, 100), _logi("anli", 3.2, 152),
            _logi("adv", 0.23, 105),
            Part("fld", hub("hitachi-nlp/FLD.v2", fld_map, "default"), 11.1, 371),
            Part("fld_star", hub("hitachi-nlp/FLD.v2", fld_map, "star"), 15.4, 512),
            _knights(2, 0.048, 239), _knights(3, 0.33, 330), _knights(4, 0.42, 420),
            _knights(5, 0.51, 510), _knights(6, 0.62, 620), _knights(7, 0.73, 730),
            _knights(8, 0.845, 845),
            Part("krynex", hub("KrynexLabs/KrynexAI-Math-Logic-Reasoning-55k", krynex_map,
                               where=lambda row: row.get("subcategory") == "logic"), 0.97, 297),
        ],
        "math": [_finemath("finemath-4plus"), _finemath("infiwebmath-4plus")],
        "math_sft": [
            Part("orca", hub("microsoft/orca-math-word-problems-200k", orca_map), 41, 261),
            Part("metamath", hub("meta-math/MetaMathQA", metamath_map), 10.2, 243, key=group_column, cap=3),
            Part("gsm8k", hub("openai/gsm8k", gsm8k_map, "main"), 1.3, 172),
        ],
        "zh_math": [
            # its one split also holds the 1,319 GSM8K test questions translated (column "split")
            Part("gsm8k_zh", hub("meta-math/GSM8K_zh", gsm8k_zh_map,
                                 where=lambda row: row["split"] == "train"), 1.5, 198, key=group_column),
            Part("calc_ape", hub("MU-NLPC/Calc-ape210k", calc_ape_map, "default"), 15.5, 87),
        ],
        "eq": [
            Part("empathetic", hub("Estwld/empathetic_dialogues_llm", empathetic_map), 2.1, 109,
                 key=all_user_key),
            Part("prosocial", hub("allenai/prosocial-dialog", prosocial_map), 7.8, 65),
        ],
        "eq_counsel": [
            Part("mentalchat", hub("ShenLab/MentalChat16K", mentalchat_map), 7.4, 468),
            Part("augesc", hub("thu-coai/augesc", augesc_map), 44, 676, key=all_user_key),
            Part("nart", hub("jerryjalapeno/nart-100k-synthetic", nart_map), 36.5, 912, limit=40000,
                 key=all_user_key),
            Part("cpsycoun", hub("CAS-SIAT-XinHai/CPsyCoun", cpsycoun_map), 2.2, 699, key=all_user_key),
        ],
        "eq_social": [
            Part("exploretom", hub("facebook/ExploreToM", exploretom_map), 0.45, 365,
                 key=group_column, cap=2),
            Part("go_emotions", _go_emotions, 2.0, 47),
        ],
        "zh_distill": [
            Part("deepseek_zh", hub("Congliu/Chinese-DeepSeek-R1-Distill-data-110k", zh_distill_map),
                 190, 1750),
        ],
        "zh_chat": [
            _cqia("wiki", 7.7, 727), _cqia("finance", 22.9, 2028), _cqia("exam", 4.8, 995),
            _cqia("douban", 4.5, 1475), _cqia("coig_pc", 1.2, 395), _cqia("chinese_traditional", 0.17, 156),
            _cqia("zhihu", 4.8, 858),
        ],
        "zh_web": [Part("fineweb_zh", hub("opencsg/Fineweb-Edu-Chinese-V2.1", plain_map), 100000, 1000)],
        "zh_wiki": [Part("wikipedia_zh", hub("wikimedia/wikipedia", wiki_map, "20231101.zh"), 1400, 1025)],
        "web": [Part("fineweb_edu", hub("HuggingFaceFW/fineweb-edu", plain_map, "sample-10BT"), 10000, 1200)],
        "wiki": [Part("wikipedia_en", hub("wikimedia/wikipedia", wiki_map, "20231101.en"), 4000, 630)],
        "books": [Part("gutenberg", hub("manu/project_gutenberg", book_map, split="en"), 860, 14000)],
        "teach": [_cosmopedia("khanacademy", 15.8, 655), _cosmopedia("openstax", 100, 795),
                  _cosmopedia("stories", 2700, 546)],
        # one codeparrot JSON file has a row longer than pyarrow's default 10 MB read block
        "code": [Part("codeparrot", hub("codeparrot/codeparrot-clean", content_map, chunksize=64 << 20),
                      10000, 2230, key=code_key)],
        "chat": [Part("ultrachat", hub("HuggingFaceH4/ultrachat_200k", messages_chat, split="train_sft"),
                      255, 1227)],
    }


def table():
    """_parts() with each weight cut to what its source needs in one run: a set bigger than that
    can't run out, so the largest ones don't need to crowd out the others."""
    parts = _parts()
    for name, share in SHARES:
        for part in parts[name]:
            part.weight = min(part.weight, share * RUN_MTOK)
    # DORY_V4_PASSES=eq,logic,...: those sources' parts may be read twice before they are used up
    for name in filter(None, os.environ.get("DORY_V4_PASSES", "").split(",")):
        for part in parts[name]:
            part.passes = max(part.passes, 2)
    return parts


# ------------------------------------------------------------------------- reading

class _PartRun:
    """One part's position on one rank: its stream, group counts and counters."""

    def __init__(self, source, part, raw):
        self.source, self.part = source, part
        self.key = part.key or (head_key if raw else first_user_key)
        self.it, self.done = None, False
        self.rows_read = 0      # rows pulled from the stream (all passes), skipped ones included
        self.pass_no, self.pass_start = 0, 0
        self.groups = {}
        self.stats = collections.Counter()
        self.bad = 0

    def _open(self):
        it = iter(self.part.load().shuffle(seed=SEED + self.pass_no, buffer_size=BUFFER))
        for _ in range(self.rows_read - self.pass_start):
            next(it)
        return it

    def warm(self):
        """Open the stream and fill its shuffle buffer ahead of the first draw. Changes no position,
        and a failure is left for pull() to retry and report."""
        if self.it is None and not self.done:
            try:
                it = self._open()
                self.it = itertools.chain([next(it)], it)
            except Exception:
                pass

    def pull(self):
        """The next row of the stream, or None when the part is used up."""
        fails = 0
        while not self.done:
            if self.part.limit and self.rows_read >= self.part.limit:
                break
            try:
                if self.it is None:
                    self.it = self._open()
                row = next(self.it)
            except StopIteration:
                if self.pass_no + 1 < self.part.passes and self.rows_read > self.pass_start:
                    self.pass_no, self.pass_start, self.it = self.pass_no + 1, self.rows_read, None
                    self.groups.clear()
                    continue
                break
            except MapperError as error:
                raise MapperError(f"{self.source}/{self.part.name}: {error}") from error
            except Exception as error:  # a dropped connection must not end a long run
                fails += 1
                self.it = None
                print(f"data: {self.source}/{self.part.name} stream error at row {self.rows_read} "
                      f"({fails}/{MAX_STREAM_FAILS}): {error!r:.300}", flush=True)
                if fails >= MAX_STREAM_FAILS:
                    print(f"data: GIVING UP on {self.source}/{self.part.name}", flush=True)
                    break
                time.sleep(min(5 * 2 ** (fails - 1), 120))
                continue
            self.rows_read += 1
            return row
        self.done, self.it = True, None
        return None


_contaminated = None


def contaminated_fn():
    """honest_eval.contaminated, or "never" with a warning while that module does not exist."""
    global _contaminated
    if _contaminated is None:
        try:
            from honest_eval import contaminated
        except ModuleNotFoundError as error:
            if error.name != "honest_eval":
                raise
            print("data: WARNING: honest_eval is missing, rows are NOT checked against the test sets",
                  flush=True)

            def contaminated(text):
                return False
        _contaminated = contaminated
    return _contaminated


class Blocks:
    """Fixed-length token blocks from one source; this rank's share only; no row used twice.

    heldout=True reads only the held-out groups (for evaluation). The source keeps up to `reserve`
    blocks read ahead, so it can report `exhausted` while it still has blocks to serve."""

    def __init__(self, name, tok, length, rank, world, parts=None, chat=None, heldout=False,
                 reserve=RESERVE_BLOCKS):
        parts = table()[name] if parts is None else parts
        self.name, self.tok, self.length = name, tok, length
        self.rank, self.world, self.heldout, self.reserve = rank, world, heldout, reserve
        self.chat = name in CHAT_SOURCES if chat is None else chat
        self.runs = [_PartRun(name, p, raw=not self.chat) for p in parts]
        total, self.cum = 0.0, []
        for p in parts:
            total += p.weight / p.row_tokens
            self.cum.append(total)
        self.draws = 0                      # rows selected so far; seeds the part sampler
        self.seen = set()                   # exact duplicates across the parts
        self.queue = collections.deque()    # (ids, mask, rows_read of every part after that row)
        self.queued, self.offset = 0, 0
        self.committed = tuple(0 for _ in parts)
        self.last = None
        self.contaminated = contaminated_fn()

    # ------------------------------------------------- row selection (replayed on resume)

    def _select(self, run):
        """The next row of one part that passes the split, duplicate and cap filters."""
        while True:
            row = run.pull()
            if row is None:
                return None
            text = row["text"]
            if not text:
                if self.rank == 0:
                    run.stats["empty"] += 1
                self._bad(run)
                continue
            if self.chat and len(text) > MAX_CHAT_CHARS:
                if self.rank == 0:
                    run.stats["long"] += 1
                continue
            group = hash64(normalise(run.key(row)) or text)
            if group % self.world != self.rank:
                continue
            if is_heldout(group) != self.heldout:
                run.stats["heldout"] += not self.heldout
                continue
            exact = hash64(f"{run.pass_no}:{normalise(text) or text}")
            if exact in self.seen:
                run.stats["dup"] += 1
                continue
            if run.groups.get(group, 0) >= run.part.cap:
                run.stats["capped"] += 1
                continue
            run.groups[group] = run.groups.get(group, 0) + 1
            self.seen.add(exact)
            run.stats["selected"] += 1
            return text

    def draw(self):
        """(row text, its part) for the next selected row, or None when every part is used up.
        A used-up part is redrawn over, which renormalises the weights of the others."""
        attempt = 0
        while not all(r.done for r in self.runs):
            point = random.Random(f"{SEED}:{self.name}:{self.rank}:{self.draws}:{attempt}").random()
            run = self.runs[min(bisect_right(self.cum, point * self.cum[-1]), len(self.runs) - 1)]
            text = None if run.done else self._select(run)
            if text is None:
                attempt += 1
                continue
            self.draws += 1
            return text, run
        return None

    def _bad(self, run):
        run.bad += 1
        if run.bad > MAX_BAD:
            raise RuntimeError(f"data: {self.name}/{run.part.name}: {MAX_BAD} rows in a row were "
                               "empty or did not render")

    # ------------------------------------------------- rows -> tokens

    def render(self, run, text):
        """(token ids ending in EOS, loss mask), or None if contaminated, too long or unrenderable."""
        if self.chat:
            d = json.loads(text)
            full = self.tok.apply_chat_template(d["messages"], tokenize=False,
                                                enable_thinking=bool(d.get("think")))
        else:
            full = text
        if self.contaminated(full):
            run.stats["contaminated"] += 1
            return None
        if self.chat:
            out = render_chat(text, self.tok)
            if out and len(out[0]) > MAX_CHAT_TOKENS:
                run.stats["unrendered"] += 1
                run.bad = 0
                return None
        else:
            ids = self.tok(text, add_special_tokens=False)["input_ids"] + [self.tok.eos_token_id]
            out = ids, [1] * len(ids)
        if not out:
            run.stats["unrendered"] += 1
            self._bad(run)
            return None
        run.bad = 0
        run.stats["tokens"] += len(out[0])
        run.stats["scored"] += sum(out[1])
        return out

    def _fill(self, want):
        while self.queued < want:
            got = self.draw()
            if got is None:
                return
            text, run = got
            out = self.render(run, text)
            if out:
                self.queue.append((out[0], out[1], tuple(r.rows_read for r in self.runs)))
                self.queued += len(out[0])

    @property
    def exhausted(self):
        return all(r.done for r in self.runs)

    def check_exhausted(self):
        """True once no part has rows left (reads one row first if nothing is queued)."""
        if not self.queued:
            self._fill(1)
        return self.exhausted

    def next(self):
        """(block of token ids, its loss mask), both self.length long."""
        length = self.length
        # top the read-ahead up by at most 4 blocks a call, so the first steps don't stall
        self._fill(max(length, min(self.queued + 4 * length, (self.reserve + 1) * length)))
        if self.queued < length:  # used up and not yet removed from the mix
            if self.last and len(self.last[0]) == length:
                print(f"data: {self.name} is used up; repeating its last block", flush=True)
                return list(self.last[0]), list(self.last[1])
            if not self.queued:
                raise RuntimeError(f"data: source {self.name} has no rows at all")
            while self.queued < length:  # less than one block in the whole source
                ids, mask, snap = self.queue[-1]
                self.queue.append((ids, mask, snap))
                self.queued += len(ids)
        block, masks = [], []
        while len(block) < length:
            ids, mask, snapshot = self.queue[0]
            if not self.offset:
                self.committed = snapshot  # this row is now partly trained: not re-read on resume
            take = min(length - len(block), len(ids) - self.offset)
            block.extend(ids[self.offset:self.offset + take])
            masks.extend(mask[self.offset:self.offset + take])
            self.offset += take
            self.queued -= take
            if self.offset == len(ids):
                self.queue.popleft()
                self.offset = 0
        self.last = (block, masks)
        return list(block), list(masks)

    # ------------------------------------------------- state

    def state(self):
        """Rows read per part up to the last row that has gone into a block."""
        return {"rows_read": {r.part.name: n for r, n in zip(self.runs, self.committed)}}

    def load_state(self, state):
        """Replay the row selection (no tokenising) until every part is where state() left it, which
        also rebuilds the group counts and the duplicate set."""
        if self.draws:
            raise RuntimeError("load_state() on a source that has already been read")
        saved = state["rows_read"]
        targets = [saved.get(r.part.name, 0) for r in self.runs]
        while any(not r.done and r.rows_read < t for r, t in zip(self.runs, targets)):
            if self.draw() is None:
                break
            if any(r.rows_read > t for r, t in zip(self.runs, targets)):
                print(f"data: WARNING: {self.name}: the data no longer matches the saved position; "
                      "resume is not exact", flush=True)
                break
        self.committed = tuple(r.rows_read for r in self.runs)

    def counters(self):
        """One row of FIELDS per part. resume_at is state()'s position, rows_read includes the
        read-ahead."""
        return [[at, r.rows_read] + [r.stats[f] for f in FIELDS[2:]]
                for r, at in zip(self.runs, self.committed)]


# ------------------------------------------------------------- the trainer's interface

def part_names(sources):
    return [f"{name}/{r.part.name}" for name, s in sources.items() for r in s.runs]


def data_vector(sources):
    """This rank's counters as a flat list of ints, len(part_names) * len(FIELDS)."""
    return [v for s in sources.values() for row in s.counters() for v in row]


def warm(sources, workers=8):
    """Open every part in parallel: one by one, on first use, the large repositories would stall the
    first training steps for many minutes."""
    with ThreadPoolExecutor(max_workers=workers) as pool:
        list(pool.map(_PartRun.warm, [r for s in sources.values() for r in s.runs]))


def restore(sources, names, vector, workers=8):
    """Put every source where `vector` (this rank's saved data_vector) left it."""
    saved = collections.defaultdict(dict)
    for i, full in enumerate(names):
        source, part = full.split("/", 1)
        saved[source][part] = int(vector[i * len(FIELDS) + FIELDS.index("resume_at")])
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for job in [pool.submit(s.load_state, {"rows_read": saved[n]}) for n, s in sources.items()]:
            job.result()


def summarise(names, vectors):
    """{source: totals over the ranks} for the log. vectors: one data_vector per rank. "read" is the
    furthest stream position of any rank summed over the parts; the other counts add up."""
    out = {}
    for i, full in enumerate(names):
        source = full.split("/", 1)[0]
        got = {f: [int(v[i * len(FIELDS) + k]) for v in vectors] for k, f in enumerate(FIELDS)}
        row = out.setdefault(source, dict.fromkeys(("read", "kept") + FIELDS[3:], 0))
        row["read"] += max(got["rows_read"])
        row["kept"] += sum(got["selected"]) - sum(got["contaminated"]) - sum(got["unrendered"])
        for f in FIELDS[3:]:
            row[f] += sum(got[f])
    return out


def check_gated(name):
    """Open every part of a gated source and read one row (fail at start, not hours in)."""
    for part in table()[name]:
        next(iter(part.load()))


def describe(shares):
    """The table as text lines, for the start of the log."""
    parts = table()
    lines = []
    for name, share in shares:
        total = sum(p.weight for p in parts[name])
        mix = ", ".join(f"{p.name} {p.weight / total:.0%}" + (f" (cap {p.cap})" if p.cap > 1 else "")
                        + (f" (first {p.limit} rows)" if p.limit else "") for p in parts[name])
        lines.append(f"  {name:10s} {share:6.1%} {'chat' if name in CHAT_SOURCES else 'raw ':4s} {mix}")
    return lines


def heldout_blocks(tok, length, per_source, names=None, workers=6):
    """{source: [(block, mask), ...]} built only from held-out rows: the same format as the trainer's
    heldout_blocks. Each source is read until per_source blocks are full."""
    def build(name):
        src = Blocks(name, tok, length, 0, 1, heldout=True, reserve=0)
        buffer, mbuf, blocks = [], [], []
        while len(blocks) < per_source:
            got = src.draw()
            if got is None:
                break
            out = src.render(got[1], got[0])
            if out:
                buffer.extend(out[0])
                mbuf.extend(out[1])
            while len(buffer) >= length and len(blocks) < per_source:
                blocks.append((buffer[:length], mbuf[:length]))
                buffer, mbuf = buffer[length:], mbuf[length:]
        return blocks

    names = list(names or [n for n, _ in SHARES])
    contaminated_fn()("warm up")  # load the decontamination set once, before the threads
    with ThreadPoolExecutor(max_workers=workers) as pool:
        return dict(zip(names, pool.map(build, names)))
