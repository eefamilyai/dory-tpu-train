"""Check the honest evaluation sets on a small machine (no torch, no model).

  python tools/honest_check.py --tok <tokenizer folder>          sets, examples, decontamination
  python tools/honest_check.py --tok <tokenizer folder> --fp 300 also the share of ordinary training
                                                                 rows that contaminated() flags

Builds every loss set and quiz, prints counts, one decoded example each (the right answer marked
with * or >>> <<<), scored-token counts and the decontamination numbers, and checks contaminated().
"""
import argparse
import collections
import itertools
import json
import os
import random
import sys
import time
from concurrent.futures import ThreadPoolExecutor

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from skills_quiz import H, load_tokenizer  # noqa: E402  (also puts train/ on sys.path)
from chatfmt import qa_chat, render_chat  # noqa: E402


def one_line(text, n=300):
    return text[:n].replace("\n", " \\n ")


def check_loss_sets(tok):
    t0 = time.time()
    rows = H.honest_loss_rows()
    blocks = H.honest_loss_blocks(tok, 512, 20)
    print(f"\n=== loss sets ({time.time() - t0:.0f}s)")
    for name, items in blocks.items():
        scored = sum(sum(m[1:]) for _, m in items)
        print(f"\n{name}: {len(rows[name])} rows, {len(items)} blocks, {scored} scored tokens")
        first = rows[name][0]
        if isinstance(first, str):
            print("  >>>" + one_line(first) + "<<<")
            continue
        for row in rows[name]:  # the first row the blocks use
            got = render_chat(row["text"], tok)
            if got and len(got[0]) <= H.MAX_ROW_TOKENS:
                break
        question = json.loads(row["text"])["messages"][0]["content"]
        answer = tok.decode([i for i, m in zip(*got) if m])
        print(f"  Q: {one_line(question, 200)}")
        print(f"  A: >>>{one_line(answer, 150)}<<<  ({sum(got[1])} scored tokens in this row)")


def check_quizzes(tok):
    t0 = time.time()
    questions = H.quiz_questions()
    print(f"\n=== quizzes ({time.time() - t0:.0f}s)")
    for name, got in questions.items():
        items = H.quiz_items(tok, name, got)
        positions = collections.Counter(H.LETTERS[it[2]] for it in items)
        chance = sum(1 / len(it[1]) for it in items) / len(items)
        langs = collections.Counter(q.lang for q in got)
        prompt_tokens = sum(len(it[0]) for it in items)
        print(f"\n{name}: {len(items)} items, chance {chance:.3f}, answers {dict(sorted(positions.items()))}"
              + (f", languages {dict(langs)}" if len(langs) > 1 else "")
              + f", {prompt_tokens / len(items):.0f} prompt tokens on average "
              f"(longest {max(len(it[0]) for it in items)}), 1 scored position each")
        ids, choices, answer, prompt, question = items[0]
        assert tok.decode([choices[answer]]).strip() == H.LETTERS[answer]
        print(f"  Q: {one_line(question.question)}")
        shown = prompt.rsplit("\nAnswer with only the letter.", 1)[0]
        for k in range(len(choices)):
            start = shown.rfind(f"\n{H.LETTERS[k]}. ")
            option = shown[start + 4:].split("\n")[0]
            print(f"   {'*' if k == answer else ' '} {H.LETTERS[k]}. {option[:90]}")


def check_contaminated():
    print("\n=== decontamination")
    t0 = time.time()
    H.contaminated("warm up the cache with one call")
    print(f"first call (load or build): {time.time() - t0:.1f}s, cache {H.cache_path()}")
    H.decontam_report()

    rng = random.Random(1)
    vocab = ["".join(rng.choice("abcdefghijklmnopqrstuvwxyz") for _ in range(rng.randint(2, 9)))
             for _ in range(20000)]
    unrelated = " ".join(rng.choice(vocab) for _ in range(2000))
    failures = []
    for name in H.DECONTAM_SETS:
        text = next(t for t in H._test_texts(name) if len(H.ngram_hashes(t)) >= 5)
        forms = {"alone": text, "inside a long row": f"{unrelated}\n{text}\n{unrelated[:500]}",
                 "upper case": text.upper(), "as a chat row": qa_chat(text, "Fine.", reasoning="")["text"]}
        failures += [(name, form) for form, value in forms.items() if not H.contaminated(value)]
    print(f"test text flagged, {len(H.DECONTAM_SETS)} sets x 4 forms: "
          + ("all True" if not failures else f"MISSED {failures}"))
    chinese = "".join(chr(rng.randint(0x4E00, 0x9FA5)) for _ in range(2000))
    clean = [unrelated, chinese, "The cat sat on the mat.",
             "My neighbour repaints her garden fence every second spring, always a slightly different "
             "green, and nobody on the street has ever asked her why she bothers so often."]
    print(f"unrelated text flagged: {[H.contaminated(t) for t in clean]} (want all False)")
    assert not failures and not any(H.contaminated(t) for t in clean)

    real = " ".join(H._raw_docs("c4_val")[:40]).split()[:2000]
    for label, row in (("2,000 random words", unrelated),
                       ("2,000 words, hit only at the end", f"{unrelated} {H._raw_docs('c4_val')[0]}"),
                       ("2,000 Chinese characters", chinese)):
        n = 300
        t0 = time.perf_counter()
        for _ in range(n):
            H.contaminated(row)
        print(f"time per call, {label}: {(time.perf_counter() - t0) / n * 1000:.3f} ms")
    print(f"(real web text used elsewhere: {len(real)} words)")


def false_positives(n):
    """Share of ordinary training-like rows that contaminated() flags (each row: its whole text)."""
    from datasets import load_dataset

    def take(path, config, split, to_text):
        ds = load_dataset(path, config, split=split, streaming=True)
        return [to_text(r) for r in itertools.islice(iter(ds), n)]

    def messages(r):
        return "\n".join(str(m.get("content") or "") for m in r["messages"])

    sources = {
        "web (fineweb-edu)": ("HuggingFaceFW/fineweb-edu", "sample-10BT", "train", lambda r: r["text"]),
        "wikipedia en": ("wikimedia/wikipedia", "20231101.en", "train", lambda r: r["text"]),
        "chat (ultrachat)": ("HuggingFaceH4/ultrachat_200k", None, "train_sft", messages),
        "math (finemath-4plus)": ("HuggingFaceTB/finemath", "finemath-4plus", "train", lambda r: r["text"]),
        "reasoning traces (OpenR1-Math)": ("open-r1/OpenR1-Math-220k", "default", "train", messages),
        "zh instructions (COIG-CQIA)": ("m-a-p/COIG-CQIA", "zhihu", "train",
                                        lambda r: f"{r['instruction']}\n{r['output']}"),
        "dialogue (prosocial)": ("allenai/prosocial-dialog", None, "train",
                                 lambda r: f"{r['context']}\n{r['response']}"),
    }
    print(f"\n=== share of ordinary rows flagged (first {n} of each)")
    with ThreadPoolExecutor(max_workers=4) as pool:
        futures = {k: pool.submit(take, *v) for k, v in sources.items()}
        for name, future in futures.items():
            try:
                rows = future.result()
            except Exception as error:
                print(f"{name}: could not load ({type(error).__name__})")
                continue
            hit = sum(H.contaminated(t) for t in rows)
            print(f"{name}: {hit}/{len(rows)} = {hit / max(len(rows), 1):.2%}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tok", required=True, help="tokenizer folder (tokenizer.json, config, template)")
    ap.add_argument("--fp", type=int, default=0, help="also check this many ordinary rows per source")
    ap.add_argument("--only", default="loss,quiz,decontam", help="comma list of checks to run")
    a = ap.parse_args()
    tok = load_tokenizer(a.tok)
    only = a.only.split(",")
    if "loss" in only:
        check_loss_sets(tok)
    if "quiz" in only:
        check_quizzes(tok)
    if "decontam" in only:
        check_contaminated()
    if a.fp:
        false_positives(a.fp)
    print("CHECK_DONE", flush=True)


if __name__ == "__main__":
    main()
    sys.stdout.flush()
    os._exit(0)  # streaming-dataset threads can keep the interpreter alive
