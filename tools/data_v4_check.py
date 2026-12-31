"""Smoke test of the DORY_MIX=v4 data on a plain PC: real datasets, streamed; no model, no torch.

  python tools/data_v4_check.py --tok <tokenizer folder> [--sources logic,eq] [--blocks 3]

Per source (each in its own process): reads one mapped row from every part (a mapper or dataset error
fails the run), then pulls blocks of 1024 tokens as rank 0 of 4 chips and prints the row counts, the
share of scored tokens and one decoded sample. Exit code 1 if any source fails.
"""
import argparse
import json
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "train"))
import data_v4 as D  # noqa: E402


def load_tokenizer(model_dir):
    """As train_torchtpu.load_tokenizer, without importing the trainer (it needs torch_tpu)."""
    from transformers import PreTrainedTokenizerFast

    with open(f"{model_dir}/tokenizer_config.json", encoding="utf-8") as f:
        settings = json.load(f)
    tok = PreTrainedTokenizerFast(tokenizer_file=f"{model_dir}/tokenizer.json",
                                  eos_token=settings["eos_token"],
                                  pad_token=settings.get("pad_token") or settings["eos_token"])
    with open(f"{model_dir}/chat_template.jinja", encoding="utf-8") as f:
        tok.chat_template = f.read()
    return tok


def probe(source, part):
    """The first mapped row with text of one part; raises if there is none or the mapper fails."""
    t0 = time.time()
    try:
        for i, row in enumerate(part.load().shuffle(seed=D.SEED, buffer_size=10)):  # as training reads
            if row["text"]:
                if part.key:
                    part.key(row)
                return f"  {part.name:22s} ok, first usable row {i} ({time.time() - t0:.0f}s)", True
            if i >= 200:
                break
        return f"  {part.name:22s} FAILED: no usable row in the first 200", False
    except Exception as error:
        return f"  {part.name:22s} FAILED: {type(error).__name__}: {str(error)[:300]}", False


def check(source, a):
    t0 = time.time()
    D.BUFFER = a.buffer
    tok = load_tokenizer(a.tok)
    parts = D.table()[source]
    good = True
    if not a.no_probe:
        with ThreadPoolExecutor(8) as pool:
            for line, ok in pool.map(lambda p: probe(source, p), parts):
                print(line, flush=True)
                good &= ok
    if not good:
        return False
    src = D.Blocks(source, tok, 1024, 0, 4, reserve=0)
    blocks = [src.next() for _ in range(a.blocks)]
    tokens = sum(len(b) for b, _ in blocks)
    scored = sum(sum(m) for _, m in blocks)
    print(f"  {len(blocks)} blocks of 1024 tokens, scored token fraction {scored / tokens:.2f}, "
          f"{time.time() - t0:.0f}s")
    total = dict.fromkeys(("read", "kept") + D.FIELDS[3:], 0)
    for run in src.runs:
        s = run.stats
        row = {"read": run.rows_read, "kept": s["selected"] - s["contaminated"] - s["unrendered"],
               **{k: s[k] for k in D.FIELDS[3:]}}
        for k, v in row.items():
            total[k] += v
        if run.rows_read:
            print(f"    {run.part.name:22s} " + " ".join(f"{k} {v}" for k, v in row.items()))
    print("  total: " + " ".join(f"{k} {v}" for k, v in total.items()))
    # the state must restore: replay into a fresh object and compare the position
    again = D.Blocks(source, tok, 1024, 0, 4, reserve=0)
    again.load_state(src.state())
    if again.state() != src.state():
        print("  FAILED: resume position differs")
        return False
    ids, mask = blocks[0]
    print(f"  sample: {tok.decode(ids)[:300]!r}")
    first = next((i for i, m in enumerate(mask) if m), None)
    if src.chat and first is not None:
        print(f"  first scored tokens: {tok.decode(ids[first:first + 60])!r}")
    return True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tok", required=True, help="folder with tokenizer.json, tokenizer_config.json, chat_template.jinja")
    ap.add_argument("--sources", help="comma list (default: every v4 source)")
    ap.add_argument("--blocks", type=int, default=3)
    ap.add_argument("--buffer", type=int, default=200, help="shuffle buffer rows (training uses 1000)")
    ap.add_argument("--jobs", type=int, default=4, help="sources checked at once")
    ap.add_argument("--timeout", type=int, default=600, help="seconds per source")
    ap.add_argument("--no-probe", action="store_true", help="skip the one-row read of every part")
    ap.add_argument("--one", help=argparse.SUPPRESS)
    a = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    if a.one:
        ok = check(a.one, a)
        sys.stdout.flush()
        os._exit(0 if ok else 1)  # streaming-dataset threads can keep the interpreter alive
    names = a.sources.split(",") if a.sources else [n for n, _ in D.SHARES]
    D.contaminated_fn()("build the test-set cache once, before the parallel processes read it")

    def run(name):
        cmd = [sys.executable, os.path.abspath(__file__), "--one", name, "--tok", a.tok,
               "--blocks", str(a.blocks), "--buffer", str(a.buffer)] + (["--no-probe"] if a.no_probe else [])
        t0 = time.time()
        try:
            got = subprocess.run(cmd, capture_output=True, encoding="utf-8", errors="replace",
                                 timeout=a.timeout, env={**os.environ, "PYTHONIOENCODING": "utf-8"})
            out, code = got.stdout, got.returncode
            if code:
                out += "\n".join(got.stderr.splitlines()[-12:])
        except subprocess.TimeoutExpired:
            out, code = f"  FAILED: no result after {a.timeout}s", 1
        print(f"\n=== {name}: {'OK' if not code else 'FAILED'} ({time.time() - t0:.0f}s)\n{out}", flush=True)
        return name, code

    with ThreadPoolExecutor(a.jobs) as pool:
        failed = [n for n, code in pool.map(run, names) if code]
    print(f"\n{len(names) - len(failed)}/{len(names)} sources ok" + (f"; failed: {', '.join(failed)}" if failed else ""))
    sys.stdout.flush()
    os._exit(1 if failed else 0)


if __name__ == "__main__":
    main()
