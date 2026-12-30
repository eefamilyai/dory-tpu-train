"""Claude: fairer speed comparison between runs. Each step's loop count (1-4) is a fixed function of
the step number (train_torchtpu.py: 1 if step % 10 == 0 else random.Random(step).randint(1, 4)), so
divide each 25-step segment's time by its layer passes (28 fixed layers + 24 per loop).
Reports seconds per 1000 layer passes, and tok/s at the long-run average loop mix."""
import json
import random
import statistics
import sys


def loops(s):
    return 1 if s % 10 == 0 else random.Random(s).randint(1, 4)


def passes(s):
    return 28 + 24 * loops(s)


AVG = 28 + 24 * (0.1 * 1 + 0.9 * 2.5)
rows = [json.loads(l) for l in open("/workspace/out/train_log.jsonl") if '"tokens_per_s"' in l and '"tokens_total"' in l]
runs, cur = [], []
for r in rows:
    if cur and (r["step"] <= cur[-1]["step"] or r["tokens_per_s"] < 0.5 * cur[-1]["tokens_per_s"]):
        runs.append(cur)
        cur = []
    cur.append(r)
runs.append(cur)
skip_min = float(sys.argv[1]) if len(sys.argv) > 1 else 15
for run in runs[-int(sys.argv[2]) if len(sys.argv) > 2 else -3:]:
    t0 = run[0]["tokens_total"] - 25 * 8192
    el = [(r["tokens_total"] - t0) / max(r["tokens_per_s"], 1) for r in run]
    match = sum(r["loops"] == loops(r["step"] - 1) for r in run) / len(run)
    norm = []
    for i in range(1, len(run)):
        if el[i] / 60 <= skip_min:
            continue
        steps = range(run[i - 1]["step"], run[i]["step"])
        norm.append((el[i] - el[i - 1]) / sum(passes(s) for s in steps) * 1000)
    if len(norm) < 4:
        print(f"run from {run[0]['step']}: too few segments after {skip_min} min ({len(norm)})")
        continue
    q = statistics.quantiles(norm, n=4)
    med = statistics.median(norm)
    print(f"run from {run[0]['step']:>6} to {run[-1]['step']:>6}: n={len(norm):>3} s/1000 passes median {med:.2f} "
          f"(q1 {q[0]:.2f} q3 {q[2]:.2f}) -> {8192 / (med / 1000 * AVG):.0f} tok/s at avg loops; loop formula match {match:.0%}")
