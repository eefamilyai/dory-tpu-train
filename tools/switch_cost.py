"""what does a layer-group switch (every 40 steps) cost? Fit each 25-step segment's time as
a * layer_passes + b * group_switches (+ c), over the bf16 run 66000-71625 after warmup."""
import json
import random
import numpy as np


def loops(s):
    return 1 if s % 10 == 0 else random.Random(s).randint(1, 4)


rows = [json.loads(l) for l in open("/workspace/out/train_log.jsonl") if '"tokens_per_s"' in l and '"tokens_total"' in l]
run = [r for r in rows if 66000 <= r["step"] <= 71625]
t0 = run[0]["tokens_total"] - 25 * 8192
el = [(r["tokens_total"] - t0) / max(r["tokens_per_s"], 1) for r in run]
X, y = [], []
for i in range(1, len(run)):
    if el[i] < 15 * 60 or run[i]["step"] - run[i - 1]["step"] != 25:
        continue
    steps = range(run[i - 1]["step"], run[i]["step"])
    passes = sum(28 + 24 * loops(s) for s in steps)
    switches = sum(1 for s in steps if s % 40 == 0)
    X.append([passes, switches, 1.0])
    y.append(el[i] - el[i - 1])
X, y = np.array(X), np.array(y)
coef, *_ = np.linalg.lstsq(X, y, rcond=None)
pred = X @ coef
print(f"n={len(y)} segments; per layer pass {coef[0] * 1000:.2f} ms, per group switch {coef[1]:.2f} s, fixed {coef[2]:.2f} s per 25 steps")
print(f"mean segment {y.mean():.1f} s; residual sd {np.std(y - pred):.2f} s")
print(f"switch share of time: {coef[1] * X[:, 1].sum() / y.sum():.1%}; fixed share {coef[2] * len(y) / y.sum():.1%}")
