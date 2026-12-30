"""Claude: mean logged loss per run, split by loop count (logged loss is the running mean of the last 25 steps)."""
import json
import statistics
rows = [json.loads(l) for l in open("/workspace/out/train_log.jsonl") if '"loss"' in l and '"tokens_per_s"' in l]
for lo, hi, name in ((57655, 61525, "GDN-2 fp32, mix v2"), (61540, 65999, "grouped fp32"), (66000, 10**9, "grouped bf16")):
    rs = [r for r in rows if lo <= r["step"] <= hi]
    rs = rs[-len([r for r in rows if r["step"] >= 66000]) * 3:] if name != "grouped bf16" else rs
    if rs:
        print(f"{name:20s} steps {rs[0]['step']}-{rs[-1]['step']} n={len(rs):>3} mean loss {statistics.mean(r['loss'] for r in rs):.4f}"
              f"  median {statistics.median(r['loss'] for r in rs):.4f}")
