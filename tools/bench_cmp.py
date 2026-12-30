"""Compare bench runs (scripts/bench_run.sh): tok/s per 10-step segment, 2nd half (steps 150-300), median and mean."""
import json
import os
import statistics
import sys
B = os.environ.get("BENCH_DIR", "/tmp/dory/bench")
for n in sys.argv[1:]:
    f = f"{B}/out_{n}/train_log.jsonl"
    if not os.path.exists(f):
        continue
    r = [json.loads(l) for l in open(f) if '"wall"' in l]
    r = [x for x in r if x["step"] % 10 == 0] or r
    seg = [((b["tokens_total"] - a["tokens_total"]) / (b["wall"] - a["wall"]), a["step"]) for a, b in zip(r, r[1:])]
    first = r[0]["step"]
    late = [t for t, s in seg if s - first >= 150]
    if not late:
        print(f"{n:4s} running ({len(r)} records)")
        continue
    tot = r[-1]["tokens_total"] - [x for x in r if x["step"] - first >= 150][0]["tokens_total"]
    wall = r[-1]["wall"] - [x for x in r if x["step"] - first >= 150][0]["wall"]
    gc = sum(x.get("gc_ms", 0) for x in r)
    print(f"{n:4s} segments {len(late):2d}  median {statistics.median(late):6.0f} tok/s  overall {tot / wall:6.0f} tok/s "
          f"(min {min(late):5.0f} max {max(late):5.0f})  hbm {r[-1].get('hbm_gb')}  gc_ms {gc}")
