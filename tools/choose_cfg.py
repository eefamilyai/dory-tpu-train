"""Claude: pick the relaunch settings from gdn_cfg_bench.json. Prints two lines:
the extra env for the grouped kernel (or NONE) and B1/B2 (batch 2 with accum 1 if it helps).
Limits: fp32 variants must match the current kernel (worst head < 1e-4, grads < 1e-4);
bf16 variants worst head < 2e-2 and grads within 2e-2 of the current kernel; all finite;
at least 8% faster fwd+bwd than now. Batch 2 needs < 0.9x the time of two batch-1 calls."""
import json
import sys
rows = json.load(open(sys.argv[1] if len(sys.argv) > 1 else "/tmp/dory/gdn_cfg_bench.json"))
now = next((r for r in rows if r["name"] == "f32 c64 (now)" and "fwdbwd_ms" in r and "error" not in r), None)
best = None
for r in rows:
    if now is None or r is now or "error" in r or "fwd_worst_head" not in r:
        continue
    bf16 = r["dtype"] == "bfloat16"
    lim = 2e-2 if bf16 else 1e-4
    ok = r["grads_finite"] and r["fwd_worst_head"] < lim and r["grad_err_vs_now"] < lim
    if ok and r["fwdbwd_ms"] < 0.92 * now["fwdbwd_ms"] and (best is None or r["fwdbwd_ms"] < best["fwdbwd_ms"]):
        best = r
b2 = next((r for r in rows if r["name"] == "f32 c64 batch 2"), None)
use_b2 = b2 is not None and b2.get("per_row_vs_batch1", 9) < 0.9
if best:
    cfg = best["cfg"]
    parts = [f"{k}={int(cfg[k])}" for k in ("two_pass_bf16", "rematerialize_for_backward", "single_kernel_fwd") if k in cfg]
    parts += [f"mini_batch={cfg['mini_batch']}"] if "mini_batch" in cfg else []
    env = f"DORY_GDN_CHUNK={cfg['chunk_size']}" + (f" DORY_GDN_CFG={','.join(parts)}" if parts else "")
    env += " DORY_GDN_DTYPE=bf16" if best["dtype"] == "bfloat16" else ""
    print(env)
    print("B2" if use_b2 else "B1")
    print(f"# chose '{best['name']}': {best['fwdbwd_ms']:.2f} vs {now['fwdbwd_ms']:.2f} ms", file=sys.stderr)
else:
    print("NONE")
    print("B2" if use_b2 else "B1")
