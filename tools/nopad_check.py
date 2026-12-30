"""Do the unpadded K=64 / V=32 GDN kernels (tokamax patch) compile on the TPU, give the same
numbers as upstream padding, and how much faster are they?

The kernel call is Dory's own: train/gdn_grouped.py's gdn_grouped() (chunk 128, two_pass_bf16, bf16
q/k/v, mode "residuals"), with torch autograd for the gradients. Inputs are synthetic but shaped and
scaled like a GDP layer at seq 1024 (DeltaProduct m=3, so T=3072), at batch 1 and batch 2.

Driver mode runs every config in its own process (a compile failure only loses that config),
compares forward output and all five gradients with the 128/128 baseline (= upstream padding) and
writes /tmp/dory/nopad_check.json.

  TPU_VISIBLE_DEVICES=0 PYTHONPATH=/workspace/code/tokamax_dory python nopad_check.py
  ... python nopad_check.py --align K V [--native] [--out FILE.npz]     (one config, in this process)
"""
import argparse
import importlib.util
import json
import os
import statistics
import subprocess
import sys
import time
import traceback

import numpy as np

OUT_DIR = os.environ.get("NOPAD_DIR", "/tmp/dory")
CONFIGS = [(128, 128, False), (0, 128, False), (128, 0, False), (0, 0, False), (0, 0, True)]
BATCHES = (1, 2)
T_TOKENS, M, H, V, HK, K = 1024, 3, 96, 32, 8, 64
NAMES = ("out", "dq", "dk", "dv", "dg", "dbeta")
PASS_REL = 1e-5        # bit-level match (relative to the tensor's largest value)
# The output and the q/k/v grads are bf16, so a change in fp32 summation order inside the kernel can
# flip single values by one bf16 rounding step (~0.4%). Accept that if it is rare: max diff within
# 2 bf16 steps of the tensor's largest value AND mean |diff| <= 1e-3 of mean |value|. A real bug
# gives mean diffs of order 1.
ROUNDING_REL, ROUNDING_MEAN = 8e-3, 1e-3
WARMUP, REPS = 3, 20
CHILD_TIMEOUT_S = 900


def tag(k, v, native):
    return f"{k}_{v}" + ("_native" if native else "")


def check_overlay(path=None):
    """Exit unless tokamax comes from the patched copy. Without a path, look it up without importing it
    (the driver must not import jax: it would sit on the chip its children need)."""
    path = os.path.abspath(path or importlib.util.find_spec("tokamax").origin)
    if "tokamax_dory" not in path:
        sys.exit(f"tokamax is {path}, not the patched overlay. Run scripts/install_tokamax_patch.sh and set "
                 "PYTHONPATH=/workspace/code/tokamax_dory")
    return path


def make_inputs(B):
    """[B,L,Hk,K] q/k, [B,L,H,V] v, [B,L,H] g (natural log, <= 0) and beta, as dory2_torchtpu.GDP builds them."""
    rng = np.random.default_rng(1234 + B)
    L = T_TOKENS * M

    def normal(*shape):
        return rng.standard_normal(shape).astype(np.float32)

    def unit(x):
        return x / np.sqrt((x ** 2).sum(-1, keepdims=True) + 1e-6)

    q = np.repeat(unit(normal(B, T_TOKENS, HK, K)), M, axis=1)  # one q per token, repeated over the m steps
    k = unit(normal(B, L, HK, K))
    x = normal(B, L, H, V)
    v = x / (1.0 + np.exp(-x))  # silu
    beta = 1.0 / (1.0 + np.exp(-normal(B, L, H)))
    log2 = rng.uniform(-2.0, -0.01, (B, T_TOKENS, H)).astype(np.float32)
    log2[..., ::12] = rng.uniform(-40.0, -4.0, (B, T_TOKENS, len(range(0, H, 12)))).astype(np.float32)  # fast forgetters
    g = np.zeros((B, L, H), np.float32)  # only the first of the m steps decays
    g[:, ::M] = log2 * np.float32(np.log(2.0))
    proj = normal(B, L, H, V)
    return [q, k, v, g, beta.astype(np.float32)], proj


def run_config(out_npz):
    """One config (already set in the environment), both batch sizes."""
    for p in ("/workspace/code", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "train")):
        if os.path.exists(os.path.join(p, "gdn_grouped.py")):
            sys.path.insert(0, p)
            break
    import torch
    import gdn_grouped

    res = {"tokamax": check_overlay(gdn_grouped.tokamax.__file__), "batch": {}}
    dev = torch.device("tpu")
    sync = torch.accelerator.synchronize
    arrays = {}
    for B in BATCHES:
        inputs, proj = make_inputs(B)
        leaves = [torch.from_numpy(x).to(dev).requires_grad_(True) for x in inputs]
        cot = torch.from_numpy(proj).to(dev)
        sync()

        def step(backward):
            out = gdn_grouped.gdn_grouped(*leaves, mode="residuals")
            grads = torch.autograd.grad(out, leaves, grad_outputs=cot) if backward else ()
            sync()
            return out, grads

        t0 = time.time()
        out, grads = step(True)
        compile_s = time.time() - t0

        def median_ms(backward):
            for _ in range(WARMUP):
                step(backward)
            times = []
            for _ in range(REPS):
                t = time.perf_counter()
                step(backward)
                times.append((time.perf_counter() - t) * 1e3)
            return statistics.median(times)

        # fwd_ms is the forward that keeps residuals (what training runs), without its backward.
        row = {"compile_s": round(compile_s, 1), "fwd_ms": median_ms(False), "fwdbwd_ms": median_ms(True)}
        res["batch"][str(B)] = row
        for name, x in zip(NAMES, (out, *grads)):
            arrays[f"b{B}_{name}"] = x.detach().float().cpu().numpy()
        print(f"B={B} compile+first {row['compile_s']}s  fwd {row['fwd_ms']:.2f} ms  "
              f"fwd+bwd {row['fwdbwd_ms']:.2f} ms", flush=True)
    if out_npz:
        np.savez(out_npz, **arrays)
        with open(out_npz + ".json", "w") as f:
            json.dump(res, f)


def error_head(log_path, lines=30):
    """The first lines of the error in a failed child's log."""
    with open(log_path, errors="replace") as f:
        text = f.read().splitlines()
    for i, line in enumerate(text):
        if line.startswith(("Traceback", "NOPAD_ERROR")) or "Error" in line or "FATAL" in line or "Check failed" in line:
            return "\n".join(text[i:i + lines])
    return "\n".join(text[-lines:])


def compare(base, other):
    diffs = {}
    for key in base.files:
        a, b = base[key].astype(np.float64), other[key].astype(np.float64)
        finite = bool(np.isfinite(a).all() and np.isfinite(b).all())
        if not finite or a.shape != b.shape:
            diffs[key] = {"abs": None, "rel": None, "finite": finite}
            continue
        e = np.abs(a - b)
        d = float(e.max())
        diffs[key] = {"abs": d, "rel": d / max(float(np.abs(a).max()), 1e-30),
                      "mean_rel": float(e.mean()) / max(float(np.abs(a).mean()), 1e-30),
                      "frac_diff": float((e > 0).mean()), "finite": True}
    return diffs


def verdict(diffs):
    """'exact', 'rounding' (bf16 rounding flips only) or 'FAIL'."""
    if any(d["rel"] is None for d in diffs.values()):
        return "FAIL"
    if all(d["rel"] <= PASS_REL for d in diffs.values()):
        return "exact"
    if all(d["rel"] <= ROUNDING_REL and d["mean_rel"] <= ROUNDING_MEAN for d in diffs.values()):
        return "rounding"
    return "FAIL"


def driver():
    check_overlay()
    os.makedirs(OUT_DIR, exist_ok=True)
    results, base = [], None
    for k, v, native in CONFIGS:
        name = tag(k, v, native)
        npz, log = f"{OUT_DIR}/nopad_{name}.npz", f"{OUT_DIR}/nopad_{name}.log"
        for p in (npz, npz + ".json"):
            if os.path.exists(p):
                os.remove(p)
        env = dict(os.environ, TOKAMAX_KDA_ALIGN_K=str(k), TOKAMAX_KDA_ALIGN_V=str(v),
                   TOKAMAX_KDA_NATIVE_OUT="1" if native else "0")
        cmd = [sys.executable, os.path.abspath(__file__), "--align", str(k), str(v), "--out", npz]
        if native:
            cmd.append("--native")
        print(f"--- config K={k} V={v}{' native' if native else ''}", flush=True)
        t0 = time.time()
        with open(log, "w") as f:
            try:
                rc = subprocess.run(cmd, env=env, stdout=f, stderr=subprocess.STDOUT, timeout=CHILD_TIMEOUT_S).returncode
            except subprocess.TimeoutExpired:
                rc = "timeout"
        row = {"config": name, "align_k": k, "align_v": v, "native": int(native), "rc": rc,
               "seconds": round(time.time() - t0), "compiled": rc == 0 and os.path.exists(npz + ".json")}
        if row["compiled"]:
            with open(npz + ".json") as f:
                row["batch"] = json.load(f)["batch"]
            data = np.load(npz)
            if (k, v, native) == CONFIGS[0]:
                base = data
            if base is not None:
                row["diffs"] = compare(base, data)
                row["max_rel"] = max((d["rel"] if d["rel"] is not None else float("inf")) for d in row["diffs"].values())
                row["verdict"] = verdict(row["diffs"])
                row["pass"] = row["verdict"] != "FAIL"
                for key, d in row["diffs"].items():
                    print(f"  {key:9s} max abs diff {d['abs']}  rel {d['rel']}  mean rel {d.get('mean_rel')}"
                          f"  differing {d.get('frac_diff')}  finite {d['finite']}", flush=True)
        else:
            row["error"] = error_head(log)
            print(f"  FAILED (rc {rc}), first lines of the error (full log {log}):\n{row['error']}", flush=True)
        results.append(row)

    ref = results[0]
    print(f"\n{'config':14s} {'B':>1s} {'compiled':8s} {'fwd ms':>8s} {'fwd+bwd':>8s} {'speedup':>8s} "
          f"{'max rel':>9s}  result")
    for row in results:
        if not row["compiled"]:
            print(f"{row['config']:14s} - {'no':8s} {'-':>8s} {'-':>8s} {'-':>8s} {'-':>9s}  FAIL")
            continue
        for B, t in row["batch"].items():
            if ref["compiled"]:
                t["speedup"] = ref["batch"][B]["fwdbwd_ms"] / t["fwdbwd_ms"] - 1.0
            speed = f"{t['speedup']:+.1%}" if "speedup" in t else "-"
            rel = f"{row['max_rel']:.1e}" if "max_rel" in row else "-"
            v_txt = row.get("verdict", "no baseline")
            print(f"{row['config']:14s} {B} {'yes':8s} {t['fwd_ms']:8.2f} {t['fwdbwd_ms']:8.2f} {speed:>8s} {rel:>9s}  {v_txt}")

    # Best = fastest passing non-baseline config at batch 2, the batch size training uses.
    passing = [r for r in results[1:] if r.get("pass") and ref["compiled"]]
    best = max(passing, key=lambda r: r["batch"]["2"]["speedup"], default=None)
    summary = {"pass_rel": PASS_REL, "rounding_rel": ROUNDING_REL, "rounding_mean": ROUNDING_MEAN, "results": results,
               "best": best and {"config": best["config"], "align_k": best["align_k"], "align_v": best["align_v"],
                                 "native": best["native"], "speedup_b2": best["batch"]["2"]["speedup"]}}
    with open(f"{OUT_DIR}/nopad_check.json", "w") as f:
        json.dump(summary, f, indent=1)
    print(f"\nbest passing config: {summary['best']}")
    print(f"NOPAD_CHECK_DONE ({OUT_DIR}/nopad_check.json)", flush=True)
    if not ref["compiled"]:
        sys.exit("the 128/128 baseline failed, so nothing was compared")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--align", nargs=2, type=int, metavar=("K", "V"), help="run this one config in-process")
    ap.add_argument("--native", action="store_true", help="with --align: TOKAMAX_KDA_NATIVE_OUT=1")
    ap.add_argument("--out", help="with --align: write outputs to this .npz (timings to .npz.json)")
    args = ap.parse_args()
    os.environ.setdefault("TPU_VISIBLE_DEVICES", "0")
    if args.align is None:
        driver()
        return
    # All read at import or trace time, so set them before tokamax / gdn_grouped are imported.
    os.environ.update(TOKAMAX_KDA_ALIGN_K=str(args.align[0]), TOKAMAX_KDA_ALIGN_V=str(args.align[1]),
                      TOKAMAX_KDA_NATIVE_OUT="1" if args.native else "0", DORY_GDN_CHUNK="128",
                      DORY_GDN_CFG="two_pass_bf16=1", DORY_GDN_DTYPE="bf16")
    os.environ.setdefault("TORCH_TPU_DEFER_AND_FUSE", "1")  # as torchtpu_run.sh under launch.sh
    try:
        run_config(args.out)
    except Exception as ex:
        print(f"NOPAD_ERROR {type(ex).__name__}: {ex}", flush=True)
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()
