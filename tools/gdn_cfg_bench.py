"""Claude: which config of the grouped GDN kernel (tokamax gated_delta_net, Mosaic) is fastest
while staying exact enough? Real activations from 6 GDP layers (layer_act/*.npz), float64 refs.

Variants: chunk 64/128, mini_batch, rematerialize_for_backward, bf16 q/k/v (+ two_pass_bf16),
and batch 2 (two layers stacked) for the current config.
Prints one line per variant and writes /tmp/dory/gdn_cfg_bench.json.

  TPU_VISIBLE_DEVICES=0 python gdn_cfg_bench.py
"""
import json
import os
import sys
import time
os.environ["TORCH_DEVICE_BACKEND_AUTOLOAD"] = "0"
import numpy as np
import jax
import jax.numpy as jnp
import tokamax
from tokamax._src.ops.kda import api as kapi
from tokamax._src.ops.kda.pallas_mosaic_tpu import Config

A = "/tmp/dory/layer_act"
NAMES = ["math_06", "zh_05", "math_05", "zh_06", "math_02", "math_10"]
GRAD_NAMES = NAMES[:2]
BASE_OP = kapi.GDN_IMPLEMENTATIONS["mosaic_tpu"]

VARIANTS = [  # name, input dtype for q/k/v, Config kwargs
    ("f32 c64 (now)", jnp.float32, dict(chunk_size=64)),
    ("f32 c128", jnp.float32, dict(chunk_size=128)),
    ("f32 c64 remat", jnp.float32, dict(chunk_size=64, rematerialize_for_backward=True)),
    ("f32 c64 mb24", jnp.float32, dict(chunk_size=64, mini_batch=24)),
    ("f32 c64 mb48", jnp.float32, dict(chunk_size=64, mini_batch=48)),
    ("bf16 c64 two-pass", jnp.bfloat16, dict(chunk_size=64, two_pass_bf16=True)),
    ("bf16 c64 two-pass 2-kernel", jnp.bfloat16, dict(chunk_size=64, two_pass_bf16=True, single_kernel_fwd=False)),
    ("bf16 c128 two-pass", jnp.bfloat16, dict(chunk_size=128, two_pass_bf16=True)),
    ("bf16 c64 one-pass", jnp.bfloat16, dict(chunk_size=64)),
]
ONLY = sys.argv[1:]  # optional variant-name filter (substring)


def load(name):
    d = np.load(f"{A}/{name}.npz")
    q, k, v, g, beta = (d[n] for n in ("q", "k", "v", "g", "beta"))
    rep = q.shape[2] // 8
    return dict(q=q[:, :, ::rep], k=k[:, :, ::rep], v=v, g=g, b=beta), np.load(f"{A}/{name}_ref.npy")


def make(cfg_kw, dt):
    op = BASE_OP.replace(config=Config(**cfg_kw))

    def f(q, k, v, g, b):
        kapi.GDN_IMPLEMENTATIONS["mosaic_tpu"] = op  # trace-time choice of config
        try:
            out, _ = tokamax.ops.gated_delta_net(query=q, key=k, value=v, gate=g, beta=b, use_qk_l2norm=False,
                                                 chunk_size=cfg_kw["chunk_size"], implementation="mosaic")
        finally:
            kapi.GDN_IMPLEMENTATIONS["mosaic_tpu"] = BASE_OP
        return out

    def fb(q, k, v, g, b, do):
        out, pull = jax.vjp(f, q, k, v, g, b)
        return out, pull(do.astype(out.dtype))
    return jax.jit(f), jax.jit(fb)


def cast(x, dt):
    return [jnp.asarray(x[n], dt) for n in ("q", "k", "v")] + [jnp.asarray(x[n], jnp.float32) for n in ("g", "b")]


def timeit(fn, args, n=20):
    jax.block_until_ready(fn(*args))
    jax.block_until_ready(fn(*args))
    t = time.perf_counter()
    for _ in range(n):
        r = fn(*args)
    jax.block_until_ready(r)
    return (time.perf_counter() - t) / n * 1e3


def rel_err(x, ref):
    x = np.asarray(jnp.asarray(x, jnp.float32), np.float64)
    head = np.sqrt(((x - ref) ** 2).mean(axis=(0, 1, 3)) / ((ref ** 2).mean(axis=(0, 1, 3)) + 1e-30))
    return float(np.sqrt(((x - ref) ** 2).mean() / (ref ** 2).mean())), float(head.max())


data = {n: load(n) for n in NAMES}
rng = np.random.default_rng(0)
dout = {n: jnp.asarray(rng.standard_normal(data[n][1].shape), jnp.float32) for n in GRAD_NAMES}
results, base_grads = [], {}
for vname, dt, kw in VARIANTS:
    if ONLY and not any(s in vname for s in ONLY) and vname != "f32 c64 (now)":
        continue
    row = dict(name=vname, cfg={k: v for k, v in kw.items()}, dtype=str(jnp.dtype(dt)))
    try:
        fwd, fb = make(kw, dt)
        t0 = time.time()
        a0 = cast(data[NAMES[0]][0], dt)
        row["fwd_ms"] = timeit(fwd, a0)
        row["fwdbwd_ms"] = timeit(fb, a0 + [dout[NAMES[0]]])
        row["compile_and_time_s"] = round(time.time() - t0, 1)
        errs = [rel_err(fwd(*cast(data[n][0], dt)), data[n][1]) for n in NAMES]
        row["fwd_err"] = max(e[0] for e in errs)
        row["fwd_worst_head"] = max(e[1] for e in errs)
        gerr, finite = 0.0, True
        for n in GRAD_NAMES:
            _, grads = fb(*cast(data[n][0], dt), dout[n])
            grads = [np.asarray(jnp.asarray(x, jnp.float32), np.float64) for x in grads]
            finite &= all(np.isfinite(x).all() for x in grads)
            if vname == "f32 c64 (now)":
                base_grads[n] = grads
            elif n in base_grads:
                gerr = max(gerr, max(float(np.linalg.norm(x - y) / (np.linalg.norm(y) + 1e-30))
                                     for x, y in zip(grads, base_grads[n])))
        row["grad_err_vs_now"], row["grads_finite"] = gerr, bool(finite)
        print(f"{vname:28s} fwd {row['fwd_ms']:6.2f} ms  fwd+bwd {row['fwdbwd_ms']:6.2f} ms  "
              f"fwd err {row['fwd_err']:.1e} (worst head {row['fwd_worst_head']:.1e})  "
              f"grad err {gerr:.1e}  finite {finite}  ({row['compile_and_time_s']}s)", flush=True)
    except Exception as ex:  # noqa: BLE001
        row["error"] = f"{type(ex).__name__}: {str(ex)[:300]}"
        print(f"{vname:28s} FAIL {row['error'][:200]}", flush=True)
    results.append(row)

# batch 2 (two different layers stacked) with the current config, vs 2 x batch 1
try:
    fwd, fb = make(dict(chunk_size=64), jnp.float32)
    x2 = {n: np.concatenate([data[NAMES[0]][0][n], data[NAMES[1]][0][n]], 0) for n in ("q", "k", "v", "g", "b")}
    d2 = jnp.concatenate([dout[NAMES[0]], dout[NAMES[1]]], 0)
    t2 = timeit(fb, cast(x2, jnp.float32) + [d2])
    t1 = next(r["fwdbwd_ms"] for r in results if r["name"] == "f32 c64 (now)")
    results.append(dict(name="f32 c64 batch 2", fwdbwd_ms=t2, per_row_vs_batch1=t2 / (2 * t1)))
    print(f"{'f32 c64 batch 2':28s} fwd+bwd {t2:6.2f} ms = {t2 / (2 * t1):.2f} x two batch-1 calls", flush=True)
except Exception as ex:  # noqa: BLE001
    print(f"batch 2 FAIL {type(ex).__name__}: {str(ex)[:200]}", flush=True)

json.dump(results, open("/tmp/dory/gdn_cfg_bench.json", "w"), indent=1)
print("GDN_CFG_BENCH_DONE", flush=True)
