"""Accuracy and speed of gdp_kernel.gdp_attention against tokamax's kernel, at Dory's training shape.

  TPU_VISIBLE_DEVICES=3 PYTHONPATH=/workspace/code/tokamax_dory TOKAMAX_KDA_ALIGN_K=0 TOKAMAX_KDA_ALIGN_V=0 \
    TOKAMAX_KDA_NATIVE_OUT=1 python gdp_kernel_test.py [--data DIR] [--no-base] [--no-acc] [--no-time] \
    [--cfg "block=8,groups=4"] ...

References: random inputs use a step-by-step lax.scan of the definition (fp32); real activations use
the float64 *_ref.npz files written next to each captured *.npz (chunk-free sequential outputs and
autograd gradients, q/k/v rounded to bf16 first).
Errors are printed as relative L2 / relative max.
"""
import argparse
import dataclasses
import glob
import os
import time

os.environ.setdefault("TORCH_DEVICE_BACKEND_AUTOLOAD", "0")
import jax
import jax.numpy as jnp
import numpy as np

import gdp_kernel as G

B, T, M, HK, K, H, V = 2, 1024, 3, 8, 64, 96, 32
L = T * M
bf16, f32 = jnp.bfloat16, jnp.float32
NAMES = ("q", "k", "v", "g", "beta")


def random_inputs(seed=0, strong=False):
    rng = np.random.default_rng(seed)

    def unit(x):
        return x / np.sqrt((x * x).sum(-1, keepdims=True) + 1e-6)

    q = np.repeat(unit(rng.standard_normal((B, T, HK, K))), M, axis=1)
    k = unit(rng.standard_normal((B, L, HK, K)))
    v = rng.standard_normal((B, L, H, V))
    g = np.zeros((B, L, H))
    g[:, ::M] = -np.log1p(np.exp(rng.standard_normal((B, T, H)) - 3.0))
    beta = 1 / (1 + np.exp(-rng.standard_normal((B, L, H))))
    if strong:                      # decays from none to exp(g) = 0 in fp32, beta up to saturation
        g[:, ::M] = -np.exp(rng.uniform(np.log(1e-4), np.log(300.0), (B, T, H)))
        beta = 1 / (1 + np.exp(-6 * rng.standard_normal((B, L, H))))
    do = rng.standard_normal((B, T, H, V))
    x = [jnp.asarray(a, bf16) for a in (q, k, v)] + [jnp.asarray(a, f32) for a in (g, beta)]
    return x, jnp.asarray(do, f32)


def scan_reference(q, k, v, g, beta, do):
    """The definition, one step at a time, fp32. Returns (out at last sub-steps, grads)."""
    R = H // HK

    def fwd(q, k, v, g, beta):
        def step(S, t):
            qt, kt, vt, gt, bt = t
            kt = jnp.repeat(kt, R, axis=1)
            S = S * jnp.exp(gt)[..., None, None]
            seen = jnp.sum(S * kt[..., None], axis=2)
            S = S + kt[..., None] * ((vt - seen) * bt[..., None])[:, :, None, :]
            return S, None

        def token(S, t):
            qt, kt, vt, gt, bt = t                                   # [M,B,...]
            S, _ = jax.lax.scan(step, S, (qt, kt, vt, gt, bt))
            o = jnp.sum(S * jnp.repeat(qt[-1], R, axis=1)[..., None], axis=2) * K ** -0.5
            return S, o

        def tok(a):                                                  # [B,L,...] -> [T,M,B,...]
            return jnp.moveaxis(a.astype(f32), 1, 0).reshape((T, M) + (a.shape[0],) + a.shape[2:])

        S0 = jnp.zeros((B, H, K, V), f32)
        _, o = jax.lax.scan(jax.checkpoint(token), S0, tuple(tok(a) for a in (q, k, v, g, beta)))
        return jnp.moveaxis(o, 0, 1)

    @jax.jit
    def both(q, k, v, g, beta, do):
        out, pull = jax.vjp(fwd, q, k, v, g, beta)
        return out, pull(do)

    return both(q.astype(f32), k.astype(f32), v.astype(f32), g, beta, do)


def load_real(path):
    d = np.load(path)
    r = np.load(path[:-4] + "_ref.npz")
    x = [jnp.asarray(d[n], bf16) for n in ("q", "k", "v")] + [jnp.asarray(d[n], f32) for n in ("g", "beta")]
    ref_grads = [r["d" + n] for n in NAMES]
    return x, jnp.asarray(r["dout"], f32), r["out"], ref_grads


def ours(cfg):
    def f(q, k, v, g, b):
        return G.gdp_attention(q, k, v, g, b, config=cfg)

    def fb(q, k, v, g, b, do):
        out, pull = jax.vjp(f, q, k, v, g, b)
        return out, pull(do.astype(out.dtype))

    return jax.jit(f), jax.jit(fb)


def baseline():
    import tokamax
    from tokamax._src.ops.kda import api as kapi
    from tokamax._src.ops.kda.pallas_mosaic_tpu import Config
    kapi.GDN_IMPLEMENTATIONS["mosaic_tpu"] = kapi.GDN_IMPLEMENTATIONS["mosaic_tpu"].replace(
        config=Config(chunk_size=128, two_pass_bf16=True))

    def f(q, k, v, g, b):
        out, _ = tokamax.ops.gated_delta_net(query=q, key=k, value=v, gate=g, beta=b, use_qk_l2norm=False,
                                             chunk_size=128, implementation="mosaic")
        return out

    def fb(q, k, v, g, b, do):
        out, pull = jax.vjp(f, q, k, v, g, b)
        full = jnp.zeros_like(out).at[:, M - 1::M].set(do.astype(out.dtype))
        return out[:, M - 1::M], pull(full)

    def fwd(*a):
        return f(*a)[:, M - 1::M]

    return jax.jit(fwd), jax.jit(fb)


def flat_layout(fwd_fb):
    """k and v arrive as the model has them (one [B, T, -1] array each) and are reshaped inside the jit."""
    fwd, fb = fwd_fb

    def shape(k, v):
        return k.reshape(B, L, HK, K), v.reshape(B, L, H, V)

    @jax.jit
    def f(q, k, v, g, b):
        k, v = shape(k, v)
        return fwd(q, k, v, g, b)

    @jax.jit
    def f2(q, k, v, g, b, do):
        def inner(q, k, v, g, b):
            return fwd(q, *shape(k, v), g, b)

        out, pull = jax.vjp(inner, q, k, v, g, b)
        full = jnp.zeros_like(out) + do.astype(out.dtype)
        return out, pull(full)

    return f, f2


def timeit(fn, args, n=20):
    jax.block_until_ready(fn(*args))
    jax.block_until_ready(fn(*args))
    t = time.perf_counter()
    for _ in range(n):
        r = fn(*args)
    jax.block_until_ready(r)
    return (time.perf_counter() - t) / n * 1e3


def err(x, ref):
    x = np.asarray(jnp.asarray(x, f32), np.float64)
    ref = np.asarray(ref, np.float64)
    d = x - ref
    return float(np.linalg.norm(d) / (np.linalg.norm(ref) + 1e-30)), float(np.abs(d).max() / (np.abs(ref).max() + 1e-30))


def accuracy(label, fwd, fb, x, do, ref_out, ref_grads):
    out = fwd(*x)
    _, grads = fb(*x, do)
    e = err(out, ref_out)
    parts = [f"out {e[0]:.1e}/{e[1]:.1e}"]
    finite = bool(np.isfinite(np.asarray(jnp.asarray(out, f32))).all())
    for n, a, r in zip(NAMES, grads, ref_grads):
        a = np.asarray(jnp.asarray(a, f32), np.float64)
        r = np.asarray(r, np.float64)
        finite &= bool(np.isfinite(a).all())
        if n == "g":
            a, r = a[:, ::M], r[:, ::M]
        e = err(a, r)
        parts.append(f"d{n} {e[0]:.1e}/{e[1]:.1e}")
    print(f"    {label:24s} " + "  ".join(parts) + ("" if finite else "  NOT FINITE"), flush=True)


def parse_cfg(text):
    kw = {}
    for item in filter(None, text.split(",")):
        k, v = item.split("=")
        kw[k] = v if k in ("precision", "pbar") else int(v)
    return dataclasses.replace(G.Config(), **kw)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="/workspace/speed/layer_act")
    ap.add_argument("--cfg", action="append", default=None)
    ap.add_argument("--no-base", action="store_true")
    ap.add_argument("--no-acc", action="store_true")
    ap.add_argument("--no-time", action="store_true")
    ap.add_argument("--fwd-only", action="store_true")
    ap.add_argument("--flat", action="store_true", help="also time with k, v passed as [B,T,-1]")
    ap.add_argument("--files", type=int, default=99)
    a = ap.parse_args()
    cfgs = [parse_cfg(c) for c in (a.cfg or [""])]
    x, do = random_inputs()
    impls = [] if a.no_base else [("tokamax", baseline())]
    impls += [(f"ours[b{c.block}x{c.blocks},g{c.groups},{c.precision},{c.pbar}]", ours(c)) for c in cfgs]
    good = []
    for label, (fwd, fb) in impls:
        try:
            t0 = time.time()
            if a.no_time:
                jax.block_until_ready(fwd(*x))
                if not a.fwd_only:
                    jax.block_until_ready(fb(*x, do))
                print(f"{label}: compiled and ran in {time.time() - t0:.0f} s", flush=True)
            else:
                tf = timeit(fwd, x)
                tb = 0.0 if a.fwd_only else timeit(fb, x + [do])
                print(f"{label}: fwd {tf:.3f} ms  fwd+bwd {tb:.3f} ms  ({time.time() - t0:.0f} s)", flush=True)
            good.append((label, fwd, fb))
        except Exception as ex:  # noqa: BLE001
            print(f"{label}: FAIL {type(ex).__name__}: {str(ex)[:3000]}", flush=True)
    if a.flat:
        xf = [x[0], x[1].reshape(B, T, -1), x[2].reshape(B, T, -1), x[3], x[4]]
        for label, fwd, fb in good:
            f, f2 = flat_layout((fwd, fb))
            print(f"{label} flat k/v: fwd {timeit(f, xf):.3f} ms  fwd+bwd {timeit(f2, xf + [do]):.3f} ms", flush=True)
    if a.no_acc or not good:
        return
    t0 = time.time()
    ref_out, ref_grads = scan_reference(*x, do)
    print(f"random inputs (rel L2 / rel max; reference took {time.time() - t0:.0f} s):", flush=True)
    for label, fwd, fb in good:
        accuracy(label, fwd, fb, x, do, ref_out, ref_grads)
    xs, dos = random_inputs(1, strong=True)
    ref_out_s, ref_grads_s = scan_reference(*xs, dos)
    print("random inputs, strong decay:", flush=True)
    for label, fwd, fb in good:
        accuracy(label, fwd, fb, xs, dos, ref_out_s, ref_grads_s)
    for path in sorted(p for p in glob.glob(a.data + "/*.npz") if not p.endswith("_ref.npz"))[:a.files]:
        x, do, ref_out, ref_grads = load_real(path)
        print(os.path.basename(path), flush=True)
        for label, fwd, fb in good:
            accuracy(label, fwd, fb, x, do, ref_out, ref_grads)
    print("GDP_KERNEL_TEST_DONE", flush=True)


if __name__ == "__main__":
    main()
