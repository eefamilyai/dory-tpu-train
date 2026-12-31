"""Claude 2026-12-31: how fast could a pure-JAX Dory 2.0 training step be on one v6e chip?

Times each layer kind at the training shape (2 rows x 1024 tokens per chip, hidden 3072) as one jitted
program: forward only, forward + input gradient (frozen layer behind the trained group), and forward +
all gradients (layer in the trained group). Also times the GDP kernel alone, the LM head + loss, and
attention two ways. Then adds the layer times up the way group-wise training runs them (frozen prefix
forward-only, everything after the first trained layer needs backward, loops 1-4 at 35/35/15/15%,
170M-parameter groups from the output side) and prints the step time and tokens/s for 4 chips.

Random weights at the real shapes; timing only, no accuracy claims.

  TPU_VISIBLE_DEVICES=0 PYTHONPATH=/workspace/code/tokamax_dory TOKAMAX_KDA_ALIGN_K=0 TOKAMAX_KDA_ALIGN_V=0 \
    TOKAMAX_KDA_NATIVE_OUT=1 python ceiling_bench.py [--out FILE]
"""
import json
import os
import sys
import time

os.environ.setdefault("TORCH_DEVICE_BACKEND_AUTOLOAD", "0")
import jax
import jax.numpy as jnp
import numpy as np
import tokamax
from tokamax._src.ops.kda import api as kapi
from tokamax._src.ops.kda.pallas_mosaic_tpu import Config

B, T, D = 2, 1024, 3072
H, SV, HK, SK, M, CW = 96, 32, 8, 64, 3, 4
NH, NKV, HD, FF = 24, 8, 128, 12288
NCOND, RANK, VOCAB = 256, 256, 131072
KD, VD = HK * SK, H * SV
CD = M * VD + (M + 1) * KD
CHUNK = int(os.environ.get("DORY_GDN_CHUNK", "128"))
PATTERN = "GMGMGAMGMGMGAMGMGMGAMGMGMGAMGMGMGAMGMGMGMGAMGMGMGMGM"
N_IN, N_REC = 14, 24
LOOPS = [(1, 0.35), (2, 0.35), (3, 0.15), (4, 0.15)]
GROUP_BUDGET = 170e6
bf16, f32 = jnp.bfloat16, jnp.float32

kapi.GDN_IMPLEMENTATIONS["mosaic_tpu"] = kapi.GDN_IMPLEMENTATIONS["mosaic_tpu"].replace(
    config=Config(chunk_size=CHUNK, two_pass_bf16=True))


def mm(x, w):
    return jnp.dot(x.astype(bf16), w, preferred_element_type=f32)


def rms(x, w=None, eps=1e-5):
    x = x.astype(f32)
    x = x * jax.lax.rsqrt(jnp.mean(x * x, -1, keepdims=True) + eps)
    return x if w is None else x * w.astype(f32)


def gdn(q, k, v, g, b):
    out, _ = tokamax.ops.gated_delta_net(query=q, key=k, value=v, gate=g, beta=b, use_qk_l2norm=False,
                                         chunk_size=CHUNK, implementation="mosaic")
    return out


def gdp(p, x):
    mixed = jnp.concatenate([mm(x, p["v"]), mm(x, p["k"]), mm(x, p["q"])], -1)
    pad = jnp.pad(mixed, ((0, 0), (CW - 1, 0), (0, 0)))
    w = p["conv"].astype(f32)
    mixed = jax.nn.silu(sum(pad[:, i:i + T] * w[:, i] for i in range(CW)))
    v, k, q = jnp.split(mixed, [M * VD, M * VD + M * KD], -1)
    v = v.reshape(B, T * M, H, SV)
    k = k.reshape(B, T * M, HK, SK)
    q = q.reshape(B, T, HK, SK)
    k = k * jax.lax.rsqrt(jnp.sum(k * k, -1, keepdims=True) + 1e-6)
    q = q * jax.lax.rsqrt(jnp.sum(q * q, -1, keepdims=True) + 1e-6)
    q = jnp.repeat(q, M, axis=1)
    g = jax.nn.softplus(mm(x, p["a"]) + p["dt"]) * -jnp.exp(p["alog"])
    g = jnp.concatenate([g[:, :, None], jnp.zeros((B, T, M - 1, H), f32)], 2).reshape(B, T * M, H)
    beta = jax.nn.sigmoid(mm(x, p["b"])).reshape(B, T * M, H)
    out = gdn(q.astype(bf16), k.astype(bf16), v.astype(bf16), g, beta).astype(f32)
    out = out[:, M - 1::M].reshape(B, T, VD)
    out = out * jax.nn.silu(mm(x, p["z"]))
    out = rms(out.reshape(B, T, HK, VD // HK)).reshape(B, T, VD)
    return mm(out * p["norm"].astype(f32), p["o"])


def mlp(p, x):
    h = jnp.square(jax.nn.relu(mm(x, p["up"])))
    return mm(h / 16.0, p["down"]) * 16.0


def attn_xla(p, x):
    q = mm(x, p["q"]).reshape(B, T, NH, HD).astype(bf16)
    k = mm(x, p["k"]).reshape(B, T, NKV, HD).astype(bf16)
    v = mm(x, p["v"]).reshape(B, T, NKV, HD).astype(bf16)
    y = jax.nn.dot_product_attention(q, k, v, is_causal=True)
    return mm(y.reshape(B, T, NH * HD), p["o"])


def attn_tokamax(p, x):
    q = mm(x, p["q"]).reshape(B, T, NH, HD).astype(bf16)
    k = mm(x, p["k"]).reshape(B, T, NKV, HD).astype(bf16)
    v = mm(x, p["v"]).reshape(B, T, NKV, HD).astype(bf16)
    y = tokamax.dot_product_attention(q, k, v, is_causal=True)
    return mm(y.reshape(B, T, NH * HD), p["o"])


def layer(mixer, cond):
    def f(p, x, c):
        h = rms(x, p["ln"])
        gate = None
        if cond:
            h = h * (mm(c, p["gam"]) + 1.0) + mm(c, p["bet"])
            gate = mm(c, p["gat"]) + 1.0
            h = h + mm(mm(h, p["dn"]) * mm(c, p["ag"]), p["upr"])
        h = mixer(p, h)
        if gate is not None:
            h = h * gate
        return x + h
    return f


def init(shapes, key):
    keys = jax.random.split(key, len(shapes))
    return {n: (jax.random.normal(k, s, f32) * (0.02 if len(s) == 2 else 0.1)).astype(bf16 if len(s) == 2 else f32)
            for k, (n, s) in zip(keys, shapes.items())}


COND = {"gam": (NCOND, D), "bet": (NCOND, D), "gat": (NCOND, D), "dn": (D, RANK), "ag": (NCOND, RANK),
        "upr": (RANK, D), "ln": (D,)}
SHAPES = {
    "G": {"q": (D, KD), "k": (D, M * KD), "v": (D, M * VD), "z": (D, VD), "a": (D, H), "b": (D, M * H),
          "o": (VD, D), "conv": (CD, CW), "norm": (VD,), "alog": (H,), "dt": (H,)},
    "M": {"up": (D, FF), "down": (FF, D)},
    "A": {"q": (D, NH * HD), "k": (D, NKV * HD), "v": (D, NKV * HD), "o": (NH * HD, D)},
}


def timeit(fn, *args, n=10):
    out = fn(*args)
    jax.block_until_ready(out)
    out = fn(*args)
    jax.block_until_ready(out)
    ts = []
    for _ in range(n):
        t0 = time.perf_counter()
        jax.block_until_ready(fn(*args))
        ts.append(time.perf_counter() - t0)
    return 1e3 * float(np.median(ts))


def bench_layer(kind, mixer, cond, key):
    shapes = dict(SHAPES[kind], **(COND if cond else {"ln": (D,)}))
    p = init(shapes, key)
    x = jax.random.normal(key, (B, T, D), f32)
    c = jax.random.normal(key, (NCOND,), f32)
    r = jax.random.normal(jax.random.fold_in(key, 1), (B, T, D), f32)
    f = layer(mixer, cond)
    fwd = jax.jit(f)
    gx = jax.jit(jax.grad(lambda x: jnp.vdot(f(p, x, c), r), argnums=0))
    gall = jax.jit(jax.grad(lambda p, x: jnp.vdot(f(p, x, c), r), argnums=(0, 1)))
    res = {"fwd": timeit(fwd, p, x, c), "fwd_bwd_x": timeit(gx, x), "fwd_bwd_all": timeit(gall, p, x)}
    res["params"] = int(sum(int(np.prod(s)) for s in shapes.values()))
    return res


def bench_kernel(key):
    ks = jax.random.split(key, 6)
    q = jax.random.normal(ks[0], (B, T * M, HK, SK), f32)
    q = (q * jax.lax.rsqrt(jnp.sum(q * q, -1, keepdims=True))).astype(bf16)
    k = jax.random.normal(ks[1], (B, T * M, HK, SK), f32)
    k = (k * jax.lax.rsqrt(jnp.sum(k * k, -1, keepdims=True))).astype(bf16)
    v = jax.random.normal(ks[2], (B, T * M, H, SV), bf16)
    g = -jax.nn.softplus(jax.random.normal(ks[3], (B, T * M, H), f32))
    b = jax.nn.sigmoid(jax.random.normal(ks[4], (B, T * M, H), f32))
    do = jax.random.normal(ks[5], (B, T * M, H, SV), bf16)
    fwd = jax.jit(gdn)
    fb = jax.jit(lambda *a: jax.vjp(gdn, *a)[1](do))
    return {"fwd": timeit(fwd, q, k, v, g, b), "fwd_bwd": timeit(fb, q, k, v, g, b)}


def bench_head(key):
    w = (jax.random.normal(key, (D, VOCAB), f32) * 0.02).astype(bf16)
    h = jax.random.normal(key, (B * T, D), f32)
    lab = jax.random.randint(key, (B * T,), 0, VOCAB)

    def loss(h):
        z = mm(h, w)
        return jnp.mean(jax.nn.logsumexp(z, -1) - jnp.take_along_axis(z, lab[:, None], -1)[:, 0])
    res = {"fwd": timeit(jax.jit(loss), h), "fwd_bwd_x": timeit(jax.jit(jax.grad(loss)), h)}
    try:
        def loss_tk(h):
            return tokamax.linear_softmax_cross_entropy_loss(h.astype(bf16), lab, w, reduction="mean")
        res["tokamax_fwd_bwd_x"] = timeit(jax.jit(jax.grad(loss_tk)), h)
    except Exception as e:  # noqa: BLE001
        res["tokamax_error"] = repr(e)[:200]
    return res


def estimate(lay, head):
    """Group-wise step time (ms per chip) from per-layer times, as the trainer runs it."""
    kinds = PATTERN
    cond = [i >= N_IN for i in range(len(kinds))]
    key = lambda i: kinds[i] + ("c" if cond[i] else "")
    nparams = [lay[key(i)]["params"] for i in range(len(kinds))]
    groups, cur, size = [], [], 0
    for i in reversed(range(len(kinds))):
        if cur and size + nparams[i] > GROUP_BUDGET:
            groups.append(cur)
            cur, size = [], 0
        cur.append(i)
        size += nparams[i]
    groups.append(cur)
    out = {}
    for remat in (False, True):
        total = 0.0
        for loops, wl in LOOPS:
            order = list(range(N_IN)) + [i for _ in range(loops) for i in range(N_IN, N_IN + N_REC)] + \
                list(range(N_IN + N_REC, len(kinds)))
            for grp in groups:
                gs = set(grp)
                first = next(j for j, i in enumerate(order) if i in gs)
                t = head["fwd_bwd_x"]
                for j, i in enumerate(order):
                    L = lay[key(i)]
                    if j < first:
                        t += L["fwd"]
                    else:
                        t += (L["fwd_bwd_all"] if i in gs else L["fwd_bwd_x"]) + (L["fwd"] if remat else 0.0)
                total += wl * t / len(groups)
        out["remat" if remat else "no_remat"] = {"step_ms": total, "tok_s_4chips": 4 * B * T / (total / 1e3)}
    out["groups"] = len(groups)
    return out


def main():
    key = jax.random.PRNGKey(0)
    print("devices", jax.devices(), flush=True)
    res = {"kernel": bench_kernel(key)}
    print("kernel", res["kernel"], flush=True)
    lay = {}
    for kind, mixer in (("G", gdp), ("M", mlp), ("A", attn_xla)):
        for cond in (False, True):
            name = kind + ("c" if cond else "")
            lay[name] = bench_layer(kind, mixer, cond, key)
            print(name, lay[name], flush=True)
    try:
        res["attn_tokamax"] = bench_layer("A", attn_tokamax, True, key)
        print("attn tokamax (cond)", res["attn_tokamax"], flush=True)
    except Exception as e:  # noqa: BLE001
        res["attn_tokamax"] = repr(e)[:300]
        print("attn tokamax failed", res["attn_tokamax"], flush=True)
    res["layers"] = lay
    res["head"] = bench_head(key)
    print("head", res["head"], flush=True)
    res["estimate"] = estimate(lay, res["head"])
    print("ESTIMATE", json.dumps(res["estimate"]), flush=True)
    out = sys.argv[sys.argv.index("--out") + 1] if "--out" in sys.argv else "/workspace/speed/logs/ceiling.json"
    os.makedirs(os.path.dirname(out), exist_ok=True)
    json.dump(res, open(out, "w"), indent=1)


if __name__ == "__main__":
    main()
