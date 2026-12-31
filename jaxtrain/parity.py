"""Proof that jaxtrain/model.py computes what the PyTorch model computes, and how fast. Run on the TPU.

Modes (one process per mode; each uses one chip, TPU_VISIBLE_DEVICES, default 0, torch 1):
  rows    8 fixed rows of 1024 real tokens (two held-out blocks of 8 sources) -> OUT/rows.npy
  torch   the PyTorch model (/workspace/code, production kernel settings) on those rows at loops 1,2,4:
          per-token log-probs -> OUT/torch.npz
  jax     the JAX model on the same rows, compared with OUT/torch.npz
  val     held-out loss on the same blocks as tools/val_loss.py, loops --loops (default 2)
  attn    xla / tokamax / splash attention: numerics against fp32, and speed
  speed   forward and forward+backward of the full model, batch 2 x 1024, loops 2

  cd /workspace/speed/jaxtrain && PYTHONPATH=/workspace/code/tokamax_dory TOKAMAX_KDA_ALIGN_K=0 \
    TOKAMAX_KDA_ALIGN_V=0 TOKAMAX_KDA_NATIVE_OUT=1 python parity.py MODE
"""
import json
import os
import sys
import time

MODE = sys.argv[1] if len(sys.argv) > 1 else "jax"
os.environ.setdefault("TPU_VISIBLE_DEVICES", "1" if MODE == "torch" else "0")
if MODE == "torch":  # torch must load torch_tpu itself to know the "tpu" device
    os.environ.pop("TORCH_DEVICE_BACKEND_AUTOLOAD", None)
else:
    os.environ.setdefault("TORCH_DEVICE_BACKEND_AUTOLOAD", "0")

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
BASE = os.environ.get("DORY_BASE", "/workspace/base")
OUT = os.environ.get("PARITY_OUT", "/workspace/speed/parity")
BLOCKS = os.environ.get("VAL_BLOCKS", "/tmp/dory/val_blocks_512x20.json")
SOURCES = ["math_reason", "science", "chat", "zh_chat", "web", "code", "books", "teach"]
LOOPS = [1, 2, 4]


def arg(name, default):
    return sys.argv[sys.argv.index(name) + 1] if name in sys.argv else default


def save_json(name, obj):
    os.makedirs(OUT, exist_ok=True)
    with open(f"{OUT}/{name}", "w") as f:
        json.dump(obj, f, indent=1)


def val_blocks():
    """tools/val_loss.py's own row builder (--dry: no torch, no trainer; it reads the cache file)."""
    sys.path.insert(0, os.path.join(HERE, "..", "tools"))
    sys.argv.append("--dry")
    import val_loss
    sys.argv.remove("--dry")
    os.environ["VAL_BLOCKS"] = BLOCKS
    if not os.path.exists(BLOCKS):
        raise SystemExit(f"{BLOCKS} missing: build it with tools/val_loss.py first")
    return val_loss.get_blocks(None, 512, 20)[0], val_loss


def rows():
    blocks, _ = val_blocks()
    ids = np.array([blocks[n][0][0] + blocks[n][1][0] for n in SOURCES], np.int32)
    os.makedirs(OUT, exist_ok=True)
    np.save(f"{OUT}/rows.npy", ids)
    print("rows", ids.shape, flush=True)


# ------------------------------------------------------------------------- pytorch

def torch_side():
    os.environ.update(DORY_GDN_GROUPED="1", DORY_GDN_CHUNK="128", DORY_GDN_CFG="two_pass_bf16=1",
                      DORY_GDN_DTYPE="bf16")
    os.environ.setdefault("TORCH_TPU_DEFER_AND_FUSE", "1")
    sys.path.insert(0, "/workspace/code")
    import torch
    import torch_tpu  # noqa: F401
    import dory2_torchtpu as dory2

    ids_np = np.load(f"{OUT}/rows.npy")
    dev = torch.device("tpu")
    model = dory2.load_dory2(BASE, device=dev, dtype=torch.bfloat16).eval()
    print("torch model loaded", flush=True)
    out = {}
    wf = None
    with torch.no_grad():
        for loops in LOOPS:
            lp, lp32, hid = [], [], []
            t0 = time.time()
            for s in range(0, len(ids_np), 2):
                ids = torch.tensor(ids_np[s:s + 2], dtype=torch.long, device=dev)
                hidden = model(ids, loops=loops)
                wf = model.lm_head.weight.float() if wf is None else wf
                a, b = [], []
                for i in range(0, ids.shape[1] - 1, 256):
                    j = min(i + 256, ids.shape[1] - 1)
                    tgt = ids[:, i + 1:j + 1, None]
                    z = model.logits(hidden[:, i:j]).float()  # as the trainer scores it: bf16 head
                    a.append((z.gather(-1, tgt) - torch.logsumexp(z, -1, keepdim=True))[..., 0].cpu())
                    z = hidden[:, i:j].float() @ wf.T  # fp32 head, to separate the head's rounding
                    b.append((z.gather(-1, tgt) - torch.logsumexp(z, -1, keepdim=True))[..., 0].cpu())
                lp.append(torch.cat(a, 1).numpy())
                lp32.append(torch.cat(b, 1).numpy())
                if loops == 2 and s == 0:
                    hid.append(hidden.float().cpu().numpy())
            out[f"lp{loops}"] = np.concatenate(lp)
            out[f"lpf32_{loops}"] = np.concatenate(lp32)
            if hid:
                out["hidden2"] = hid[0]
            print(f"torch loops {loops}: mean nll {-out[f'lp{loops}'].mean():.5f} (fp32 head "
                  f"{-out[f'lpf32_{loops}'].mean():.5f}) in {time.time() - t0:.0f}s", flush=True)
            np.savez(f"{OUT}/torch.npz", **out)
    print("TORCH_DONE", flush=True)


# ----------------------------------------------------------------------------- jax

def jax_setup():
    import jax

    import model as M
    print("devices", jax.devices(), "attention", M.ATTN, flush=True)
    cfg = M.load_config(BASE)
    t0 = time.time()
    params = M.load_params(BASE)
    print(f"params loaded in {time.time() - t0:.0f}s", flush=True)
    return jax, M, cfg, params


def make_scorer(jax, M, cfg, loops):
    """jit: per-token NLL [B,T] of labels (and the hidden states)."""
    def f(params, ids, labels, mask):
        hidden = M.forward(params, ids, loops, cfg)
        return M.head_nll(params, hidden, labels, mask), hidden
    return jax.jit(f)


def jax_side():
    jax, M, cfg, params = jax_setup()
    ids = np.load(f"{OUT}/rows.npy")
    ref = np.load(f"{OUT}/torch.npz")
    labels = np.concatenate([ids[:, 1:], np.zeros((len(ids), 1), np.int32)], 1)
    mask = np.ones_like(ids)
    mask[:, -1] = 0
    report = {"attention": M.ATTN}
    for loops in LOOPS:
        if f"lp{loops}" not in ref:
            continue
        f = make_scorer(jax, M, cfg, loops)
        t0 = time.time()
        got, hid = [], None
        for s in range(0, len(ids), 2):
            nll, hidden = f(params, ids[s:s + 2], labels[s:s + 2], mask[s:s + 2])
            got.append(np.asarray(nll)[:, :-1])
            if s == 0:
                hid = np.asarray(hidden) if loops == 2 else None
        lp = -np.concatenate(got)
        row = {"nll_jax": float(-lp.mean()), "seconds_with_compile": round(time.time() - t0)}
        for key, tag in ((f"lp{loops}", ""), (f"lpf32_{loops}", "_vs_fp32_head")):
            d = np.abs(lp - ref[key])
            row.update({f"nll_torch{tag}": float(-ref[key].mean()),
                        f"nll_diff{tag}": float(-lp.mean() + ref[key].mean()),
                        f"logprob_absdiff_mean{tag}": float(d.mean()),
                        f"logprob_absdiff_max{tag}": float(d.max()),
                        f"logprob_absdiff_p999{tag}": float(np.quantile(d, 0.999))})
        row["nll_diff_worst_row"] = float(np.abs(lp.mean(1) - ref[f"lp{loops}"].mean(1)).max())
        if hid is not None and "hidden2" in ref:
            h = ref["hidden2"]
            row["hidden_rel_err"] = float(np.linalg.norm(hid - h) / np.linalg.norm(h))
        report[f"loops_{loops}"] = row
        print(f"loops {loops}: {json.dumps(row)}", flush=True)
        save_json("parity.json", report)
    print("JAX_DONE", flush=True)


def val():
    jax, M, cfg, params = jax_setup()
    blocks, val_loss = val_blocks()
    shares = {"nemo_chat": 0.10, "math_reason": 0.06, "reason_math": 0.06, "science": 0.07, "logic": 0.05,
              "reason_code": 0.06, "chat": 0.05, "zh_chat": 0.04, "eq": 0.04, "math": 0.06, "web": 0.09,
              "wiki": 0.04, "code": 0.07, "zh_web": 0.06, "zh_wiki": 0.03, "zh_lit": 0.03, "books": 0.04,
              "teach": 0.05}  # MIX_V3 of train/train_torchtpu.py
    cpu = {}
    try:  # the CPU fp32 run of the same blocks (read only)
        with open("/tmp/dory/val_cur.json") as f:
            cpu = next(m for m in json.load(f)["models"] if m["model"] == "base")["by_loops"]
    except (OSError, StopIteration, KeyError):
        pass
    report = {}
    for loops in [int(x) for x in arg("--loops", "2").split(",")]:
        f = make_scorer(jax, M, cfg, loops)
        per, total, count, t0 = {}, 0.0, 0, time.time()
        for name, items in blocks.items():
            s, n = 0.0, 0
            for i in range(0, len(items), 4):
                part = items[i:i + 4]
                ids = np.array([b for b, _ in part], np.int32)
                keep = np.array([m[1:] + [0] for _, m in part], np.int32)
                labels = np.concatenate([ids[:, 1:], np.zeros((len(ids), 1), np.int32)], 1)
                pad = 4 - len(part)
                if pad:
                    ids, keep, labels = (np.pad(a, ((0, pad), (0, 0))) for a in (ids, keep, labels))
                nll, _ = f(params, ids, labels, keep)
                s += float(np.asarray(nll, np.float64).sum())
                n += int(keep.sum())
            if n:
                per[name] = round(s / n, 4)
                total, count = total + s, count + n
        mix = sum(shares.get(k, 0) for k in per)
        summary = {"by_source": per, "mean_tokens": round(total / count, 4),
                   "mean_mix": round(sum(per[k] * shares.get(k, 0) for k in per) / mix, 4),
                   "tokens": count, "seconds": round(time.time() - t0)}
        ref = cpu.get(str(loops))
        if ref:
            summary["cpu_mean_tokens"] = ref["mean_tokens"]
            summary["cpu_mean_mix"] = ref["mean_mix"]
            summary["max_source_diff"] = round(max(abs(per[k] - ref["by_source"][k]) for k in per), 4)
            summary["by_source_diff"] = {k: round(per[k] - ref["by_source"][k], 4) for k in per}
        report[str(loops)] = summary
        print(f"val loops {loops}: {json.dumps(summary)}", flush=True)
        save_json(f"val_{arg('--loops', '2').replace(',', '-')}.json", report)
    print("VAL_DONE", flush=True)


# -------------------------------------------------------------------------- speed

def timeit(jax, fn, *args, n=5):
    t0 = time.perf_counter()
    jax.block_until_ready(fn(*args))
    first = time.perf_counter() - t0
    jax.block_until_ready(fn(*args))
    ts = []
    for _ in range(n):
        t0 = time.perf_counter()
        jax.block_until_ready(fn(*args))
        ts.append(time.perf_counter() - t0)
    return round(1e3 * float(np.median(ts)), 2), round(first, 1)


def attn():
    import jax
    import jax.numpy as jnp

    import model as M
    B, T, NQ, NK, D = 2, 1024, 24, 8, 128
    ks = jax.random.split(jax.random.PRNGKey(0), 4)
    q = jax.random.normal(ks[0], (B, T, NQ, D), jnp.bfloat16) * 1.5
    k = jax.random.normal(ks[1], (B, T, NK, D), jnp.bfloat16) * 1.5
    v = jax.random.normal(ks[2], (B, T, NK, D), jnp.bfloat16)
    r = jax.random.normal(ks[3], (B, T, NQ, D), jnp.float32)

    def reference(q, k, v):  # fp32, spelled out: head h reads key head h // (NQ // NK)
        q, k, v = (a.astype(jnp.float32) for a in (q, k, v))
        k, v = (jnp.repeat(a, NQ // NK, axis=2) for a in (k, v))
        s = jnp.einsum("bqhd,bkhd->bhqk", q, k) * D ** -0.5
        s = jnp.where(jnp.tril(jnp.ones((T, T), bool)), s, -1e30)
        return jnp.einsum("bhqk,bkhd->bqhd", jax.nn.softmax(s, -1), v)

    def loss(fn):
        return lambda q, k, v: jnp.vdot(fn(q, k, v).astype(jnp.float32), r)

    ref_out = np.asarray(jax.jit(reference)(q, k, v))
    ref_grad = [np.asarray(g.astype(jnp.float32))
                for g in jax.jit(jax.grad(loss(reference), (0, 1, 2)))(q, k, v)]
    report = {}
    for impl in ("xla", "tokamax", "splash"):
        try:
            fwd = jax.jit(lambda q, k, v: M.attention(q, k, v, impl))
            grad = jax.jit(jax.grad(loss(lambda q, k, v: M.attention(q, k, v, impl)), (0, 1, 2)))
            out = np.asarray(fwd(q, k, v).astype(jnp.float32))
            grads = [np.asarray(g.astype(jnp.float32)) for g in grad(q, k, v)]
            report[impl] = {
                "fwd_ms": timeit(jax, fwd, q, k, v)[0], "fwd_bwd_ms": timeit(jax, grad, q, k, v)[0],
                "out_rel_err": float(np.linalg.norm(out - ref_out) / np.linalg.norm(ref_out)),
                "grad_rel_err_qkv": [float(np.linalg.norm(a - b) / np.linalg.norm(b))
                                     for a, b in zip(grads, ref_grad)]}
        except Exception as e:  # noqa: BLE001
            report[impl] = {"error": repr(e)[:600]}
        print(impl, json.dumps(report[impl]), flush=True)
    save_json("attn.json", report)


def speed():
    jax, M, cfg, params = jax_setup()
    import jax.numpy as jnp
    ids = np.load(f"{OUT}/rows.npy")[:2]
    labels = np.concatenate([ids[:, 1:], np.zeros((2, 1), np.int32)], 1)
    mask = np.ones_like(ids)
    mask[:, -1] = 0
    loops = int(arg("--loops", "2"))
    report = {"loops": loops, "batch": list(ids.shape), "attention": M.ATTN}

    def run(name, fn, *a):
        try:
            ms, first = timeit(jax, fn, *a)
            report[name] = {"ms": ms, "first_call_s": first,
                            "tok_s_1chip": round(ids.size / (ms / 1e3))}
        except Exception as e:  # noqa: BLE001
            report[name] = {"error": repr(e)[:400]}
        print(name, json.dumps(report[name]), flush=True)
        save_json("speed.json", report)

    run("forward", jax.jit(lambda p, i: M.forward(p, i, loops, cfg)), params, ids)
    run("forward_loss", jax.jit(lambda p, i, y, m: M.token_nll(p, i, y, m, loops, cfg)),
        params, ids, labels, mask)

    def grad_fn(layers, remat):
        train = {n for i in layers for n in M.layer_param_names(params, i)}
        trained = {n: params[n] for n in train}
        frozen = {n: v for n, v in params.items() if n not in train}

        def loss(t, fz, i, y, m):
            total, count = M.token_nll({**fz, **t}, i, y, m, loops, cfg, remat=remat)
            return total / count
        return jax.jit(jax.value_and_grad(loss)), (trained, frozen, ids, labels, mask)

    def size(layers):
        return sum(params[n].size for i in layers for n in M.layer_param_names(params, i))

    n_layers = cfg["num_hidden_layers"]
    groups, cur = [], []
    for i in reversed(range(n_layers)):  # the trainer's grouping: <= 170M, output side first
        if cur and size(cur + [i]) > 170e6:
            groups.append(cur)
            cur = []
        cur.append(i)
    groups.append(cur)
    cases = [("group_output_side", groups[0], "none"), ("group_input_side", groups[-1], "none"),
             ("group_input_side_remat", groups[-1], "full"), ("all_layers", list(range(n_layers)), "none"),
             ("all_layers_remat", list(range(n_layers)), "full")]
    for name, layers, remat in cases:
        fn, a = grad_fn(layers, remat)
        run(f"fwd_bwd_{name}", fn, *a)
        report[f"fwd_bwd_{name}"].update(trained_params=int(size(layers)), remat=remat)
        del fn, a
        jax.clear_caches()
    save_json("speed.json", report)
    print("SPEED_DONE", flush=True)


if __name__ == "__main__":
    {"rows": rows, "torch": torch_side, "jax": jax_side, "val": val, "attn": attn, "speed": speed}[MODE]()
    sys.stdout.flush()
    os._exit(0)
