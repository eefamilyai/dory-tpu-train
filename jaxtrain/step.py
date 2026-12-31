"""The jitted group-wise train step and its cache of compiled executables.

One program per (layer group, loop count). The trained group's weights (fp32), AdamW moments are
donated; every other weight is a separate, non-differentiated argument in bf16, so autodiff keeps no
residuals for the layers below the group and computes no gradient for frozen weights.

Semantics follow train/train_torchtpu.py: the loss of one micro-batch of one data rank is
sum(NLL) / counted tokens; the gradient is the mean of those over all ranks and accumulation steps;
then global-norm clipping at 1.0 and AdamW(betas 0.9/0.95, eps 1e-8, no weight decay).
"""
import hashlib
import json
import math
import os
import pickle
import re
import threading
import time
from importlib.metadata import version

import jax
import jax.numpy as jnp
import numpy as np
from jax.experimental import serialize_executable
from jax.sharding import NamedSharding, PartitionSpec as P

import model as M

B1, B2, EPS, MAX_NORM = 0.9, 0.95, 1e-8, 1.0
KL_CHUNK = 256
REMATS = ("none", "save-matmuls", "full")
HERE = os.path.dirname(os.path.abspath(__file__))


def setup_cache(cache_dir):
    """Persistent XLA cache: the second start of the same program skips the compile."""
    os.makedirs(cache_dir, exist_ok=True)
    jax.config.update("jax_compilation_cache_dir", cache_dir)
    jax.config.update("jax_persistent_cache_min_compile_time_secs", 0.5)
    jax.config.update("jax_persistent_cache_min_entry_size_bytes", -1)


def param_shapes(model_dir):
    """{name: shape} from the safetensors headers (no weights are read)."""
    from pathlib import Path

    from safetensors import safe_open
    shapes = {}
    for shard in sorted(Path(model_dir).glob("*.safetensors")):
        with safe_open(shard, framework="np") as f:
            for name in f.keys():
                shapes[name] = tuple(f.get_slice(name).get_shape())
    if not shapes:
        raise FileNotFoundError(f"no *.safetensors in {model_dir}")
    return shapes


def layer_groups(cfg, shapes, budget):
    """Consecutive decoder layers, at most `budget` parameters per group, output side first
    (the same split as the torch trainer's layer_groups)."""
    groups, current, size = [], [], 0
    for i in reversed(range(cfg["num_hidden_layers"])):
        n = sum(math.prod(shapes[name]) for name in M.layer_param_names(shapes, i))
        if current and size + n > budget:
            groups.append(current)
            current, size = [], 0
        current.append(i)
        size += n
    return groups + [current]


def group_names(shapes, layers):
    return tuple(sorted(n for i in layers for n in M.layer_param_names(shapes, i)))


class Spec(dict):
    """Everything that fixes a step program apart from the group and the loop count:
    chips, ranks (data ranks), accum, batch (rows per rank per micro-batch), seq,
    distill (None or {"w":, "t":, "teacher":})."""

    def micro_per_chip(self):
        return self["ranks"] // self["chips"] * self["accum"]


def _loss_fn(cfg, loops, remat, distill):
    def loss(train, frozen, ids, mask):
        params = {**frozen, **train}
        labels = jnp.concatenate([ids[:, 1:], ids[:, :1]], 1)  # the last position is masked out
        keep = jnp.concatenate([mask[:, 1:], jnp.zeros_like(mask[:, :1])], 1)
        if not (distill and loops < distill["teacher"]):
            total, n = M.token_nll(params, ids, labels, keep, loops, cfg, remat=remat)
            ce = total / jnp.maximum(n, 1)
            return ce, (ce, jnp.zeros((), jnp.float32))
        # loop self-distillation: the same weights at more loops, no graph kept
        T = distill["t"]
        frozen_all = jax.tree.map(jax.lax.stop_gradient, params)
        t_hidden = M.forward(frozen_all, ids, distill["teacher"], cfg)
        hidden = M.forward(params, ids, loops, cfg, remat=remat)
        flat = lambda x: x.reshape(-1, KL_CHUNK, *x.shape[2:])
        labels = jnp.clip(labels, 0, cfg["vocab_size"] - 1)
        h_s = flat(hidden.reshape(-1, hidden.shape[-1])[None])
        h_t = flat(t_hidden.reshape(-1, hidden.shape[-1])[None])
        lab, kp = flat(labels.reshape(1, -1)), flat(keep.reshape(1, -1).astype(jnp.float32))

        @jax.checkpoint
        def one(args):
            hs, ht, y, k = args
            zs = M.chunk_logits(params, hs)
            ce = jax.nn.logsumexp(zs, -1) - jnp.take_along_axis(zs, y[:, None], -1)[:, 0]
            t_logp = jax.lax.stop_gradient(jax.nn.log_softmax(M.chunk_logits(frozen_all, ht) / T, -1))
            s_logp = jax.nn.log_softmax(zs / T, -1)
            kl = jnp.sum(jnp.exp(t_logp) * (t_logp - s_logp), -1)
            return jnp.sum(ce * k), jnp.sum(kl * k)

        ces, kls = jax.lax.map(one, (h_s, h_t, lab, kp))
        n = jnp.maximum(jnp.sum(keep.astype(jnp.int32)), 1)
        ce, kl = jnp.sum(ces) / n, jnp.sum(kls) / n
        return ce + distill["w"] * T ** 2 * kl, (ce, kl)

    return loss


def make_step(cfg, spec, loops, remat, mesh):
    """step(train, m, v, frozen, ids, mask, step_size, sqrt_bc2) -> (train, m, v, metrics).

    ids, mask: [ranks, accum, batch, seq], sharded over chips on the first axis. Metrics:
    ce and kl per rank and accumulation step [ranks * accum], and the gradient norm before clipping."""
    loss_fn = _loss_fn(cfg, loops, remat, spec["distill"])
    value_grad = jax.value_and_grad(loss_fn, has_aux=True)
    micro = spec.micro_per_chip()
    count = spec["ranks"] * spec["accum"]

    def per_chip(train, frozen, ids, mask):
        ids = ids.reshape(-1, *ids.shape[2:])  # [micro, batch, seq]
        mask = mask.reshape(-1, *mask.shape[2:])
        if micro == 1:
            (_, (ce, kl)), grads = value_grad(train, frozen, ids[0], mask[0])
            ce, kl = ce[None], kl[None]
        else:
            def one(acc, xs):
                (_, aux), g = value_grad(train, frozen, *xs)
                return jax.tree.map(jnp.add, acc, g), aux
            zeros = jax.tree.map(jnp.zeros_like, train)
            grads, (ce, kl) = jax.lax.scan(one, zeros, (ids, mask))
        # one all-reduce for all gradients (XLA emits a single variadic op for a tree)
        grads = jax.lax.psum(grads, "data")
        ce, kl = jax.lax.all_gather((ce, kl), "data", tiled=True)
        return jax.tree.map(lambda g: g / count, grads), ce, kl

    body = jax.shard_map(per_chip, mesh=mesh, in_specs=(P(), P(), P("data"), P("data")),
                         out_specs=P(), check_vma=False)

    def step(train, m, v, frozen, ids, mask, step_size, sqrt_bc2):
        grads, ce, kl = body(train, frozen, ids, mask)
        norm = jnp.sqrt(sum(jnp.sum(jnp.square(g)) for g in jax.tree.leaves(grads)))
        coef = jnp.minimum(MAX_NORM / (norm + 1e-6), 1.0)
        new_train, new_m, new_v = {}, {}, {}
        for name, g in grads.items():
            g = g * coef
            mom = m[name] + (1 - B1) * (g - m[name])
            sq = v[name] * B2 + (1 - B2) * g * g
            new_train[name] = train[name] - step_size * (mom / (jnp.sqrt(sq) / sqrt_bc2 + EPS))
            new_m[name], new_v[name] = mom, sq
        return new_train, new_m, new_v, {"ce": ce, "kl": kl, "gnorm": norm}

    return step


def abstract_args(shapes, train_names, spec, mesh):
    rep = NamedSharding(mesh, P())
    data = NamedSharding(mesh, P("data"))

    def S(shape, dtype, sharding=rep):
        return jax.ShapeDtypeStruct(shape, dtype, sharding=sharding)

    trained = set(train_names)
    train = {n: S(shapes[n], jnp.float32) for n in train_names}
    frozen = {n: S(s, jnp.bfloat16) for n, s in shapes.items() if n not in trained}
    batch = (spec["ranks"], spec["accum"], spec["batch"], spec["seq"])
    return (train, train, train, frozen, S(batch, jnp.int32, data), S(batch, jnp.int32, data),
            S((), jnp.float32), S((), jnp.float32))


def _source_digest():
    """Hash of the code a step program is traced from: model.py, this file and any kernel module
    beside them. Taken at import, so that editing a file under a running process changes nothing."""
    h = hashlib.sha256()
    here = os.path.dirname(os.path.abspath(M.__file__))
    other = {"train.py", "feed.py", "precompile.py", "parity.py", "ceiling_bench.py"}
    for name in sorted(os.listdir(here)):
        if name.endswith(".py") and name not in other and not name.endswith("_test.py"):
            with open(os.path.join(here, name), "rb") as f:
                h.update(name.encode() + f.read().replace(b"\r\n", b"\n"))
    return h.digest()


_SOURCE = _source_digest()


def program_key(cfg, shapes, spec, train_names, loops, remat, topology):
    """Name of the executable file: everything that changes the compiled program."""
    h = hashlib.sha256(_SOURCE)
    import tokamax
    env = {k: v for k, v in os.environ.items()
           if k.startswith(("TOKAMAX_", "DORY_GDN_", "DORY_GDP_", "DORY_JAX_")) or k in ("XLA_FLAGS", "LIBTPU_INIT_ARGS")}
    meta = [jax.__version__, version("jaxlib"), version("libtpu"), version("tokamax"), tokamax.__file__,
            env, dict(cfg), sorted((n, shapes[n]) for n in shapes), dict(spec), list(train_names), loops,
            remat, topology]
    h.update(json.dumps(meta, sort_keys=True, default=str).encode())
    return h.hexdigest()[:32]


def memory_of(compiled):
    """Peak bytes per chip that the program needs (arguments + outputs - donated + temporaries)."""
    m = compiled.memory_analysis()
    if m is None:
        return None
    total = (m.argument_size_in_bytes + m.output_size_in_bytes - m.alias_size_in_bytes
             + m.temp_size_in_bytes + m.generated_code_size_in_bytes)
    return {"total": total, "args": m.argument_size_in_bytes, "temp": m.temp_size_in_bytes,
            "output": m.output_size_in_bytes, "alias": m.alias_size_in_bytes}


_NEEDED = []  # (first trained layer, loops, index into REMATS) of the programs compiled so far
_TRACE = threading.Lock()  # tracing is Python: threads that trace at once only slow each other down


def compile_step(cfg, shapes, spec, train_names, loops, mesh, remat="auto", hbm_limit=31.0e9):
    """(compiled, info). remat "auto": none if the program fits in hbm_limit, else save-matmuls,
    else full. Safe to call from several threads: traces run one at a time, XLA compiles together."""
    tries = REMATS if remat == "auto" else (remat,)
    depth = min(int(n.split(".")[2]) for n in train_names)  # first trained layer: lower needs more
    if remat == "auto":
        # skip what did not fit for a program that needs no more than this one
        floor = max((i for d, lo, i in _NEEDED if d >= depth and lo <= loops), default=0)
        # A deep program without remat is far over HBM and XLA takes minutes to find that out, so do
        # not try. Measured with the dory kernel: temporaries without remat are about 17 GB x (share
        # of the decoder layers the backward goes through) x loops at 2 rows of 1024 tokens, beside
        # about 10 GB of arguments.
        share = 1 - depth / cfg["num_hidden_layers"]
        temp = 17e9 * share * loops * spec["batch"] * spec["seq"] / 2048
        if floor == 0 and 10e9 + temp > hbm_limit:
            floor = 1
        tries = REMATS[floor:]
    began, waited = time.time(), 0.0
    for i, r in enumerate(tries):
        queued = time.time()
        with _TRACE:
            t0 = time.time()
            waited += t0 - queued
            step = jax.jit(make_step(cfg, spec, loops, r, mesh), donate_argnums=(0, 1, 2),
                           out_shardings=NamedSharding(mesh, P()))
            lowered = step.lower(*abstract_args(shapes, train_names, spec, mesh))
            t1 = time.time()
        try:
            compiled = lowered.compile()
        except Exception as error:  # XLA can refuse a program that can never fit
            if i + 1 < len(tries) and "RESOURCE_EXHAUSTED" in str(error):
                continue
            raise
        mem = memory_of(compiled)
        info = {"remat": r, "trace_s": round(t1 - t0, 1), "compile_s": round(time.time() - t1, 1), "mem": mem,
                "waited_s": round(waited, 1), "failed_s": round(max(t0 - began - waited, 0), 1)}
        if mesh.size > 1:  # one device has no collectives left in its optimized HLO
            try:
                info["all_reduce"] = len(re.findall(r" all-reduce(?:-start)?\(", compiled.as_text()))
            except Exception:
                pass
        try:
            cost = compiled.cost_analysis()
            cost = cost[0] if isinstance(cost, (list, tuple)) else cost
            info["gflops"] = round(cost.get("flops", 0) / 1e9, 1)
        except Exception:
            pass
        if mem and mem["total"] > hbm_limit and i + 1 < len(tries):
            print(f"  remat={r} needs {mem['total'] / 1e9:.1f} GB > {hbm_limit / 1e9:.1f}; "
                  f"trying {tries[i + 1]}", flush=True)
            continue
        if remat == "auto":
            _NEEDED.append((depth, loops, REMATS.index(r)))
        return compiled, info
    raise RuntimeError("unreachable")


def save_executable(path, compiled, info):
    payload, in_tree, out_tree = serialize_executable.serialize(compiled)
    tmp = f"{path}.{os.getpid()}.tmp"
    with open(tmp, "wb") as f:
        pickle.dump((payload, in_tree, out_tree, info), f, protocol=pickle.HIGHEST_PROTOCOL)
    os.replace(tmp, path)


def load_executable(path):
    """(callable, info). Files are only ever written by this code into our own cache directory."""
    with open(path, "rb") as f:
        payload, in_tree, out_tree, info = pickle.load(f)
    return serialize_executable.deserialize_and_load(payload, in_tree, out_tree), info
