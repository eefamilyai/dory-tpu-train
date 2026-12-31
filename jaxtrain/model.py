"""Dory 2.0 4B in pure JAX (no Flax): functional forward and loss for TPU training.

The same math as train/dory2_torchtpu.py (HF tensor names, HF layouts: a linear weight is [out, in]).

Numerics:
  - residual stream, norms, gates, softplus, sigmoid and the conv in fp32;
  - matmul inputs in bf16 with fp32 accumulation (the PyTorch model also rounds each matmul output to
    bf16; this one keeps fp32);
  - delta rule: tokamax gated_delta_net (mosaic), chunk 128, two_pass_bf16, q/k/v bf16, g/beta fp32;
    DORY_GDP_KERNEL=dory uses jaxtrain/gdp_kernel.py instead (Dory's head shape only, faster);
  - attention: tokamax.dot_product_attention by default (DORY_JAX_ATTN=xla|tokamax|splash).

Unpadded kernels need the patched tokamax and its env vars, set by the launcher before Python starts:
  PYTHONPATH=/workspace/code/tokamax_dory TOKAMAX_KDA_ALIGN_K=0 TOKAMAX_KDA_ALIGN_V=0 TOKAMAX_KDA_NATIVE_OUT=1

`params` is a flat dict {HF tensor name: array}. For group-wise training, differentiate only the
trained layers' entries: loss(trained, frozen) = token_nll({**frozen, **trained}, ...), with both
dicts as jit arguments (never close a jitted function over the weights: they become constants in the
program). jax.grad then keeps no residuals for the layers below the group; no stop_gradient needed.
"""
import json
import math
import os
from pathlib import Path

os.environ.setdefault("TORCH_DEVICE_BACKEND_AUTOLOAD", "0")
import jax
import jax.numpy as jnp
import numpy as np
import tokamax

bf16, f32 = jnp.bfloat16, jnp.float32

# --------------------------------------------------------------------- kernel settings

GDN_CHUNK = int(os.environ.get("DORY_GDN_CHUNK", "128"))  # chunk 64 is wrong under strong decay


def _install_gdn_config():
    from tokamax._src.ops.kda import api as kapi
    if "mosaic_tpu" not in kapi.GDN_IMPLEMENTATIONS:  # not on a TPU
        return
    from tokamax._src.ops.kda.pallas_mosaic_tpu import Config
    kapi.GDN_IMPLEMENTATIONS["mosaic_tpu"] = kapi.GDN_IMPLEMENTATIONS["mosaic_tpu"].replace(
        config=Config(chunk_size=GDN_CHUNK, two_pass_bf16=True))


_install_gdn_config()
GDP_KERNEL = os.environ.get("DORY_GDP_KERNEL", "tokamax")  # or "dory": jaxtrain/gdp_kernel.py
if GDP_KERNEL not in ("tokamax", "dory"):
    raise ValueError(f"DORY_GDP_KERNEL={GDP_KERNEL!r}: expected tokamax or dory")
ATTN = os.environ.get("DORY_JAX_ATTN", "tokamax")
HEAD_CHUNK = int(os.environ.get("DORY_JAX_HEAD_CHUNK", "512"))  # tokens of logits held at once
MLP_SCALE = 16.0


# ----------------------------------------------------------------------------- config

class Config(dict):
    """config.json as a dict that is hashable, so it can be a jit static argument."""

    def __hash__(self):
        return hash(json.dumps(self, sort_keys=True))

    def _frozen(self, *a, **kw):
        raise TypeError("Config is read-only; build a new one with Config(dict(cfg, key=value))")

    __setitem__ = __delitem__ = update = pop = popitem = clear = setdefault = _frozen


def load_config(path) -> dict:
    """Read config.json (a file or the model directory)."""
    path = Path(path)
    if path.is_dir():
        path = path / "config.json"
    return Config(json.loads(path.read_text(encoding="utf-8")))


# ----------------------------------------------------------------------------- params

def load_params(model_dir, dtype=bf16, sharding=None) -> dict:
    """The released safetensors as {name: array}. `sharding` goes to every jax.device_put."""
    from safetensors import safe_open
    params = {}
    for shard in sorted(Path(model_dir).glob("*.safetensors")):
        with safe_open(shard, framework="np") as f:
            for name in f.keys():
                x = f.get_tensor(name)
                if x.dtype != np.dtype(dtype):
                    x = x.astype(dtype)
                params[name] = jax.device_put(x, sharding)
    if not params:
        raise FileNotFoundError(f"no *.safetensors in {model_dir}")
    return params


def params_from_state(weights, dtype=bf16, sharding=None) -> dict:
    """trainer_state.pt "weights" (torch tensors, or numpy) -> {name: array}.

    dtype=None keeps each tensor's own dtype (bf16 tensors stay bf16)."""
    out = {}
    for name, x in weights.items():
        kind = None
        if hasattr(x, "detach"):  # torch tensor; numpy has no bf16, so go through fp32
            x = x.detach().cpu()
            if str(x.dtype) == "torch.bfloat16":
                kind, x = bf16, x.float()
            x = x.numpy()
        x = np.asarray(x)
        want = np.dtype(dtype or kind or x.dtype)
        out[name] = jax.device_put(x if x.dtype == want else x.astype(want), sharding)
    return out


def state_from_params(params, dtype=np.float16, prefix="model.layers.") -> dict:
    """{name: numpy array} in the format of trainer_state.pt "weights": decoder layers only, fp16
    (torch.from_numpy takes fp16 but not bf16). prefix="" returns every entry."""
    return {name: np.asarray(jax.device_get(x)).astype(dtype)
            for name, x in params.items() if name.startswith(prefix)}


def layer_param_names(params, i) -> list:
    """Names belonging to decoder layer i."""
    pre = f"model.layers.{i}."
    return [n for n in params if n.startswith(pre)]


def _sub(params, prefix):
    return {n[len(prefix):]: v for n, v in params.items() if n.startswith(prefix)}


# ------------------------------------------------------------------------- primitives

def _bf(x):
    return x if x.dtype == bf16 else x.astype(bf16)


def _dot(x, w):
    """x[..., in] @ w[out, in]^T -> fp32 [..., out]; bf16 inputs, fp32 accumulation."""
    return jax.lax.dot_general(_bf(x), _bf(w), (((x.ndim - 1,), (1,)), ((), ())),
                               preferred_element_type=f32)


def _lin(p, name, x):
    y = _dot(x, p[name + ".weight"])
    bias = p.get(name + ".bias")
    return y if bias is None else y + bias.astype(f32)


def _rms(x, weight=None, eps=1e-5):
    x = x.astype(f32)
    x = x * jax.lax.rsqrt(jnp.mean(x * x, -1, keepdims=True) + eps)
    return x if weight is None else x * weight.astype(f32)


# ----------------------------------------------------------------------------- mixers

def gdn(q, k, v, g, beta):
    """Grouped delta rule: q, k [B,L,Hk,K] bf16 (normalised); v [B,L,H,V] bf16; g, beta [B,L,H] fp32."""
    length = q.shape[1]
    pad = -length % GDN_CHUNK
    if pad:  # steps with g = 0 and beta = 0 change nothing
        q, k, v = (jnp.pad(x, ((0, 0), (0, pad), (0, 0), (0, 0))) for x in (q, k, v))
        g, beta = (jnp.pad(x, ((0, 0), (0, pad), (0, 0))) for x in (g, beta))
    out, _ = tokamax.ops.gated_delta_net(query=q, key=k, value=v, gate=g, beta=beta, use_qk_l2norm=False,
                                         chunk_size=GDN_CHUNK, implementation="mosaic")
    return out[:, :length] if pad else out


def gdn_dory(q, k, v, g, beta, m):
    """jaxtrain/gdp_kernel.py: same q, k, g, beta as gdn(), with L = m*T, and v from gdp_kernel.conv_values;
    returns only [B,T,H,V], the output after each token's last sub-step. g must be zero on the other
    sub-steps. T must be padded to the kernel's multiple already (dory_pad)."""
    import gdp_kernel
    if m != gdp_kernel.M:
        raise ValueError(f"DORY_GDP_KERNEL=dory is built for {gdp_kernel.M} sub-steps, the model has {m}")
    return gdp_kernel.gdp_attention(q, k, v, g, beta)


def dory_pad(tokens):
    """Tokens to append so gdp_kernel's blocks fit. With g = 0 and beta = 0 they change nothing."""
    import gdp_kernel
    kc = gdp_kernel.Config()
    return -tokens % (kc.block * kc.blocks)


def _gdp(p, x, cfg):
    B, T, _ = x.shape
    H, sv = cfg["linear_num_value_heads"], cfg["linear_value_head_dim"]
    hk, sk = cfg["linear_num_key_heads"], cfg["linear_key_head_dim"]
    m, cw = cfg["linear_num_householder"], cfg["linear_conv_kernel_dim"]
    kd, vd = hk * sk, H * sv

    w = p["conv1d.weight"].astype(f32)[:, 0]  # [channels, width]: depthwise causal conv
    extra = dory_pad(T) if GDP_KERNEL == "dory" else 0  # tokens appended to fit the kernel's blocks
    if GDP_KERNEL == "dory":  # conv + silu in kernels, each projection on its own (no concat)
        import gdp_kernel

        def proj(name):
            y = _lin(p, name, x)
            return jnp.pad(y, ((0, 0), (0, extra), (0, 0))) if extra else y

        v = gdp_kernel.conv_values(proj("v_proj"), w[:m * vd], hk)  # [B*hk, m, T, vd // hk], the kernel's layout
        k = gdp_kernel.conv_silu(proj("k_proj"), w[m * vd:m * vd + m * kd])
        q = gdp_kernel.conv_silu(proj("q_proj"), w[m * vd + m * kd:])
    else:
        mixed = jnp.concatenate([_lin(p, "v_proj", x), _lin(p, "k_proj", x), _lin(p, "q_proj", x)], -1)
        pad = jnp.pad(mixed, ((0, 0), (cw - 1, 0), (0, 0)))
        mixed = jax.nn.silu(sum(pad[:, i:i + T] * w[:, i] for i in range(cw)))
        v, k, q = jnp.split(mixed, [m * vd, m * vd + m * kd], -1)
        v = v.reshape(B, T * m, H, sv)
    k = k.reshape(B, (T + extra) * m, hk, sk)
    q = q.reshape(B, T + extra, hk, sk)
    k = k * jax.lax.rsqrt(jnp.sum(k * k, -1, keepdims=True) + 1e-6)
    q = q * jax.lax.rsqrt(jnp.sum(q * q, -1, keepdims=True) + 1e-6)
    q = jnp.repeat(q, m, axis=1)

    # decay only on the first of the m sub-steps of each token
    g = jax.nn.softplus(_lin(p, "a_proj", x) + p["dt_bias"].astype(f32)) * -jnp.exp(p["A_log"].astype(f32))
    g = jnp.concatenate([g[:, :, None], jnp.zeros((B, T, m - 1, H), f32)], 2).reshape(B, T * m, H)
    beta = jax.nn.sigmoid(_lin(p, "b_proj", x)).reshape(B, T * m, H)

    q, k, v = (a.astype(bf16) for a in (q, k, v))
    if GDP_KERNEL == "dory":
        if extra:  # steps with g = 0 and beta = 0 change nothing
            g, beta = (jnp.pad(a, ((0, 0), (0, extra * m), (0, 0))) for a in (g, beta))
        out = gdn_dory(q, k, v, g, beta, m)[:, :T]
    else:
        out = gdn(q, k, v, g, beta).astype(f32)[:, m - 1::m]
    out = out.reshape(B, T, vd)
    out = out * jax.nn.silu(_lin(p, "z_proj", x))
    out = _rms(out.reshape(B, T, hk, vd // hk), eps=cfg["rms_norm_eps"]).reshape(B, T, vd)
    return _lin(p, "out_proj", out * p["norm.weight"].astype(f32))


def attention(q, k, v, impl=None):
    """Causal grouped-query attention, scale 1/sqrt(head). q [B,T,Nq,D], k, v [B,T,Nk,D]."""
    impl = impl or ATTN
    if impl == "tokamax":
        return tokamax.dot_product_attention(q, k, v, is_causal=True)
    if impl == "xla":
        return jax.nn.dot_product_attention(q, k, v, is_causal=True)
    if impl == "splash":
        y = tokamax.ops.splash_attention(*(a.swapaxes(1, 2) for a in (q, k, v)), is_causal=True,
                                         sm_scale=q.shape[-1] ** -0.5, implementation="mosaic_tpu")
        return y.swapaxes(1, 2)
    raise ValueError(f"DORY_JAX_ATTN={impl!r}: expected xla, tokamax or splash")


def _attn(p, x, cfg, impl):
    B, T, _ = x.shape
    nq, nk, d = cfg["num_attention_heads"], cfg["num_key_value_heads"], cfg["head_dim"]
    q = _lin(p, "q_proj", x).astype(bf16).reshape(B, T, nq, d)
    k = _lin(p, "k_proj", x).astype(bf16).reshape(B, T, nk, d)
    v = _lin(p, "v_proj", x).astype(bf16).reshape(B, T, nk, d)
    y = attention(q, k, v, impl)
    return _lin(p, "o_proj", y.reshape(B, T, nq * d))


def _mlp(p, x):
    h = jnp.square(jax.nn.relu(_lin(p, "up_proj", x)))
    return _lin(p, "down_proj", h / MLP_SCALE) * MLP_SCALE


def layer(p, x, cond, kind, cfg, attn=None):
    """One decoder layer. p: this layer's params with the "model.layers.N." prefix removed."""
    h = _rms(x, p["norm.weight"], cfg["rms_norm_eps"])
    gate = None
    if cond is not None:
        h = h * (_lin(p, "loop_conditioning.gamma_head", cond) + 1.0) + \
            _lin(p, "loop_conditioning.beta_head", cond)
        gate = _lin(p, "loop_conditioning.gate_head", cond) + 1.0
        low = _lin(p, "loop_conditioning.down_proj", h) * _lin(p, "loop_conditioning.adapter_gate", cond)
        h = h + _lin(p, "loop_conditioning.up_proj", low)
    mixer = _sub(p, "mixer.")
    if kind == "linear_attention":
        h = _gdp(mixer, h, cfg)
    elif kind == "full_attention":
        h = _attn(mixer, h, cfg, attn)
    elif kind == "mlp":
        h = _mlp(mixer, h)
    else:
        raise ValueError(kind)
    if gate is not None:
        h = h * gate
    return x + h


# ------------------------------------------------------------------------------ model

def _condition(params, progress, budget, cfg):
    half = cfg["loop_conditioning_hidden_size"] // 2
    freq = jnp.exp(jnp.arange(half, dtype=f32) * (-math.log(100.0) / half))

    def embed(value):
        args = freq * (100.0 * value)
        return jnp.concatenate([jnp.cos(args), jnp.sin(args)])

    h = _lin(params, "model.loop_conditioner.mlp.0", jnp.concatenate([embed(progress), embed(budget)]))
    return _lin(params, "model.loop_conditioner.mlp.2", jax.nn.silu(h))


def forward(params, ids, loops: int, cfg, remat="none", attn=None):
    """Hidden states fp32 [B,T,D] after the final norm. `loops` is a static Python int.

    remat: "none", "save-matmuls" or "full", applied to each decoder layer with jax.checkpoint.
    attn:  "tokamax", "xla" or "splash" (default: env DORY_JAX_ATTN, else tokamax).
    jit with static_argnums=(2, 3), or close over loops and cfg."""
    if remat not in ("none", "save-matmuls", "full"):
        raise ValueError(f"remat={remat!r}")
    n_in, n_rec = cfg["n_input_layers"], cfg["n_recurrent_layers"]
    n_layers = cfg["num_hidden_layers"]
    eps = cfg["rms_norm_eps"]
    per_layer = [_sub(params, f"model.layers.{i}.") for i in range(n_layers)]

    def run(i, x, cond):
        def f(p, x, cond):
            return layer(p, x, cond, cfg["layer_types"][i], cfg, attn)

        if remat == "full":
            f = jax.checkpoint(f)
        elif remat == "save-matmuls":
            f = jax.checkpoint(f, policy=jax.checkpoint_policies.dots_saveable)
        return f(per_layer[i], x, cond)

    x = jnp.take(params["model.embed_tokens.weight"], ids, axis=0).astype(f32)
    for i in range(n_in):
        x = run(i, x, None)
    input_h = state = x
    max_loops = cfg["loop_conditioning_max_loops"]
    budget = min(loops, max_loops) / max_loops
    conds = [_condition(params, (k + 1) / loops, budget, cfg) for k in range(loops)]
    alpha = jax.nn.softplus(params["model.state_update.base_alpha_raw"].astype(f32))
    for k, cond in enumerate(conds):
        loop_input = state + input_h
        x = loop_input
        if k > 0:  # loop seam
            x = _rms(x, params["model.loop_seam.entry_norm.weight"], eps)
            x = x * (_lin(params, "model.loop_seam.entry_gamma", cond) + 1.0) + \
                _lin(params, "model.loop_seam.entry_beta", cond)
            x = x + input_h * _lin(params, "model.loop_seam.input_mix", cond)
        for i in range(n_in, n_in + n_rec):
            x = run(i, x, cond)
        step = jax.nn.sigmoid(_lin(params, "model.state_update.proj", loop_input)) * alpha
        new_state = state + step * (x - state)
        gate = _lin(params, "model.loop_seam.exit_gate", cond) + (1.0 if k == 0 else 0.0)
        state = state + (new_state - state) * gate
    x = state
    for i in range(n_in + n_rec, n_layers):
        x = run(i, x, conds[-1])
    return _rms(x, params["model.norm_f.weight"], eps)


def chunk_logits(params, h):
    """LM head on hidden [..., D] -> fp32 logits [..., vocab]."""
    return _dot(h, params["lm_head.weight"])


def head_nll(params, hidden, labels, mask, chunk=None):
    """Per-token negative log-likelihood [B,T] (0 where mask is 0). Only `chunk` rows of
    fp32 logits exist at a time, in the backward too."""
    chunk = chunk or HEAD_CHUNK
    shape = labels.shape
    h = hidden.reshape(-1, hidden.shape[-1])
    lab, keep = labels.reshape(-1), mask.reshape(-1).astype(f32)
    n = lab.shape[0]
    pad = -n % chunk
    if pad:
        h = jnp.pad(h, ((0, pad), (0, 0)))
        lab, keep = jnp.pad(lab, (0, pad)), jnp.pad(keep, (0, pad))
    w = params["lm_head.weight"]

    @jax.checkpoint
    def one(args):
        h, lab, keep = args
        z = _dot(h, w)
        picked = jnp.take_along_axis(z, lab[:, None], -1)[:, 0]
        return (jax.nn.logsumexp(z, -1) - picked) * keep

    parts = tuple(a.reshape(-1, chunk, *a.shape[1:]) for a in (h, lab, keep))
    return jax.lax.map(one, parts).reshape(-1)[:n].reshape(shape)


def token_nll(params, ids, labels, mask, loops, cfg, remat="none", attn=None):
    """(sum of NLL over the masked tokens, fp32 scalar; number of masked tokens).

    No shift is applied here: labels[b, t] is the target of position t (for plain next-token
    training pass ids[:, t+1] and mask out the last position). mask is [B,T], bool or 0/1; labels
    where mask is 0 are ignored (any value in [0, vocab) or negative)."""
    hidden = forward(params, ids, loops, cfg, remat=remat, attn=attn)
    labels = jnp.clip(labels, 0, cfg["vocab_size"] - 1)
    nll = head_nll(params, hidden, labels, mask)
    return jnp.sum(nll), jnp.sum(mask.astype(jnp.int32))
