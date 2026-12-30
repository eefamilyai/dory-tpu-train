"""Trainable PyTorch implementation of Nemotron-Labs Dory 2.0 (4B).

Follows llama.cpp's src/models/dory2.cpp (commit c7a200958) and uses the
Hugging Face tensor names of nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16.
Training/scoring only: whole sequences, no incremental decoding cache.
"""
import json
import math
import os
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.checkpoint import checkpoint

# --- optional Pallas GDN-2 kernel (tokamax) for the delta rule on TPU ---------
try:
    from tokamax.experimental.torch_tpu.ops.gdn2 import torch_pallas_mosaic_tpu as _tk_gdn2
    _GDN2 = _tk_gdn2._PallasMosaicTpuGatedDeltaNet2()
    HAVE_GDN2 = True
except Exception:
    _GDN2 = None
    HAVE_GDN2 = False

USE_GDN2 = HAVE_GDN2

# Claude 2026-12-30: grouped-head kernel (tokamax gated_delta_net, native 8->96 GQA).
# DORY_GDN_GROUPED=1 switches GDP layers to it (needs gdn_grouped.py next to this file).
USE_GDN_GROUPED = os.environ.get("DORY_GDN_GROUPED") == "1"
if USE_GDN_GROUPED:
    from gdn_grouped import gdn_grouped as _gdn_grouped
# DORY_CAPTURE_ACT=/workspace/act/gdp_act.pt saves the inputs of the Nth GDP delta-rule
# call (DORY_CAPTURE_INDEX, default 10) once, in key-head layout, for kernel tests.
_CAPTURE_PATH = os.environ.get("DORY_CAPTURE_ACT")
_CAPTURE_STATE = {"calls": 0, "index": int(os.environ.get("DORY_CAPTURE_INDEX", "10"))}


def _maybe_capture(q, k, v, g, beta):
    if not _CAPTURE_PATH or _CAPTURE_STATE["calls"] > _CAPTURE_STATE["index"]:
        return
    _CAPTURE_STATE["calls"] += 1
    if _CAPTURE_STATE["calls"] - 1 != _CAPTURE_STATE["index"]:
        return
    os.makedirs(os.path.dirname(_CAPTURE_PATH) or ".", exist_ok=True)
    torch.save({n: t.detach().float().cpu() for n, t in
                dict(q=q, k=k, v=v, g=g, beta=beta).items()}, _CAPTURE_PATH)
    print(f"captured GDP activations -> {_CAPTURE_PATH}", flush=True)


def delta_rule_tpu(q, k, v, g, beta, state=None, chunk=32):
    """Pallas GDN-2 with b = w = beta: same math as delta_rule, fwd+bwd kernels."""
    assert state is None, "kernel path has no initial state"
    B, L, H, K = q.shape
    V = v.shape[-1]
    assert L % chunk == 0, (L, chunk)
    G = g[..., None].expand(B, L, H, K)
    Bk = beta[..., None].expand(B, L, H, K)
    Bv = beta[..., None].expand(B, L, H, V)
    args = [x.float().contiguous() for x in (q, k, v, G, Bk, Bv)]
    return _GDN2(*args, chunk_size=chunk).to(v.dtype), None


# DORY_FROZEN_CACHE=1 (2026-12-30): keep the fp32 copy of each frozen small weight (conv, gate, norm)
# instead of converting it on every call, one traced op less each. Trainable weights (requires_grad)
# are never cached; the trainer clears the cache whenever the trained group changes (frozen weights
# only change then). Output is bit-identical (tools/fc_smoke.py); no speed change at BATCH=2, where
# the chips are already 98% busy. Kept as an option for host-bound settings.
_FCACHE = {} if os.environ.get("DORY_FROZEN_CACHE") == "1" else None


def as_float(p):
    if _FCACHE is None or p.requires_grad:
        return p.float()
    t = _FCACHE.get(id(p))
    if t is None:
        with torch.no_grad():
            t = _FCACHE[id(p)] = p.float()
    return t


def clear_float_cache():
    if _FCACHE is not None:
        _FCACHE.clear()


def rms_norm(x, weight=None, eps=1e-5):
    x = x.float()
    x = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps)
    return x if weight is None else x * as_float(weight)


class Linear(nn.Module):
    """Frozen base weight (any float dtype) with an optional trainable LoRA pair."""

    def __init__(self, out_features, in_features, bias=False):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(out_features, in_features), requires_grad=False)
        self.bias = nn.Parameter(torch.empty(out_features), requires_grad=False) if bias else None
        self.lora_a = self.lora_b = None
        self.lora_scale = 0.0

    def add_lora(self, rank, alpha):
        device = self.weight.device
        out_features, in_features = self.weight.shape
        self.lora_a = nn.Parameter(torch.empty(rank, in_features, device=device, dtype=torch.float32))
        self.lora_b = nn.Parameter(torch.zeros(out_features, rank, device=device, dtype=torch.float32))
        nn.init.kaiming_uniform_(self.lora_a, a=math.sqrt(5))
        self.lora_scale = alpha / rank

    def forward(self, x):
        w = self.weight
        if w.dtype == torch.float32 and w.device.type in ("cuda", "tpu"):
            # fp32 master copy of a trainable group: run the GEMM in the device's
            # compute dtype (fp16 on CUDA, bf16 on TPU)
            dt = torch.bfloat16 if w.device.type == "tpu" else torch.float16
            y = F.linear(x.to(dt), w.to(dt),
                         None if self.bias is None else self.bias.to(dt)).float()
        else:
            y = F.linear(x.to(w.dtype), w, None if self.bias is None else self.bias.to(w.dtype)).float()
        if self.lora_a is not None:
            low = F.linear(x.float(), self.lora_a)
            y = y + F.linear(low.float(), self.lora_b).float() * self.lora_scale
        return y


class RMSNorm(nn.Module):
    def __init__(self, dim, eps):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(dim), requires_grad=False)
        self.eps = eps

    def forward(self, x):
        return rms_norm(x, self.weight, self.eps)


# --------------------------------------------------------------- gated delta rule

def delta_rule_reference(q, k, v, g, beta, state=None):
    """Step-by-step definition, identical to ggml's CPU kernel. For tests only.
    q,k [B,T,H,K]  v [B,T,H,V]  g,beta [B,T,H]  -> out [B,T,H,V], state [B,H,K,V]"""
    B, T, H, K = k.shape
    V = v.shape[-1]
    S = q.new_zeros(B, H, K, V) if state is None else state
    scale = K ** -0.5
    outputs = []
    for t in range(T):
        S = S * torch.exp(g[:, t])[..., None, None]
        seen = torch.einsum("bhkv,bhk->bhv", S, k[:, t])
        delta = (v[:, t] - seen) * beta[:, t][..., None]
        S = S + k[:, t][..., :, None] * delta[..., None, :]
        outputs.append(torch.einsum("bhkv,bhk->bhv", S, q[:, t]) * scale)
    return torch.stack(outputs, 1), S


def delta_rule(q, k, v, g, beta, state=None, chunk=128):
    """Same result as delta_rule_reference. g is a log-decay (<= 0), so every
    exponent used is <= 0 and cannot overflow.

    The sequence is cut into chunks and everything expensive (the triangular
    solves) is done for all chunks in one batched call. Only the state hand-over
    from one chunk to the next, two small matmuls, runs in a Python loop."""
    B, T, H, K = k.shape
    V = v.shape[-1]
    S = q.new_zeros(B, H, K, V) if state is None else state
    scale = K ** -0.5
    pad = -T % chunk
    if pad:  # steps with beta = 0 and g = 0 change nothing
        q, k, v = (F.pad(x, (0, 0, 0, 0, 0, pad)) for x in (q, k, v))
        g, beta = (F.pad(x, (0, 0, 0, pad)) for x in (g, beta))
    N = k.shape[1] // chunk
    qc, kc, vc = (x.reshape(B, N, chunk, H, -1).permute(0, 3, 1, 2, 4) for x in (q, k, v))  # [B,H,N,C,*]
    gc, bc = (x.reshape(B, N, chunk, H).permute(0, 3, 1, 2) for x in (g, beta))             # [B,H,N,C]
    cum = gc.cumsum(-1)
    ones = torch.ones(chunk, chunk, device=q.device, dtype=torch.bool)
    # exp(cum[t] - cum[i]) for i <= t; entries above the diagonal are unused.
    # No clamp: it would drop the gradient wherever a step has g == 0.
    decay = torch.exp((cum[..., :, None] - cum[..., None, :]).masked_fill(torch.triu(ones, 1), 0.0))
    from_start = torch.exp(cum)[..., None]                                                   # [B,H,N,C,1]
    system = bc[..., None] * (kc @ kc.transpose(-1, -2)) * decay * torch.tril(ones, -1)
    # deltas = Y - Z @ S0, where S0 is the state entering the chunk
    rhs = bc[..., None] * torch.cat([vc, from_start * kc], -1)
    Y, Z = torch.linalg.solve_triangular(system, rhs, upper=False, unitriangular=True).split([V, K], -1)
    read = (qc @ kc.transpose(-1, -2)) * decay * torch.tril(ones)
    out_state = from_start * qc - read @ Z                                                   # [B,H,N,C,K]
    out_new = read @ Y                                                                       # [B,H,N,C,V]
    to_end = torch.exp(cum[..., -1:] - cum)[..., None]
    k_end = kc.transpose(-1, -2)
    carry = torch.diag_embed(from_start[..., -1, 0:1].expand(B, H, N, K)) - k_end @ (to_end * Z)
    add = k_end @ (to_end * Y)                                                               # [B,H,N,K,V]
    states = []
    for n in range(N):
        states.append(S)
        S = carry[:, :, n] @ S + add[:, :, n]
    out = out_state @ torch.stack(states, 2) + out_new
    out = out.permute(0, 2, 3, 1, 4).reshape(B, N * chunk, H, V)
    return out[:, :T] * scale, S


# --------------------------------------------------------------------- sublayers

class GDP(nn.Module):
    """Gated delta product with Householder sub-steps."""

    def __init__(self, c):
        super().__init__()
        self.H, self.sv = c["linear_num_value_heads"], c["linear_value_head_dim"]
        self.hk, self.sk = c["linear_num_key_heads"], c["linear_key_head_dim"]
        self.m, self.conv_width = c["linear_num_householder"], c["linear_conv_kernel_dim"]
        self.eps = c["rms_norm_eps"]
        d = c["hidden_size"]
        self.kd, self.vd = self.hk * self.sk, self.H * self.sv
        self.cd = self.m * self.vd + (self.m + 1) * self.kd
        self.q_proj = Linear(self.kd, d)
        self.k_proj = Linear(self.m * self.kd, d)
        self.v_proj = Linear(self.m * self.vd, d)
        self.z_proj = Linear(self.vd, d)
        self.a_proj = Linear(self.H, d)
        self.b_proj = Linear(self.m * self.H, d)
        self.out_proj = Linear(d, self.vd)
        self.conv1d = nn.Module()
        self.conv1d.weight = nn.Parameter(torch.empty(self.cd, 1, self.conv_width), requires_grad=False)
        self.norm = nn.Module()
        self.norm.weight = nn.Parameter(torch.empty(self.vd), requires_grad=False)
        self.A_log = nn.Parameter(torch.empty(self.H), requires_grad=False)
        self.dt_bias = nn.Parameter(torch.empty(self.H), requires_grad=False)

    def forward(self, x):
        B, T, _ = x.shape
        m, H, sv, hk, sk = self.m, self.H, self.sv, self.hk, self.sk
        mixed = torch.cat([self.v_proj(x), self.k_proj(x), self.q_proj(x)], -1).transpose(1, 2)
        mixed = F.conv1d(F.pad(mixed, (self.conv_width - 1, 0)),
                         as_float(self.conv1d.weight), groups=self.cd)
        mixed = F.silu(mixed).transpose(1, 2)
        v, k, q = mixed.split([m * self.vd, m * self.kd, self.kd], -1)
        v = v.reshape(B, T * m, H, sv)
        k = k.reshape(B, T * m, hk, sk)
        q = q.reshape(B, T, hk, sk)
        k = k / torch.sqrt(k.pow(2).sum(-1, keepdim=True) + 1e-6)
        q = q / torch.sqrt(q.pow(2).sum(-1, keepdim=True) + 1e-6)
        q = q.repeat_interleave(m, 1)
        qL, kL = q, k  # key-head layout, for the grouped kernel and activation capture
        if not USE_GDN_GROUPED:
            k = k.repeat_interleave(H // hk, 2)
            q = q.repeat_interleave(H // hk, 2)

        g = F.softplus(self.a_proj(x) + as_float(self.dt_bias)) * -torch.exp(as_float(self.A_log))
        g = torch.cat([g[:, :, None], g.new_zeros(B, T, m - 1, H)], 2).reshape(B, T * m, H)
        beta = torch.sigmoid(self.b_proj(x)).reshape(B, T * m, H)

        _maybe_capture(qL, kL, v, g, beta)
        if USE_GDN_GROUPED:
            out = _gdn_grouped(qL, kL, v, g, beta)
        elif USE_GDN2:
            out, _ = delta_rule_tpu(q, k, v, g, beta)
        else:
            out, _ = delta_rule(q, k, v, g, beta)
        out = out[:, m - 1::m].reshape(B, T, self.vd)
        out = out * F.silu(self.z_proj(x))
        out = rms_norm(out.reshape(B, T, hk, self.vd // hk), eps=self.eps).reshape(B, T, self.vd)
        return self.out_proj(out * as_float(self.norm.weight))


class Attention(nn.Module):
    """Causal grouped-query attention without positional embedding."""

    def __init__(self, c):
        super().__init__()
        d, self.head = c["hidden_size"], c["head_dim"]
        self.nh, self.nk = c["num_attention_heads"], c["num_key_value_heads"]
        self.q_proj = Linear(self.nh * self.head, d)
        self.k_proj = Linear(self.nk * self.head, d)
        self.v_proj = Linear(self.nk * self.head, d)
        self.o_proj = Linear(d, self.nh * self.head)

    def forward(self, x):
        B, T, _ = x.shape
        q = self.q_proj(x).reshape(B, T, self.nh, self.head).transpose(1, 2)
        k = self.k_proj(x).reshape(B, T, self.nk, self.head).transpose(1, 2)
        v = self.v_proj(x).reshape(B, T, self.nk, self.head).transpose(1, 2)
        k, v = (t.repeat_interleave(self.nh // self.nk, 1) for t in (k, v))
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        return self.o_proj(y.transpose(1, 2).reshape(B, T, -1))


class MLP(nn.Module):
    """Squared-ReLU MLP. The square is taken in fp32 and scaled down around the
    second matmul so fp16 weights cannot overflow."""

    SCALE = 16.0

    def __init__(self, c):
        super().__init__()
        self.up_proj = Linear(c["intermediate_size"], c["hidden_size"])
        self.down_proj = Linear(c["hidden_size"], c["intermediate_size"])

    def forward(self, x):
        h = F.relu(self.up_proj(x)).square()
        return self.down_proj(h / self.SCALE) * self.SCALE


class Conditioning(nn.Module):
    def __init__(self, c):
        super().__init__()
        d, n, r = c["hidden_size"], c["loop_conditioning_hidden_size"], c["loop_adapter_rank"]
        self.gamma_head = Linear(d, n, bias=True)
        self.beta_head = Linear(d, n, bias=True)
        self.gate_head = Linear(d, n, bias=True)
        self.adapter_gate = Linear(r, n, bias=True)
        self.down_proj = Linear(r, d)
        self.up_proj = Linear(d, r)


class Layer(nn.Module):
    def __init__(self, c, index):
        super().__init__()
        kind = c["layer_types"][index]
        self.norm = RMSNorm(c["hidden_size"], c["rms_norm_eps"])
        self.mixer = {"linear_attention": GDP, "full_attention": Attention, "mlp": MLP}[kind](c)
        self.loop_conditioning = Conditioning(c) if index >= c["n_input_layers"] else None

    def forward(self, x, cond=None):
        h = self.norm(x)
        gate = None
        if cond is not None:
            lc = self.loop_conditioning
            h = h * (lc.gamma_head(cond) + 1.0) + lc.beta_head(cond)
            gate = lc.gate_head(cond) + 1.0
            h = h + lc.up_proj(lc.down_proj(h) * lc.adapter_gate(cond))
        h = self.mixer(h)
        if gate is not None:
            h = h * gate
        return x + h


# ------------------------------------------------------------------------- model

class Dory2(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.c = c
        d, v, n = c["hidden_size"], c["vocab_size"], c["loop_conditioning_hidden_size"]
        self.checkpointing = False
        # When set to a set of layer indices, layers executed before the first of
        # them run under torch.no_grad(): no activation graph and no checkpoint
        # recomputation is needed for the frozen prefix during group-wise training.
        self.grad_layers = None
        # When set to a set of layer indices, only those layers are wrapped in
        # gradient checkpointing (the others keep their activations in memory).
        self.checkpoint_filter = None
        self.model = nn.Module()
        m = self.model
        m.embed_tokens = nn.Module()
        m.embed_tokens.weight = nn.Parameter(torch.empty(v, d), requires_grad=False)
        m.layers = nn.ModuleList(Layer(c, i) for i in range(c["num_hidden_layers"]))
        m.norm_f = RMSNorm(d, c["rms_norm_eps"])
        m.loop_conditioner = nn.Module()
        m.loop_conditioner.mlp = nn.Sequential(
            Linear(n, 2 * n, bias=True), nn.SiLU(), Linear(n, n, bias=True))
        seam = m.loop_seam = nn.Module()
        seam.entry_gamma = Linear(d, n, bias=True)
        seam.entry_beta = Linear(d, n, bias=True)
        seam.exit_gate = Linear(d, n, bias=True)
        seam.input_mix = Linear(d, n, bias=True)
        seam.entry_norm = nn.Module()
        seam.entry_norm.weight = nn.Parameter(torch.empty(d), requires_grad=False)
        su = m.state_update = nn.Module()
        su.proj = Linear(d, d, bias=True)
        su.base_alpha_raw = nn.Parameter(torch.empty(d), requires_grad=False)
        self.lm_head = Linear(v, d)

    def condition(self, progress, budget, device):
        # Claude 2026-12-30: the sin/cos input has no weights and only ~10 possible
        # (progress, budget) values, so build each once and keep it on the device
        # instead of rebuilding it from Python floats on every forward (suspected
        # ~27 ms host stall per micro-step). Same values, same gradients.
        cache = self.__dict__.setdefault("_cond_cache", {})
        key = (round(float(progress), 6), round(float(budget), 6), str(device))
        inp = cache.get(key)
        if inp is None:
            half = self.c["loop_conditioning_hidden_size"] // 2
            with torch.no_grad():
                freq = torch.exp(torch.arange(half, device=device, dtype=torch.float32)
                                 * (-math.log(100.0) / half))

                def embed(value):
                    args = freq * (100.0 * value)
                    return torch.cat([torch.cos(args), torch.sin(args)])

                inp = torch.cat([embed(progress), embed(budget)])
            cache[key] = inp
        return self.model.loop_conditioner.mlp(inp)

    def run_layer(self, i, x, cond):
        layer = self.model.layers[i]
        ckpt = (self.checkpointing and torch.is_grad_enabled()
                and (self.checkpoint_filter is None or i in self.checkpoint_filter))
        if ckpt:
            if cond is None:
                return checkpoint(layer, x, use_reentrant=False)
            return checkpoint(layer, x, cond, use_reentrant=False)
        return layer(x, cond)

    def forward(self, ids, loops=2):
        c, m = self.c, self.model
        n_in, n_rec = c["n_input_layers"], c["n_recurrent_layers"]
        max_loops = c["loop_conditioning_max_loops"]
        grad_layers = self.grad_layers
        grad_on = grad_layers is None

        def run(i, x, cond):
            nonlocal grad_on
            if not grad_on and i in grad_layers:
                grad_on = True
            if grad_on:
                return self.run_layer(i, x, cond)
            with torch.no_grad():
                return self.run_layer(i, x, cond)

        x = F.embedding(ids, m.embed_tokens.weight).float()
        for i in range(n_in):
            x = run(i, x, None)
        input_h = state = x
        budget = min(loops, max_loops) / max_loops
        conds = [self.condition((k + 1) / loops, budget, ids.device) for k in range(loops)]
        alpha = F.softplus(m.state_update.base_alpha_raw.float())
        seam = m.loop_seam
        for k, cond in enumerate(conds):
            loop_input = state + input_h
            x = loop_input
            if k > 0:
                x = rms_norm(x, seam.entry_norm.weight, c["rms_norm_eps"])
                x = x * (seam.entry_gamma(cond) + 1.0) + seam.entry_beta(cond)
                x = x + input_h * seam.input_mix(cond)
            for i in range(n_in, n_in + n_rec):
                x = run(i, x, cond)
            step = torch.sigmoid(m.state_update.proj(loop_input)) * alpha
            new_state = state + step * (x - state)
            gate = seam.exit_gate(cond) + (1.0 if k == 0 else 0.0)
            state = state + (new_state - state) * gate
        x = state
        for i in range(n_in + n_rec, c["num_hidden_layers"]):
            x = run(i, x, conds[-1])
        return m.norm_f(x)

    def logits(self, hidden):
        return self.lm_head(hidden)


def load_dory2(path, device="cpu", dtype=torch.float16):
    """Build the model and stream the safetensors weights straight to `device`."""
    from safetensors import safe_open

    path = Path(path)
    config = json.loads((path / "config.json").read_text())
    with torch.device("meta"):
        model = Dory2(config)
    wanted = dict(model.named_parameters())
    loaded = {}
    for shard in sorted(path.glob("*.safetensors")):
        with safe_open(shard, framework="pt", device=("cpu" if str(device).startswith("tpu") else str(device))) as f:
            for name in f.keys():
                if name not in wanted:
                    raise KeyError(f"unexpected tensor in checkpoint: {name}")
                tensor = f.get_tensor(name)
                if tensor.shape != wanted[name].shape:
                    raise ValueError(f"{name}: {tuple(tensor.shape)} != {tuple(wanted[name].shape)}")
                loaded[name] = nn.Parameter(tensor.to(device=device, dtype=dtype), requires_grad=False)
    missing = sorted(set(wanted) - set(loaded))
    if missing:
        raise KeyError(f"{len(missing)} tensors missing, e.g. {missing[:5]}")
    model.load_state_dict(loaded, assign=True, strict=True)
    return model


def add_lora(model, rank=16, alpha=32):
    """LoRA on every matmul weight of the decoder layers. Returns the trainable params."""
    for module in model.model.layers.modules():
        if isinstance(module, Linear) and module.weight.shape[1] == model.c["hidden_size"] \
                or isinstance(module, Linear) and module.weight.shape[0] == model.c["hidden_size"]:
            if min(module.weight.shape) > rank * 2:
                module.add_lora(rank, alpha)
    return [p for p in model.parameters() if p.requires_grad]


def lora_state(model):
    return {n: p.detach().cpu() for n, p in model.named_parameters() if p.requires_grad}


def load_lora_state(model, state):
    params = dict(model.named_parameters())
    for name, value in state.items():
        params[name].data.copy_(value)
