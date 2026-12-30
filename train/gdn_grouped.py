"""Grouped-head Gated DeltaNet for Dory GDP layers on TorchTPU.

Written by Claude on 2026-12-30, with DeepSeek, for the Dory TPU run.

Wraps `tokamax.ops.gated_delta_net` (tokamax 0.0.19; KDA Pallas/Mosaic kernels with
native GQA) as PyTorch ops via `torch.tpu.pallas.jax_op`:

    query, key : [B, L, H_QK, K]   key heads only (8 for Dory), NOT repeated to 96
    value      : [B, L, H_V, V]    value heads (96), H_V % H_QK == 0
    gate       : [B, L, H_V]       natural-log decay <= 0 (no broadcast over K)
    beta       : [B, L, H_V]       in [0, 1]
    returns    : [B, L, H_V, V]

Value head h reads key head h // (H_V // H_QK), the same consecutive grouping
as `repeat_interleave(H_V // H_QK, dim=2)` (tokamax uses `jnp.repeat`).
Scale is K ** -0.5, as in delta_rule / delta_rule_tpu. q and k must already be
L2-normalised (use_qk_l2norm=False).

Backward modes (env DORY_GDN_MODE):
  residuals  (default) the forward runs jax.vjp and hands the pullback's leaves
             (the kernel's own residuals) to torch, so backward runs only the
             VJP kernels, with no forward recompute.
  recompute  saves the inputs; backward runs jax.vjp again (one extra forward).
Under no_grad, the forward runs without residuals.
"""
import os
from collections.abc import Sequence

import jax
import torch
import torch_tpu  # noqa: F401  (registers torch.tpu)
import tokamax

CHUNK = int(os.environ.get("DORY_GDN_CHUNK", "64"))
# Optional kernel config (Claude, 2026-12-30), e.g. DORY_GDN_CFG="two_pass_bf16=1,mini_batch=24".
# Keys: two_pass_bf16, rematerialize_for_backward, single_kernel_fwd (0/1), mini_batch (int).
# DORY_GDN_DTYPE=bf16 feeds q/k/v to the kernel in bf16 (gate and beta stay fp32).
_CFG_SPEC = os.environ.get("DORY_GDN_CFG", "")
QKV_DTYPE = torch.bfloat16 if os.environ.get("DORY_GDN_DTYPE") == "bf16" else torch.float32


def _install_config():
    if not _CFG_SPEC:
        return
    from tokamax._src.ops.kda import api as kapi
    from tokamax._src.ops.kda.pallas_mosaic_tpu import Config
    kw = {"chunk_size": CHUNK}
    for item in _CFG_SPEC.split(","):
        key, val = item.split("=")
        kw[key] = int(val) if key == "mini_batch" else val == "1"
    kapi.GDN_IMPLEMENTATIONS["mosaic_tpu"] = kapi.GDN_IMPLEMENTATIONS["mosaic_tpu"].replace(config=Config(**kw))


_install_config()
_PULL_TREES = {}  # (chunk, leaf signature) -> treedef of the jax.vjp pullback


def _sig(arrs):
    return tuple((tuple(a.shape), str(a.dtype)) for a in arrs)


def _gdn(q, k, v, g, b, chunk):
    out, _ = tokamax.ops.gated_delta_net(
        query=q, key=k, value=v, gate=g, beta=b,
        use_qk_l2norm=False, chunk_size=chunk, implementation="mosaic")
    return out


# jax_op needs real (non-string) annotations; non-tensor args become static.
def _plain_jax(q: jax.Array, k: jax.Array, v: jax.Array, g: jax.Array, b: jax.Array,
               chunk: int) -> jax.Array:
    return _gdn(q, k, v, g, b, chunk)


def _fwd_jax(q: jax.Array, k: jax.Array, v: jax.Array, g: jax.Array, b: jax.Array,
             chunk: int) -> tuple[jax.Array, ...]:
    out, pull = jax.vjp(lambda *a: _gdn(*a, chunk), q, k, v, g, b)
    leaves, tree = jax.tree.flatten(pull)
    _PULL_TREES[(chunk, _sig(leaves))] = tree
    return (out, *leaves)


def _bwd_jax(dout: jax.Array, leaves: Sequence[jax.Array], chunk: int) -> tuple[jax.Array, ...]:
    leaves = list(leaves)
    tree = _PULL_TREES[(chunk, _sig(leaves))]
    pull = jax.tree.unflatten(tree, leaves)
    return tuple(pull(dout))


def _bwd_recompute_jax(q: jax.Array, k: jax.Array, v: jax.Array, g: jax.Array, b: jax.Array,
                       dout: jax.Array, chunk: int) -> tuple[jax.Array, ...]:
    _, pull = jax.vjp(lambda *a: _gdn(*a, chunk), q, k, v, g, b)
    return tuple(pull(dout))


_OPS = {}


def _ops():
    if not _OPS:
        jo = torch.tpu.pallas.jax_op
        _OPS["plain"] = jo("dory::gdn_grouped", _plain_jax)
        _OPS["fwd"] = jo("dory::gdn_grouped_fwd", _fwd_jax)
        _OPS["bwd"] = jo("dory::gdn_grouped_bwd", _bwd_jax)
        _OPS["bwd_rc"] = jo("dory::gdn_grouped_bwd_rc", _bwd_recompute_jax)
    return _OPS


class _GDNFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, k, v, g, b, chunk, mode):
        ops = _ops()
        ctx.chunk, ctx.mode = chunk, mode
        if mode == "residuals":
            outs = ops["fwd"](q, k, v, g, b, chunk)
            ctx.save_for_backward(*outs[1:])
            ctx.out_dtype = outs[0].dtype
            return outs[0]
        ctx.save_for_backward(q, k, v, g, b)
        out = ops["plain"](q, k, v, g, b, chunk)
        ctx.out_dtype = out.dtype
        return out

    @staticmethod
    def backward(ctx, dout):
        ops = _ops()
        saved = ctx.saved_tensors
        dout = dout.to(ctx.out_dtype).contiguous()
        if ctx.mode == "residuals":
            grads = ops["bwd"](dout, list(saved), ctx.chunk)
        else:
            grads = ops["bwd_rc"](*saved, dout, ctx.chunk)
        return (*grads, None, None)


def gdn_grouped(q, k, v, g, beta, chunk=None, mode=None):
    """q, k [B,L,Hk,K] (normalised, key heads only); v [B,L,H,V]; g, beta [B,L,H]."""
    chunk = CHUNK if chunk is None else chunk
    mode = mode or os.environ.get("DORY_GDN_MODE", "residuals")
    L = q.shape[1]
    if L % chunk:
        raise ValueError(f"sequence length {L} not divisible by chunk {chunk}")
    args = [x.to(QKV_DTYPE).contiguous() for x in (q, k, v)] + [x.float().contiguous() for x in (g, beta)]
    if not (torch.is_grad_enabled() and any(x.requires_grad for x in args)):
        return _ops()["plain"](*args, chunk).to(v.dtype)
    return _GDNFn.apply(*args, chunk, mode).to(v.dtype)
