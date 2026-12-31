"""Gated delta product attention for Dory 2.0's exact head shape, as two Pallas TPU kernels (fwd, bwd).

The recurrence per value head h (S is K x V, K=64, V=32), with key head h // R (R = 12):
    S_t = exp(g_t) S_{t-1} + beta_t k_t (v_t - exp(g_t) S_{t-1}^T k_t)^T
    o_t = K^-0.5 S_t^T q_t
Dory's structure: m=3 sub-steps per token, g nonzero only on the first sub-step of a token, and only
the output after the last sub-step is used.

No per-head matrix is ever built or inverted. The 12 value heads of a key head share one dense state
[K=64 x W=R*V=384] (no lane padding). Tokens are walked in blocks of b:
    R = X S                                   X [4b, K]: per token the rows k_0, k_1, k_2, q
    P = X K^T                                 [4b, 3b], exact (q and k are bf16)
    for each token j:                         R has one row per read, one column per value lane
        R *= a_j                              a = exp(g), one scalar per head
        for s in 0..2:  u = v_js - R[k_js];  d = beta_js u;  R += P[:, js] d^T
        o_j = R[q_j]
    S = A S + K^T (A_after d)                 K [3b, K]; A = product of the block's a
P and the q/k rows are shared by all 12 heads; only the decays a and beta are per head, and those are
plain row operations. The matmuls (X S, K^T d) are shared-weight and block sized. fp32 operands are
split into two bf16 halves (q and k are exact in bf16).

Backward (the same walk mirrored, giving d_bar):
  * v_bar = beta d_bar, beta_bar = <u, d_bar> per head.
  * g needs no extra state: scaling the state at token j scales exactly the part of every later
    output that came from before j, which gives
        g_bar_j = sum_{tokens i >= j} ( <o_i, o_bar_i> - sum_s <v_is, v_bar_is> )        per head.
  * q_bar, k_bar: the parts through the block-start state are two matmuls; the parts through P inside
    a block are P_bar[row, col] = <r_bar_row, d_col * decay(col token -> row token)>, computed by
    splitting the block in halves (the decay factorises at the split point, never dividing), then
    q_bar/k_bar += P_bar K, P_bar^T X.

XLA only reshapes and transposes; everything per-lane is made inside the kernels. g_bar's sum over
later tokens is carried by the backward kernel.

The layer's short conv has kernels too (conv_silu, and conv_values, which also emits the values in
the layout the GDP kernels read, so they are never transposed in either direction).

Preconditions: g is zero on sub-steps 1 and 2 (Dory builds it that way) and its gradient is returned
only for sub-step 0 (the others are constants in Dory; they get zero). q and k are L2-normalised and
are used at bf16 precision, v at bf16 (as the current training does). No initial state, no segments.
"""
import dataclasses
import functools

import jax
import jax.numpy as jnp
import numpy as np
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

M = 3           # Householder sub-steps per token
ROWS = M + 1    # reads per token: k_0, k_1, k_2, q


@dataclasses.dataclass(frozen=True)
class Config:
    block: int = 8            # tokens per block (power of two)
    blocks: int = 8           # blocks per grid step; also the state checkpoint interval
    groups: int = 8           # (batch, key head) pairs walked together in one grid step
    precision: str = "split"  # fp32 operands of the in-kernel matmuls: "split" (bf16 halves) or "bf16"
    pbar: str = "split"       # the same, for the q/k gradient matmuls inside a block
    vmem_mb: int = 100


# ---------------------------------------------------------------- in-kernel linear algebra

_F32, _BF16 = jnp.float32, jnp.bfloat16


def _dot(a, b, dims, how="split", exact_a=False, exact_b=False):
    """fp32 a.b on the MXU, batched over the leading axis. exact_*: that operand is exact in bf16."""
    def mm(x, y):
        return jax.lax.dot_general(x, y, (dims, ((0,), (0,))), preferred_element_type=_F32)

    ah, bh = a.astype(_BF16), b.astype(_BF16)
    out = mm(ah, bh)
    if how == "bf16":
        return out
    if not exact_b:
        out = out + mm(ah, (b - bh.astype(_F32)).astype(_BF16))
    if not exact_a:
        out = out + mm((a - ah.astype(_F32)).astype(_BF16), bh)
    return out


def _lanes(x, e):
    """Per-head values [G, n, R] -> per-lane [G, n, W] (e: [R, W] indicator, exact)."""
    return _dot(x, jnp.broadcast_to(e, (x.shape[0],) + e.shape), ((2,), (1,)), exact_b=True)


def _heads(y, e):
    """Per-lane [G, n, W] -> per-head sums [G, n, R]."""
    return _dot(y, jnp.broadcast_to(e, (y.shape[0],) + e.shape), ((2,), (2,)), exact_b=True)


def _row(a, i):
    return a[i:i + 1, :]


def _outer_add(acc, coef, col, row):
    """acc [n, W] += coef[:, col] (a column of shared weights) * row [1, W]."""
    c = jnp.broadcast_to(coef[:, col:col + 1], acc.shape)
    return acc + c * jnp.broadcast_to(row, acc.shape)


def _scale(a, row):
    return a * jnp.broadcast_to(row, a.shape)


def _per_token(rows, n):
    """One [1, W] row per token -> [n*len(rows), W], each row repeated n times."""
    return jnp.concatenate([jnp.broadcast_to(r, (n, r.shape[1])) for r in rows], axis=0)


def _decays(a, b):
    """Per token rows a_j [1, W] -> (after[j] = prod a_i, i>j;  total = prod of the block)."""
    after = [None] * b
    acc = jnp.ones_like(_row(a, 0))
    for j in range(b - 1, -1, -1):
        after[j] = acc
        acc = acc * _row(a, j)
    return after, acc


# ---------------------------------------------------------------- forward kernel

def _fwd_kernel(x_ref, k_ref, v_ref, beta_ref, a_ref, e_ref, o_ref, u_ref, ck_ref, s_ref, *, cfg):
    G, b = cfg.groups, cfg.block

    @pl.when(pl.program_id(1) == 0)
    def _():
        s_ref[...] = jnp.zeros_like(s_ref)

    for g in range(G):
        ck_ref[g, 0] = s_ref[g]
    e = e_ref[...]

    def block(n, s):                                     # s [G, K, W]
        x, k = x_ref[:, n], k_ref[:, n]
        scal = _lanes(jnp.concatenate([beta_ref[:, n], a_ref[:, n]], axis=1), e)     # [G, 4b, W]
        r = _dot(x, s, ((2,), (1,)), cfg.precision, exact_a=True)                    # [G, 4b, W]
        p = jax.lax.dot_general(x, k, (((2,), (2,)), ((0,), (0,))), preferred_element_type=_F32)  # [G,4b,3b]
        dds, totals = [], []
        for g in range(G):
            R, P = r[g], p[g]
            v = [v_ref[g, i, pl.ds(n * b, b)].astype(_F32) for i in range(M)]     # per sub-step [b, W]
            beta, a = scal[g, :M * b], scal[g, M * b:]
            ds, us, os_ = [], [], []
            for j in range(b):
                R = _scale(R, _row(a, j))
                d = []
                for i in range(M):
                    u = _row(v[i], j) - _row(R, ROWS * j + i)
                    us.append(u)
                    d.append(_row(beta, M * j + i) * u)
                    R = _outer_add(R, P, M * j + i, d[i])
                os_.append(_row(R, ROWS * j + M))
                ds.append(d)
            o_ref[g, n] = jnp.concatenate(os_, axis=0)
            u_ref[g, n] = jnp.concatenate(us, axis=0)
            after, total = _decays(a, b)
            dds.append(jnp.concatenate([d for dt in ds for d in dt], axis=0) * _per_token(after, M))
            totals.append(total)
        ab = jnp.stack(totals)                           # [G, 1, W]
        return (s * jnp.broadcast_to(ab, s.shape)
                + _dot(k, jnp.stack(dds), ((1,), (1,)), cfg.precision, exact_a=True))

    s_ref[...] = jax.lax.fori_loop(0, cfg.blocks, block, s_ref[...])


# ---------------------------------------------------------------- backward kernel

def _level_scales(a, b):
    """Row scales for P_bar above level 0 (level 0, same token, has no decay). Level l: rows in the
    right half of a node and columns in its left half, decay split at the middle.
    Returns [(left[j], right[m])]."""
    one = jnp.ones_like(_row(a, 0))
    levels = []
    h = b // 2
    while h:
        left, right = [one] * b, [one] * b
        for lo in range(0, b, 2 * h):
            mid = lo + h
            acc = one
            for j in range(mid, mid + h):                 # row token j: a_mid ... a_j
                acc = acc * _row(a, j)
                left[j] = acc
            acc = one
            for m in range(mid - 1, lo - 1, -1):          # col token m: a_{m+1} ... a_{mid-1}
                right[m] = acc
                acc = acc * _row(a, m)
        levels.append((left, right))
        h //= 2
    return levels


def _bwd_kernel(x_ref, k_ref, v_ref, beta_ref, a_ref, u_ref, o_ref, do_ref, ck_ref, e_ref, mask_ref,
                vbar_ref, bbar_ref, gbar_ref, xbar_ref, kbar_ref, sb_ref, st_ref, gs_ref, *, cfg):
    G, b, nb = cfg.groups, cfg.block, cfg.blocks

    @pl.when(pl.program_id(1) == 0)          # grid steps arrive last chunk first
    def _():
        sb_ref[...] = jnp.zeros_like(sb_ref)
        gs_ref[...] = jnp.zeros_like(gs_ref)

    e = e_ref[...]
    mask = mask_ref[...]                      # [levels, 4b, 3b]

    # 1. recompute the state entering every block of this chunk
    def redo(n, s):
        st_ref[:, n] = s
        scal = _lanes(jnp.concatenate([beta_ref[:, n], a_ref[:, n]], axis=1), e)
        dds, totals = [], []
        for g in range(G):
            d = scal[g, :M * b] * u_ref[g, n]
            a = scal[g, M * b:]
            after, total = _decays(a, b)
            dds.append(jnp.concatenate([d[M * j:M * j + M] * jnp.broadcast_to(after[j], (M,) + after[j].shape[1:])
                                        for j in range(b)], axis=0))
            totals.append(total)
        return (s * jnp.broadcast_to(jnp.stack(totals), s.shape)
                + _dot(k_ref[:, n], jnp.stack(dds), ((1,), (1,)), cfg.precision, exact_a=True))

    jax.lax.fori_loop(0, nb, redo, ck_ref[:, 0])

    # 2. walk the blocks backwards
    def block(i, carry):
        sb, gs = carry               # adjoint of the state after the block; g_bar summed over later tokens
        n = nb - 1 - i
        x, k = x_ref[:, n], k_ref[:, n]
        scal = _lanes(jnp.concatenate([beta_ref[:, n], a_ref[:, n]], axis=1), e)
        pt = jax.lax.dot_general(k, x, (((2,), (2,)), ((0,), (0,))), preferred_element_type=_F32)  # [G,3b,4b]
        dext = _dot(k, sb, ((2,), (1,)), cfg.precision, exact_a=True)                  # [G,3b,W] = K sb
        r0s, dds, totals, gts, udbs, lhs, rhs, gsums = [], [], [], [], [], [], [], []
        for g in range(G):
            P = pt[g]
            beta, a = scal[g, :M * b], scal[g, M * b:]
            u, o, ob = u_ref[g, n], o_ref[g, n], do_ref[g, n]
            v = [v_ref[g, i, pl.ds(n * b, b)].astype(_F32) for i in range(M)]
            d = beta * u
            after, total = _decays(a, b)
            # d_bar rows: starts with the part through the state after the block (K sb); the walk
            # below decays it token by token and adds the reads inside the block
            acc = dext[g]
            dbar, rb, gt = [None] * (M * b), [None] * (ROWS * b), [None] * b
            ubars = [[None] * b for _ in range(M)]
            running = gs[g:g + 1, 0, :]
            for j in reversed(range(b)):
                if j + 1 < b:
                    acc = _scale(acc, _row(a, j + 1))
                q_row = _row(ob, j)
                rb[ROWS * j + M] = q_row
                acc = _outer_add(acc, P, ROWS * j + M, q_row)
                gj = _row(o, j) * q_row
                for s_ in reversed(range(M)):
                    t = _row(acc, M * j + s_)
                    dbar[M * j + s_] = t
                    ubar = _row(beta, M * j + s_) * t
                    ubars[s_][j] = ubar
                    gj = gj - _row(v[s_], j) * ubar
                    rb[ROWS * j + s_] = -ubar
                    if j or s_:
                        acc = _outer_add(acc, P, ROWS * j + s_, -ubar)
                running = running + gj               # tokens are walked last first: a suffix sum
                gt[j] = running
            gsums.append(running)
            dbar = jnp.concatenate(dbar, axis=0)
            for s_ in range(M):
                vbar_ref[g, s_, pl.ds(n * b, b)] = jnp.concatenate(ubars[s_], axis=0).astype(_BF16)
            udbs.append(u * dbar)
            gts.append(jnp.concatenate(gt, axis=0))
            pre, acc_ = [None] * b, None
            for j in range(b):
                acc_ = _row(a, j) if acc_ is None else acc_ * _row(a, j)
                pre[j] = acc_
            rbar = jnp.concatenate(rb, axis=0)           # [4b, W]
            r0s.append(rbar * _per_token(pre, ROWS))
            dds.append(d * _per_token(after, M))
            totals.append(total)
            lhs.append(rbar)                             # level 0 of P_bar: same token, no decay
            rhs.append(d)
            for left, right in _level_scales(a, b):
                lhs.append(rbar * _per_token(left, ROWS))
                rhs.append(d * _per_token(right, M))
        bbar_ref[:, n] = _heads(jnp.stack(udbs), e)                                  # [G,3b,R]
        gbar_ref[:, n] = _heads(jnp.stack(gts), e)                                   # [G,b,R]
        # P_bar = sum over levels of masked (r_bar . left) (d . right)^T
        nl = mask.shape[0]
        mm = _dot(jnp.stack(lhs), jnp.stack(rhs), ((2,), (2,)), cfg.pbar)            # [G*nl,4b,3b]
        pbar = []
        for g in range(G):
            acc = mm[g * nl] * mask[0]
            for lv in range(1, nl):
                acc = acc + mm[g * nl + lv] * mask[lv]
            pbar.append(acc)
        pbar = jnp.stack(pbar)                                                       # [G,4b,3b]
        r0 = jnp.stack(r0s)                                                          # [G,4b,W]
        xbar_ref[:, n] = (_dot(r0, st_ref[:, n], ((2,), (2,)), cfg.precision)        # [G,4b,K]
                          + _dot(pbar, k, ((2,), (1,)), cfg.pbar, exact_b=True))
        kbar_ref[:, n] = (_dot(jnp.stack(dds), sb, ((2,), (2,)), cfg.precision)      # [G,3b,K]
                          + _dot(pbar, x, ((1,), (1,)), cfg.pbar, exact_b=True))
        return (sb * jnp.broadcast_to(jnp.stack(totals), sb.shape)
                + _dot(x, r0, ((1,), (1,)), cfg.precision, exact_a=True)), jnp.stack(gsums)

    sb_ref[...], gs_ref[...] = jax.lax.fori_loop(0, nb, block, (sb_ref[...], gs_ref[...]))


# ---------------------------------------------------------------- kernel calls

def _params(cfg):
    return pltpu.CompilerParams(dimension_semantics=("arbitrary", "arbitrary"),
                                vmem_limit_bytes=cfg.vmem_mb * 1024 * 1024)


def _spec(cfg, shape, size, nchunk=None):
    """Block (groups, size) of an array [N, chunks*size, ...]; nchunk given: chunks visited last first."""
    rest = tuple(shape[2:])
    zeros = (0,) * len(rest)

    def index(c, j):
        return (c, j if nchunk is None else nchunk - 1 - j) + zeros

    return pl.BlockSpec((cfg.groups, size) + rest, index)


def _vspec(cfg, W, nchunk=None):
    """Block of the values [N, M, T, W]: the chunk's tokens for every sub-step."""
    def index(c, j):
        return (c, 0, j if nchunk is None else nchunk - 1 - j, 0)

    return pl.BlockSpec((cfg.groups, M, cfg.blocks * cfg.block, W), index)


def _const_spec(shape):
    zeros = (0,) * len(shape)
    return pl.BlockSpec(tuple(shape), lambda c, j: zeros)


def _e(R, V):
    return jnp.asarray(np.kron(np.eye(R), np.ones((1, V))), _BF16)


def _mask(b):
    """[levels, 4b, 3b]: which (read row, d column) pairs each level of P_bar owns."""
    row = np.arange(ROWS * b)
    col = np.arange(M * b)
    rt, ct = (row // ROWS)[:, None], (col // M)[None, :]
    masks = [(rt == ct) & (row[:, None] % ROWS > col[None, :] % M)]
    h = b // 2
    while h:
        masks.append((rt // (2 * h) == ct // (2 * h)) & (rt % (2 * h) >= h) & (ct % (2 * h) < h))
        h //= 2
    return jnp.asarray(np.stack(masks), _F32)


def _fwd_call(args, cfg, R, V):
    x, k, v, beta, a = args
    N, nblk, _, K = x.shape
    W = R * V
    nb, b = cfg.blocks, cfg.block
    nchunk = nblk // nb
    e = _e(R, V)
    outs = [jax.ShapeDtypeStruct((N, nblk, b, W), _F32), jax.ShapeDtypeStruct((N, nblk, M * b, W), _F32),
            jax.ShapeDtypeStruct((N, nchunk, K, W), _F32)]
    return pl.pallas_call(
        functools.partial(_fwd_kernel, cfg=cfg),
        grid=(N // cfg.groups, nchunk),
        in_specs=[_vspec(cfg, W) if i == 2 else _spec(cfg, t.shape, nb) for i, t in enumerate(args)]
        + [_const_spec(e.shape)],
        out_specs=[_spec(cfg, outs[0].shape, nb), _spec(cfg, outs[1].shape, nb), _spec(cfg, outs[2].shape, 1)],
        out_shape=outs,
        scratch_shapes=[pltpu.VMEM((cfg.groups, K, W), _F32)],
        compiler_params=_params(cfg),
        name="gdp_fwd",
    )(*args, e)


def _bwd_call(args, cfg, R, V):
    x, k, v, beta, a, u, o, do, ck = args
    N, nblk, _, K = x.shape
    W = R * V
    nb, b = cfg.blocks, cfg.block
    nchunk = nblk // nb
    e, mask = _e(R, V), _mask(b)
    outs = [jax.ShapeDtypeStruct((N, M, nblk * b, W), _BF16), jax.ShapeDtypeStruct((N, nblk, M * b, R), _F32),
            jax.ShapeDtypeStruct((N, nblk, b, R), _F32), jax.ShapeDtypeStruct((N, nblk, ROWS * b, K), _F32),
            jax.ShapeDtypeStruct((N, nblk, M * b, K), _F32)]
    return pl.pallas_call(
        functools.partial(_bwd_kernel, cfg=cfg),
        grid=(N // cfg.groups, nchunk),
        in_specs=([_vspec(cfg, W, nchunk) if i == 2 else _spec(cfg, t.shape, nb, nchunk)
                   for i, t in enumerate(args[:8])] + [_spec(cfg, ck.shape, 1, nchunk)]
                  + [_const_spec(e.shape), _const_spec(mask.shape)]),
        out_specs=[_vspec(cfg, W, nchunk) if i == 0 else _spec(cfg, o_.shape, nb, nchunk)
                   for i, o_ in enumerate(outs)],
        out_shape=outs,
        scratch_shapes=[pltpu.VMEM((cfg.groups, K, W), _F32), pltpu.VMEM((cfg.groups, nb, K, W), _F32),
                        pltpu.VMEM((cfg.groups, 1, W), _F32)],
        compiler_params=_params(cfg),
        name="gdp_bwd",
    )(*args, e, mask)


# ---------------------------------------------------------------- layout in XLA

_FWD_IN = ("x", "k", "v", "beta", "a")


def _laid_out(v_shape, k_shape):
    """Is v already in the kernel layout [B*Hk, M, T, R*V] (from conv_values)?"""
    B, L, Hk = k_shape[:3]
    return tuple(v_shape[:3]) == (B * Hk, M, L // M)


def _dims(k_shape, g_shape, b):
    B, L, Hk, K = k_shape
    H, T = g_shape[2], L // M
    return B, T, Hk, K, H, H // Hk, B * Hk, T // b


def _pack(q, k, v, g, beta, cfg):
    """Model layout -> kernel layout: [N = B*Hk, nblk = T/b, rows, lanes]. Transposes only."""
    b = cfg.block
    B, T, Hk, K, H, R, N, nblk = _dims(k.shape, g.shape, b)
    qt = q[:, M - 1::M].astype(_BF16).reshape(B, T, 1, Hk, K)
    ks = k.astype(_BF16).reshape(B, T, M, Hk, K)

    def rows(a, n, w):                                  # [B,T,n,Hk,w] -> [N,nblk,n*b,w]
        return a.transpose(0, 3, 1, 2, 4).reshape(N, nblk, n * b, w)

    x = rows(jnp.concatenate([ks, qt], axis=2), ROWS, K)
    kk = rows(ks, M, K)
    if _laid_out(v.shape, k.shape):
        vv = v.astype(_BF16)
    else:
        W = v.shape[2] * v.shape[3] // Hk
        vv = v.astype(_BF16).reshape(B, T, M, Hk, W).transpose(0, 3, 2, 1, 4).reshape(N, M, T, W)
    bb = rows(beta.astype(_F32).reshape(B, T, M, Hk, R), M, R)
    a = rows(jnp.exp(g.astype(_F32)[:, 0::M]).reshape(B, T, 1, Hk, R), 1, R)
    return dict(x=x, k=kk, v=vv, beta=bb, a=a)


def _forward(q, k, v, g, beta, cfg):
    B, T, Hk, K, H, R, N, nblk = _dims(k.shape, g.shape, cfg.block)
    z = _pack(q, k, v, g, beta, cfg)
    V = z["v"].shape[-1] // R
    o, u, ck = _fwd_call([z[n] for n in _FWD_IN], cfg, R, V)
    # move whole key heads (R*V lanes); splitting R and V here makes XLA pick slow layouts for the caller
    out = (o.reshape(B, Hk, T, R * V).transpose(0, 2, 1, 3) * K ** -0.5).reshape(B, T, H, V)
    return out, (z, o, u, ck)


def _backward(dout, res, like, cfg):
    """like: (q, k, v, g, beta) ShapeDtypeStructs of the cotangents."""
    z, o, u, ck = res
    q, k, v, g, beta = like
    b = cfg.block
    B, T, Hk, K, H, R, N, nblk = _dims(k.shape, g.shape, b)
    W, L = z["v"].shape[-1], T * M
    V = W // R
    ob = (dout.astype(_F32) * K ** -0.5).reshape(B, T, Hk, W).transpose(0, 2, 1, 3).reshape(N, nblk, b, W)
    vbar, bbar, gtok, xbar, kbar = _bwd_call([z[n] for n in _FWD_IN] + [u, o, ob, ck], cfg, R, V)

    def back(a, n, w):                                                    # [N,nblk,n*b,w] -> [B,T,n,Hk,w]
        return a.reshape(B, Hk, T, n, w).transpose(0, 2, 3, 1, 4)

    xb = back(xbar, ROWS, K)
    qg = jnp.zeros((B, L, Hk, K), _F32).at[:, M - 1::M].set(xb[:, :, M])
    kg = (back(kbar, M, K) + xb[:, :, :M]).reshape(B, L, Hk, K)
    if _laid_out(v.shape, k.shape):
        vg = vbar
    else:
        vg = vbar.reshape(B, Hk, M, T, W).transpose(0, 3, 2, 1, 4).reshape(B, L, H, V)
    bg = back(bbar, M, R).reshape(B, L, H)
    gt = back(gtok, 1, R).reshape(B, T, H)                     # already summed over this and later tokens
    gg = jnp.zeros((B, L, H), _F32).at[:, 0::M].set(gt)
    return (qg.astype(q.dtype), kg.astype(k.dtype), vg.astype(v.dtype), gg.astype(g.dtype),
            bg.astype(beta.dtype))


# ---------------------------------------------------------------- depthwise causal conv + SiLU
#
# y[t] = silu( sum_i w[c, i] x[t - (width-1) + i] ) per channel c, x zero before the start.
# A block is the whole time axis of one batch row for some channels, so a time shift is a row shift.

def _down(x, k):
    """x[t-k], zeros for t < k."""
    return jnp.concatenate([jnp.zeros((k, x.shape[1]), x.dtype), x[:-k]], axis=0) if k else x


def _up(x, k):
    """x[t+k], zeros past the end."""
    return jnp.concatenate([x[k:], jnp.zeros((k, x.shape[1]), x.dtype)], axis=0) if k else x


def _taps(w, i, like):
    return jnp.broadcast_to(w[i:i + 1, :], like.shape)


def _conv(x, w):
    """x [T, C], w [width, C]."""
    n = w.shape[0]
    z = _taps(w, 0, x) * _down(x, n - 1)
    for i in range(1, n):
        z = z + _taps(w, i, x) * _down(x, n - 1 - i)
    return z


def _first(ref):
    """The leading-1 block dims of x-like (1, T, C) or values-like (1, 1, T, C) refs."""
    return (0,) * (ref.ndim - 2)


def _conv_fwd_kernel(x_ref, w_ref, o_ref):
    z = _conv(x_ref[0], w_ref[...])
    o_ref[_first(o_ref)] = (z / (1.0 + jnp.exp(-z))).astype(o_ref.dtype)


def _conv_bwd_kernel(x_ref, w_ref, dy_ref, dx_ref, dw_ref):
    x, w = x_ref[0], w_ref[...]
    n = w.shape[0]
    z = _conv(x, w)
    s = 1.0 / (1.0 + jnp.exp(-z))
    dz = dy_ref[_first(dy_ref)].astype(_F32) * (s * (1.0 + z * (1.0 - s)))
    dx = _taps(w, n - 1, x) * dz
    for k in range(1, n):
        dx = dx + _taps(w, n - 1 - k, x) * _up(dz, k)
    dx_ref[0] = dx
    for i in range(n):
        dw_ref[0, 0, i:i + 1, :] = jnp.sum(dz * _down(x, n - 1 - i), axis=0, keepdims=True)


def _conv_call(kernel, x, w, extra, outs, name):
    """x [B,T,C] f32, w [width, C] f32; grid over (batch row, channel block)."""
    B, T, C = x.shape
    width = w.shape[0]
    cb = 512 if C % 512 == 0 else 128
    row = pl.BlockSpec((1, T, cb), lambda b, c: (b, 0, c))
    taps = pl.BlockSpec((width, cb), lambda b, c: (0, c))
    specs = [row, taps] + [row] * len(extra)
    out_specs = [row if o.shape == x.shape else pl.BlockSpec((1, 1, width, cb), lambda b, c: (b, c, 0, 0))
                 for o in outs]
    return pl.pallas_call(
        kernel, grid=(B, C // cb), in_specs=specs, out_specs=out_specs,
        out_shape=outs, compiler_params=pltpu.CompilerParams(
            dimension_semantics=("parallel", "parallel"), vmem_limit_bytes=64 * 1024 * 1024),
        name=name,
    )(x, w, *extra)


@functools.partial(jax.custom_vjp, nondiff_argnums=(2,))
def _conv_silu(x, w, dtype):
    return _conv_call(_conv_fwd_kernel, x, w.T, [], [jax.ShapeDtypeStruct(x.shape, dtype)], "conv_silu")[0]


def _conv_silu_fwd(x, w, dtype):
    return _conv_silu(x, w, dtype), (x, w)


def _conv_silu_bwd(dtype, res, dy):
    x, w = res
    B, T, C = x.shape
    width = w.shape[1]
    cb = 512 if C % 512 == 0 else 128
    outs = [jax.ShapeDtypeStruct(x.shape, _F32), jax.ShapeDtypeStruct((B, C // cb, width, cb), _F32)]
    dx, dw = _conv_call(_conv_bwd_kernel, x, w.T, [dy], outs, "conv_silu_bwd")
    return dx.astype(x.dtype), dw.sum(0).transpose(0, 2, 1).reshape(C, width).astype(w.dtype)


_conv_silu.defvjp(_conv_silu_fwd, _conv_silu_bwd)


def conv_silu(x, w, dtype=jnp.float32):
    """silu(depthwise causal conv(x)): x [B,T,C] fp32, w [C, width] fp32 -> [B,T,C] in `dtype`.
    C must be a multiple of 128. Gradients for x and w."""
    if x.shape[2] % 128:
        raise ValueError(f"conv_silu: {x.shape[2]} channels is not a multiple of 128")
    return _conv_silu(x, w, dtype)


# The values' conv in one step with their layout: [B, T, M*Hk*W] (projection order: sub-step, value head,
# lane) -> the GDP kernel's [B*Hk, M, T, W]. One block is one (batch row, sub-step, key head).

def _values_call(kernel, x, w, extra, out_x, heads, name):
    B, T, C = x.shape
    width = w.shape[0]
    W = C // (M * heads)
    row = pl.BlockSpec((1, T, W), lambda b, m, h: (b, 0, m * heads + h))
    taps = pl.BlockSpec((width, W), lambda b, m, h: (0, m * heads + h))
    laid = pl.BlockSpec((1, 1, T, W), lambda b, m, h: (b * heads + h, m, 0, 0))
    part = pl.BlockSpec((1, 1, width, W), lambda b, m, h: (b, m * heads + h, 0, 0))
    if out_x:                       # backward: dx like x, dw partial sums
        outs = [jax.ShapeDtypeStruct(x.shape, _F32), jax.ShapeDtypeStruct((B, M * heads, width, W), _F32)]
        out_specs = [row, part]
    else:
        outs = [jax.ShapeDtypeStruct((B * heads, M, T, W), _BF16)]
        out_specs = [laid]
    return pl.pallas_call(
        kernel, grid=(B, M, heads), in_specs=[row, taps] + [laid] * len(extra), out_specs=out_specs,
        out_shape=outs, compiler_params=pltpu.CompilerParams(
            dimension_semantics=("parallel",) * 3, vmem_limit_bytes=64 * 1024 * 1024),
        name=name,
    )(x, w, *extra)


@functools.partial(jax.custom_vjp, nondiff_argnums=(2,))
def _conv_values(x, w, heads):
    return _values_call(_conv_fwd_kernel, x, w.T, [], False, heads, "conv_values")[0]


def _conv_values_fwd(x, w, heads):
    return _conv_values(x, w, heads), (x, w)


def _conv_values_bwd(heads, res, dy):
    x, w = res
    C, width = x.shape[2], w.shape[1]
    W = C // (M * heads)
    dx, dw = _values_call(_conv_bwd_kernel, x, w.T, [dy], True, heads, "conv_values_bwd")
    return dx.astype(x.dtype), dw.sum(0).transpose(0, 2, 1).reshape(C, width).astype(w.dtype)


_conv_values.defvjp(_conv_values_fwd, _conv_values_bwd)


def conv_values(x, w, heads):
    """conv_silu for the values, emitted in gdp_attention's layout.

    x [B,T,M*H*V] fp32 (the v projection), w [M*H*V, width]; heads = number of key heads. Returns bf16
    [B*heads, M, T, H*V//heads]; pass it to gdp_attention as v."""
    C = x.shape[2]
    if C % (M * heads) or (C // (M * heads)) % 128:
        raise ValueError(f"conv_values: {C} channels do not split into {M} x {heads} blocks of 128-lane rows")
    return _conv_values(x, w, heads)


# ---------------------------------------------------------------- public API

@functools.partial(jax.custom_vjp, nondiff_argnums=(5,))
def _gdp(q, k, v, g, beta, cfg):
    return _forward(q, k, v, g, beta, cfg)[0]


def _gdp_fwd(q, k, v, g, beta, cfg):
    out, res = _forward(q, k, v, g, beta, cfg)
    return out, (res, q[:0], k[:0], v[:0], g[:0], beta[:0])   # empty slices carry the input dtypes


def _gdp_bwd(cfg, saved, dout):
    res, q0, k0, v0, g0, b0 = saved
    B, T, H, V = dout.shape
    N, K, L = res[0]["x"].shape[0], res[0]["x"].shape[3], T * M
    Hk = N // B
    vshape = (N, M, T, v0.shape[3]) if v0.shape[1] == M else (B, L, H, V)
    shapes = [(B, L, Hk, K), (B, L, Hk, K), vshape, (B, L, H), (B, L, H)]
    like = [jax.ShapeDtypeStruct(s, a.dtype) for s, a in zip(shapes, (q0, k0, v0, g0, b0))]
    return _backward(dout, res, like, cfg)


_gdp.defvjp(_gdp_fwd, _gdp_bwd)


def gdp_attention(q, k, v, g, beta, *, last_substep_only=True, config=Config()):
    """q, k [B,L,Hk,K] (L2-normalised); v [B,L,H,V] or conv_values' [B*Hk,3,T,H*V//Hk]; g, beta [B,L,H]; L = 3 T.

    Returns [B,T,H,V] fp32 (the output after each token's last sub-step), or, with
    last_substep_only=False, tokamax's general [B,L,H,V] kernel (all sub-steps, any g).
    """
    if not last_substep_only:
        import tokamax
        out, _ = tokamax.ops.gated_delta_net(query=q, key=k, value=v, gate=g, beta=beta,
                                             use_qk_l2norm=False, chunk_size=128, implementation="mosaic")
        return out
    B, L, Hk, K = k.shape
    T = L // M
    if L % M or T % (config.block * config.blocks) or (B * Hk) % config.groups or config.block & (config.block - 1):
        raise ValueError(f"shape {k.shape} does not fit {config}")
    return _gdp(q, k, v, g, beta, config)
