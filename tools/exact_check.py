"""Claude: is the stock GDN-2 kernel (HIGHEST, chunk 32) accurate on layers whose decay inside one
chunk passes the ~87 fp32 underflow point? Compare the kernel output with the model's own torch
delta_rule run in float64 (exp underflows only past ~745) on the captured layer inputs.

  TPU_VISIBLE_DEVICES= nice -n 19 taskset -c 150-179 python exact_check.py math_05 math_06 ...
"""
import os
import sys
os.environ["TORCH_DEVICE_BACKEND_AUTOLOAD"] = "0"
os.environ["JAX_PLATFORMS"] = "cpu"
sys.path.insert(0, "/workspace/code")
sys.modules["tokamax.experimental.torch_tpu.ops.gdn2"] = None
import numpy as np
import torch
torch.set_num_threads(16)
import dory2_torchtpu as dory2
import jax.numpy as jnp
from tokamax._src.ops.experimental.gdn2 import pallas_mosaic_tpu_kernel as fk

for name in sys.argv[1:]:
    d = np.load(f"/tmp/dory/layer_act/{name}.npz")
    q, k, v, g, beta = (d[n] for n in ("q", "k", "v", "g", "beta"))
    B, T, H, K = q.shape
    V = v.shape[-1]
    decay_h = (-np.cumsum(g.reshape(B, T // 32, 32, H), 2)).max(axis=(0, 1, 2))  # per head
    with torch.no_grad():
        ref, _ = dory2.delta_rule(*(torch.from_numpy(x).double() for x in (q, k, v, g, beta)))
        ref32, _ = dory2.delta_rule(*(torch.from_numpy(x).float() for x in (q, k, v, g, beta)))
    ref, ref32 = ref.numpy(), ref32.double().numpy()
    f32 = lambda x: jnp.asarray(x, jnp.float32)  # noqa: E731
    out = np.asarray(fk.gdn2_pallas_fwd(f32(q), f32(k), f32(v), f32(np.broadcast_to(g[..., None], (B, T, H, K))),
                                        f32(np.broadcast_to(beta[..., None], (B, T, H, K))),
                                        f32(np.broadcast_to(beta[..., None], (B, T, H, V))), chunk_size=32)[0], np.float64)
    out16 = np.asarray(fk.gdn2_pallas_fwd(f32(q), f32(k), f32(v), f32(np.broadcast_to(g[..., None], (B, T, H, K))),
                                          f32(np.broadcast_to(beta[..., None], (B, T, H, K))),
                                          f32(np.broadcast_to(beta[..., None], (B, T, H, V))), chunk_size=16)[0], np.float64)

    def rel(x, axis=None):
        return np.sqrt(((x - ref) ** 2).mean(axis=axis) / ((ref ** 2).mean(axis=axis) + 1e-30))
    per_head = rel(out, axis=(0, 1, 3))
    worst = np.argsort(per_head)[::-1][:3]
    print(f"{name}: max decay/chunk {decay_h.max():6.1f}  heads >87: {(decay_h > 87).sum():2d}/{H} | "
          f"kernel c32 err {rel(out):.1e}  c16 err {rel(out16):.1e}  torch fp32 err {rel(ref32):.1e} | "
          f"worst heads " + ", ".join(f"h{h} {per_head[h]:.1e} (decay {decay_h[h]:.0f})" for h in worst), flush=True)
print("EXACT_CHECK_DONE", flush=True)
