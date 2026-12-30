"""Claude: is tokamax.ops.gated_delta_net (the grouped kernel, DORY_GDN_GROUPED=1) exact on the
layers where the stock GDN-2 kernel is wrong (decay per chunk far past 87)?

cpu: float64 reference with the model's own torch delta_rule (saved as <name>_ref.npy), then
     tokamax's XLA implementation (same algorithm family, runs on CPU).
tpu: the Mosaic kernel on chip 0 (implementation="mosaic"), plus stock GDN-2 for comparison,
     both against the saved float64 reference.

  cpu: TPU_VISIBLE_DEVICES= nice -n 19 taskset -c 150-179 python grouped_check.py cpu math_05 ...
  tpu: TPU_VISIBLE_DEVICES=0 python grouped_check.py tpu math_05 ...
"""
import os
import sys
MODE = sys.argv[1]
os.environ["TORCH_DEVICE_BACKEND_AUTOLOAD"] = "0"
if MODE == "cpu":
    os.environ["JAX_PLATFORMS"] = "cpu"
import numpy as np
import jax
import jax.numpy as jnp
import tokamax
from tokamax._src.ops.experimental.gdn2 import pallas_mosaic_tpu_kernel as fk

A = "/tmp/dory/layer_act"


def grouped(q8, k8, v, g, beta, chunk, impl):
    out, _ = tokamax.ops.gated_delta_net(query=q8, key=k8, value=v, gate=g, beta=beta, use_qk_l2norm=False,
                                         chunk_size=chunk, implementation=impl)
    return out


for name in sys.argv[2:]:
    d = np.load(f"{A}/{name}.npz")
    q, k, v, g, beta = (d[n] for n in ("q", "k", "v", "g", "beta"))
    B, T, H, K = q.shape
    V = v.shape[-1]
    if MODE == "cpu" and not os.path.exists(f"{A}/{name}_ref.npy"):
        sys.path.insert(0, "/workspace/code")
        sys.modules["tokamax.experimental.torch_tpu.ops.gdn2"] = None
        import torch
        torch.set_num_threads(16)
        import dory2_torchtpu as dory2
        with torch.no_grad():
            ref, _ = dory2.delta_rule(*(torch.from_numpy(x).double() for x in (q, k, v, g, beta)))
        np.save(f"{A}/{name}_ref.npy", ref.numpy())
    ref = np.load(f"{A}/{name}_ref.npy")
    rep = H // 8
    assert np.array_equal(q, np.repeat(q[:, :, ::rep], rep, 2)) and np.array_equal(k, np.repeat(k[:, :, ::rep], rep, 2))
    f32 = lambda x: jnp.asarray(x, jnp.float32)  # noqa: E731
    q8, k8 = f32(q[:, :, ::rep]), f32(k[:, :, ::rep])

    def rel(x):
        x = np.asarray(x, np.float64)
        per_head = np.sqrt(((x - ref) ** 2).mean(axis=(0, 1, 3)) / ((ref ** 2).mean(axis=(0, 1, 3)) + 1e-30))
        return float(np.sqrt(((x - ref) ** 2).mean() / (ref ** 2).mean())), float(per_head.max())
    line = f"{name}:"
    impls = ["xla"] if MODE == "cpu" else ["mosaic"]
    for impl in impls:
        for chunk in (64,):
            try:
                e = rel(grouped(q8, k8, f32(v), f32(g), f32(beta), chunk, impl))
                line += f"  grouped {impl} c{chunk} err {e[0]:.1e} (worst head {e[1]:.1e})"
            except Exception as ex:  # noqa: BLE001
                line += f"  grouped {impl} c{chunk} FAIL {type(ex).__name__}: {str(ex)[:120]}"
    if MODE == "tpu":
        out = fk.gdn2_pallas_fwd(f32(q), f32(k), f32(v), f32(np.broadcast_to(g[..., None], (B, T, H, K))),
                                 f32(np.broadcast_to(beta[..., None], (B, T, H, K))),
                                 f32(np.broadcast_to(beta[..., None], (B, T, H, V))), chunk_size=32)[0]
        e = rel(out)
        line += f"  | stock GDN-2 c32 err {e[0]:.1e} (worst head {e[1]:.1e})"
    print(line, flush=True)
print("GROUPED_CHECK_DONE", flush=True)
