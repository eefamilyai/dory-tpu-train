"""Claude: why did DORY_GDN_PREC=x3 give a NaN loss in training (step 57655) when the layer-25
benchmark was finite with 2e-4 error? Scan every GDP layer on real text.

Phase 1 (torch, CPU): run the current weights (trainer_state.pt) at loops=1 over 1024-token blocks
from two domains and save each GDP layer's delta-rule inputs (q, k, v, g, beta).
Phase 2 (JAX interpret mode, CPU, process pool): for each (layer, block) run the GDN-2 kernel
fwd+bwd under highest / x3 / inv_x3; report finiteness, error vs highest, the largest entry of the
WY inverse (a_mat) and the worst within-chunk decay.

  TPU_VISIBLE_DEVICES= nice -n 19 python layer_scan.py [phase1|phase2|both]
"""
import os
import sys
import time

os.environ["TORCH_DEVICE_BACKEND_AUTOLOAD"] = "0"
os.environ["JAX_PLATFORMS"] = "cpu"
OUT = "/tmp/dory/layer_act"
PHASE = sys.argv[1] if len(sys.argv) > 1 else "both"


def phase1():
    import json
    sys.path.insert(0, "/workspace/code")
    sys.modules["tokamax.experimental.torch_tpu.ops.gdn2"] = None  # CPU torch delta rule
    import numpy as np
    import torch
    torch.set_num_threads(32)
    import dory2_torchtpu as dory2
    from datasets import load_dataset
    from transformers import PreTrainedTokenizerFast
    MODEL = "/workspace/merged"
    tok = PreTrainedTokenizerFast(tokenizer_file=f"{MODEL}/tokenizer.json")
    texts = {
        "zh": next(r["text"] for r in load_dataset("HuggingFaceFW/fineweb-2", name="cmn_Hani", split="train",
                                                    streaming=True) if len(r["text"]) > 3000),
        "math": next(r["generated_solution"] for r in load_dataset("nvidia/OpenMathReasoning", split="cot",
                                                                 streaming=True) if len(r["generated_solution"]) > 5000),
    }
    model = dory2.load_dory2(MODEL, device="cpu", dtype=torch.float32)
    model.eval()
    state = torch.load("/workspace/out/trainer_state.pt", map_location="cpu", weights_only=True)
    for n, p in model.model.layers.named_parameters():
        p.data.copy_(state["weights"][f"model.layers.{n}"])
    print(f"weights from step {state['step']}", flush=True)
    del state
    calls = []
    real = dory2.delta_rule

    def capture(q, k, v, g, beta, *a, **kw):
        calls.append([t.detach().float().numpy().copy() for t in (q, k, v, g, beta)])
        return real(q, k, v, g, beta, *a, **kw)
    dory2.delta_rule = capture
    os.makedirs(OUT, exist_ok=True)
    for name, text in texts.items():
        ids = tok(text)["input_ids"][:1024]
        ids = ids + [ids[-1]] * (1024 - len(ids))
        calls.clear()
        t0 = time.time()
        with torch.no_grad():
            model(torch.tensor([ids]), loops=1)
        for i, (q, k, v, g, beta) in enumerate(calls):
            np.savez(f"{OUT}/{name}_{i:02d}.npz", q=q, k=k, v=v, g=g, beta=beta)
        print(f"{name}: {len(calls)} GDP calls captured ({time.time() - t0:.0f}s)", flush=True)
    json.dump({"done": True}, open(f"{OUT}/phase1.json", "w"))


def scan_one(path):
    import numpy as np
    import jax
    import jax.numpy as jnp
    sys.path.insert(0, "/workspace/code")
    import gdn_prec
    from tokamax._src.ops.experimental.gdn2 import pallas_mosaic_tpu_bwd_kernel as bk
    from tokamax._src.ops.experimental.gdn2 import pallas_mosaic_tpu_kernel as fk
    d = np.load(path)
    q, k, v, g, beta = (d[n] for n in ("q", "k", "v", "g", "beta"))
    B, T, H, K = q.shape
    V = v.shape[-1]
    decay = float((-np.cumsum(g.reshape(B, T // 32, 32, H), 2)).max())
    f32 = lambda x: jnp.asarray(x, jnp.float32)  # noqa: E731
    args = [f32(q), f32(k), f32(v), f32(np.broadcast_to(g[..., None], (B, T, H, K))),
            f32(np.broadcast_to(beta[..., None], (B, T, H, K))), f32(np.broadcast_to(beta[..., None], (B, T, H, V)))]
    dout = f32(np.random.default_rng(0).standard_normal((B, T, H, V)))
    res = {}
    for pol in ("highest", "x3", "inv_x3"):
        gdn_prec.apply(pol)
        (out, _), (a_mat, merged, s_in) = fk.gdn2_pallas_fwd(*args, chunk_size=32, return_residuals=True)
        grads = bk.gdn2_pallas_bwd(*args, dout, chunk_size=32, a_mat_c=a_mat, merged_out_c=merged, s_in_c=s_in)
        res[pol] = ([np.asarray(out)] + [np.asarray(x) for x in grads[:6]], float(jnp.abs(a_mat).max()))
    rel = lambda x, y: float(np.sqrt(((x - y) ** 2).mean() / ((y ** 2).mean() + 1e-30)))  # noqa: E731
    base = res["highest"][0]
    line = f"{os.path.basename(path)[:-4]:8s} decay {decay:6.1f} |a_mat| {res['highest'][1]:9.2e}"
    for pol in ("x3", "inv_x3"):
        xs = res[pol][0]
        fin = all(np.isfinite(x).all() for x in xs)
        err = max(rel(x, y) for x, y in zip(xs, base)) if fin else float("nan")
        line += f" | {pol} finite {fin!s:5s} err {err:8.1e}"
    line += f" | highest finite {all(np.isfinite(x).all() for x in base)}"
    return line


def phase2():
    import glob
    from multiprocessing import get_context
    paths = sorted(glob.glob(f"{OUT}/*.npz"))
    print(f"phase 2: {len(paths)} layer inputs", flush=True)
    with get_context("spawn").Pool(int(os.environ.get("SCAN_PROCS", "12"))) as pool:
        for line in pool.imap(scan_one, paths):
            print(line, flush=True)
    print("LAYER_SCAN_DONE", flush=True)


if __name__ == "__main__":
    if PHASE in ("phase1", "both"):
        phase1()
    if PHASE in ("phase2", "both"):
        phase2()
