"""Claude: how much does the GDN-2 kernel's strong-decay error change the model end to end?
Same current weights (trainer_state.pt), same 1024-token blocks, loops=1:
  exact  = the model's torch delta_rule (what llama.cpp / inference computes)
  kernel = tokamax GDN-2 kernel, HIGHEST, chunk 32 (what training has used since step 25275),
           run in Pallas interpret mode on CPU
Reports next-token loss for both and how far the final hidden states differ.

  TPU_VISIBLE_DEVICES= nice -n 19 taskset -c 150-179 python e2e_check.py
"""
import os
import sys
import time
os.environ["TORCH_DEVICE_BACKEND_AUTOLOAD"] = "0"
os.environ["JAX_PLATFORMS"] = "cpu"
sys.path.insert(0, "/workspace/code")
sys.modules["tokamax.experimental.torch_tpu.ops.gdn2"] = None
import numpy as np
import torch
import torch.nn.functional as F
torch.set_num_threads(16)
import dory2_torchtpu as dory2
import jax.numpy as jnp
from datasets import load_dataset
from tokamax._src.ops.experimental.gdn2 import pallas_mosaic_tpu_kernel as fk
from transformers import PreTrainedTokenizerFast

MODEL = "/workspace/merged"
tok = PreTrainedTokenizerFast(tokenizer_file=f"{MODEL}/tokenizer.json")


def first(ds, field, n):
    return next(r[field] for r in ds if len(r[field]) > n)


texts = {
    "zh web": first(load_dataset("HuggingFaceFW/fineweb-2", name="cmn_Hani", split="train", streaming=True), "text", 3000),
    "math reasoning": first(load_dataset("nvidia/OpenMathReasoning", split="cot", streaming=True), "generated_solution", 5000),
    "en web": first(load_dataset("HuggingFaceFW/fineweb", name="sample-10BT", split="train", streaming=True), "text", 6000),
}
model = dory2.load_dory2(MODEL, device="cpu", dtype=torch.float32)
model.eval()
state = torch.load("/workspace/out/trainer_state.pt", map_location="cpu", weights_only=True)
for n, p in model.model.layers.named_parameters():
    p.data.copy_(state["weights"][f"model.layers.{n}"])
print(f"weights from step {state['step']}", flush=True)
del state
exact_rule = dory2.delta_rule


def kernel_rule(q, k, v, g, beta, state=None):
    B, L, H, K = q.shape
    V = v.shape[-1]
    j = lambda t: jnp.asarray(t.detach().float().numpy())  # noqa: E731
    out = fk.gdn2_pallas_fwd(j(q), j(k), j(v), jnp.broadcast_to(j(g)[..., None], (B, L, H, K)),
                             jnp.broadcast_to(j(beta)[..., None], (B, L, H, K)),
                             jnp.broadcast_to(j(beta)[..., None], (B, L, H, V)), chunk_size=32)[0]
    return torch.from_numpy(np.asarray(out)).to(v.dtype), None


def run(ids, rule):
    dory2.delta_rule = rule
    with torch.no_grad():
        hidden = model(ids, loops=1)
        logits = model.logits(hidden[:, :-1]).float()
        loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), ids[:, 1:].reshape(-1)).item()
    return loss, hidden.float()


for name, text in texts.items():
    ids = torch.tensor([tok(text)["input_ids"][:1024]])
    t0 = time.time()
    le, he = run(ids, exact_rule)
    lk, hk = run(ids, kernel_rule)
    dh = float(((hk - he).norm() / he.norm()).item())
    print(f"{name:15s} tokens {ids.shape[1]}  loss exact {le:.4f}  kernel {lk:.4f}  diff {lk - le:+.4f}  "
          f"final hidden rel diff {dh:.1e}  ({time.time() - t0:.0f}s)", flush=True)
print("E2E_DONE", flush=True)
