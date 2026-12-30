"""Write base-model safetensors with the trained layers from trainer_state.pt replaced.
Without a trainer_state.pt the output is a copy of the base model (fresh start)."""
import argparse, glob, os, shutil
import torch
from safetensors.torch import safe_open, save_file

p = argparse.ArgumentParser()
p.add_argument("--base", required=True)
p.add_argument("--state", required=True)
p.add_argument("--out", required=True)
a = p.parse_args()
os.makedirs(a.out, exist_ok=True)
W = {}
if os.path.exists(a.state):
    ck = torch.load(a.state, map_location="cpu", weights_only=True)
    W = ck["weights"]
    print("trainer weights", len(W), "step", ck.get("step"), "tokens", ck.get("tokens"))
tensors = {}
for shard in sorted(glob.glob(os.path.join(a.base, "*.safetensors"))):
    with safe_open(shard, framework="pt") as f:
        for k in f.keys():
            t = f.get_tensor(k)
            tensors[k] = W[k].to(t.dtype) if k in W else t
print("tensors", len(tensors), "replaced", len([k for k in W if k in tensors]))
save_file({k: v.contiguous() for k, v in tensors.items()}, os.path.join(a.out, "model.safetensors"), metadata={"format": "pt"})
for fn in ("config.json", "tokenizer.json", "tokenizer_config.json", "chat_template.jinja",
           "special_tokens_map.json", "generation_config.json"):
    if os.path.exists(os.path.join(a.base, fn)):
        shutil.copy(os.path.join(a.base, fn), os.path.join(a.out, fn))
print("merged written to", a.out)
