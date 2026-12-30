"""knowledge benchmark without the chat format. Plain prompt "Question: ...\\nAnswer:" + each option,
score = summed log-likelihood (acc) and per-byte (acc_norm), as lm-eval-harness does for ARC.
  STATE=<trainer_state.pt> python cloze_check.py base|trained arc|mmlu N      -> /tmp/dory/cloze_<which>_<set>.json"""
import json
import os
import sys
import time
os.environ.setdefault("JAX_PLATFORMS", "cpu")
os.environ["TORCH_DEVICE_BACKEND_AUTOLOAD"] = "0"
sys.modules["tokamax.experimental.torch_tpu.ops.gdn2"] = None
import torch
os.makedirs("/tmp/dory", exist_ok=True)
import torch.nn.functional as F
torch.set_num_threads(int(os.environ.get("MCQ_THREADS", "15")))
sys.path.insert(0, "/workspace/code")
import dory2_torchtpu as dory2  # noqa: E402
from datasets import load_dataset  # noqa: E402
from transformers import PreTrainedTokenizerFast  # noqa: E402

WHICH, SET, N = sys.argv[1], sys.argv[2], int(sys.argv[3])
BASE = "/workspace/base"
cfg = json.load(open(f"{BASE}/tokenizer_config.json", encoding="utf-8"))
tok = PreTrainedTokenizerFast(tokenizer_file=f"{BASE}/tokenizer.json", eos_token=cfg["eos_token"])
model = dory2.load_dory2(BASE, device="cpu", dtype=torch.float32)
model.eval()
if WHICH == "trained":
    st = torch.load(os.environ.get("STATE", "/workspace/out/trainer_state.pt"), map_location="cpu", weights_only=True)
    for n, p in model.model.layers.named_parameters():
        p.data.copy_(st["weights"][f"model.layers.{n}"])
    del st
if SET == "arc":
    rows = load_dataset("allenai/ai2_arc", "ARC-Challenge", split="test").shuffle(seed=1).select(range(N))
    items = [(r["question"], r["choices"]["text"], r["choices"]["label"].index(r["answerKey"])) for r in rows]
else:
    rows = load_dataset("cais/mmlu", "all", split="test").shuffle(seed=1).select(range(N))
    items = [(r["question"], r["choices"], int(r["answer"])) for r in rows]
acc = norm = 0
t0 = time.time()
with torch.no_grad():
    for k, (q, opts, ans) in enumerate(items):
        p = tok(f"Question: {q}\nAnswer:", add_special_tokens=False)["input_ids"]
        s_sum, s_norm = [], []
        for o in opts:
            c = tok(" " + str(o), add_special_tokens=False)["input_ids"]
            lp = F.log_softmax(model.logits(model(torch.tensor([p + c]), loops=2)[:, len(p) - 1:-1])[0].float(), -1)
            tot = float(lp[torch.arange(len(c)), torch.tensor(c)].sum())
            s_sum.append(tot)
            s_norm.append(tot / max(1, len((" " + str(o)).encode())))
        acc += int(max(range(len(opts)), key=lambda i: s_sum[i]) == ans)
        norm += int(max(range(len(opts)), key=lambda i: s_norm[i]) == ans)
        if (k + 1) % 25 == 0:
            print(f"  {k + 1}/{N} acc {acc / (k + 1):.3f} norm {norm / (k + 1):.3f} ({time.time() - t0:.0f}s)", flush=True)
res = {"which": WHICH, "set": SET, "n": N, "acc": acc / N, "acc_norm": norm / N}
print(f"[{WHICH} {SET}] n={N} acc {acc / N:.3f} acc_norm {norm / N:.3f}", flush=True)
json.dump(res, open(f"/tmp/dory/cloze_{WHICH}_{SET}.json", "w"))
print("CLOZE_DONE", flush=True)
