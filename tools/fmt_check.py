"""is the MCQ collapse lost knowledge or lost answer format?  For one model:
 (a) greedy 12-token replies to 3 MMLU chat prompts, (b) letter accuracy on 60 ARC (chat prompt),
 (c) cloze accuracy on the same 60 ARC (plain "Question: ...\\nAnswer:" + each option text, sum and
     per-byte log-likelihood like lm-eval acc / acc_norm).   python fmt_check.py base|start50|trained   (start50 = /workspace/merged; STATE= trained weights)"""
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
torch.set_num_threads(int(os.environ.get("MCQ_THREADS", "20")))
sys.path.insert(0, "/workspace/code")
import dory2_torchtpu as dory2  # noqa: E402
from datasets import load_dataset  # noqa: E402
from transformers import PreTrainedTokenizerFast  # noqa: E402

WHICH = sys.argv[1]
BASE = "/workspace/base"
cfg = json.load(open(f"{BASE}/tokenizer_config.json", encoding="utf-8"))
tok = PreTrainedTokenizerFast(tokenizer_file=f"{BASE}/tokenizer.json", eos_token=cfg["eos_token"])
tok.chat_template = cfg.get("chat_template") or open(f"{BASE}/chat_template.jinja", encoding="utf-8").read()
model = dory2.load_dory2("/workspace/merged" if WHICH == "start50" else BASE, device="cpu", dtype=torch.float32)
model.eval()
if WHICH == "trained":
    st = torch.load(os.environ.get("STATE", "/workspace/out/trainer_state.pt"), map_location="cpu", weights_only=True)
    for n, p in model.model.layers.named_parameters():
        p.data.copy_(st["weights"][f"model.layers.{n}"])
    del st
L = "ABCDE"


def chat(text):
    return tok(tok.apply_chat_template([{"role": "user", "content": text + "\nAnswer with only the letter."}],
               tokenize=False, add_generation_prompt=True, enable_thinking=False), add_special_tokens=False)["input_ids"]


def last_logits(ids):
    return model.logits(model(torch.tensor([ids]), loops=2)[:, -1])[0].float()


out = {"which": WHICH}
with torch.no_grad():
    mmlu = load_dataset("cais/mmlu", "all", split="test").shuffle(seed=0)
    for r in mmlu.select(range(3)):
        ids = chat(r["question"] + "\n" + "\n".join(f"{l}. {o}" for l, o in zip(L, r["choices"])))
        gen = []
        for _ in range(12):
            t = int(last_logits(ids + gen).argmax())
            gen.append(t)
            if t == tok.eos_token_id:
                break
        print(f"[{WHICH}] answer {L[int(r['answer'])]} | reply {tok.decode(gen)!r}", flush=True)
    arc = load_dataset("allenai/ai2_arc", "ARC-Challenge", split="test").shuffle(seed=0).select(range(60))
    letter = cs = cn = 0
    t0 = time.time()
    for r in arc:
        opts, ans = r["choices"]["text"], r["choices"]["label"].index(r["answerKey"])
        lg = last_logits(chat(r["question"] + "\n" + "\n".join(f"{l}. {o}" for l, o in zip(L, opts))))
        letter += int(int(lg[[tok(l, add_special_tokens=False)["input_ids"][0] for l in L[:len(opts)]]].argmax()) == ans)
        p = tok(f"Question: {r['question']}\nAnswer:", add_special_tokens=False)["input_ids"]
        s_sum, s_norm = [], []
        for o in opts:
            c = tok(" " + o, add_special_tokens=False)["input_ids"]
            ids = torch.tensor([p + c])
            lp = F.log_softmax(model.logits(model(ids, loops=2)[:, len(p) - 1:-1])[0].float(), -1)
            tot = float(lp[torch.arange(len(c)), torch.tensor(c)].sum())
            s_sum.append(tot)
            s_norm.append(tot / len((" " + o).encode()))
        cs += int(max(range(len(opts)), key=lambda i: s_sum[i]) == ans)
        cn += int(max(range(len(opts)), key=lambda i: s_norm[i]) == ans)
    out.update(arc_letter=letter / 60, arc_cloze=cs / 60, arc_cloze_norm=cn / 60)
    print(f"[{WHICH}] ARC-Challenge 60: letter {letter / 60:.3f}  cloze {cs / 60:.3f}  cloze_norm {cn / 60:.3f}  ({time.time() - t0:.0f}s)", flush=True)
json.dump(out, open(f"/tmp/dory/fmt_{WHICH}.json", "w"), indent=1)
print("FMT_DONE", flush=True)
