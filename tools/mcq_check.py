"""task benchmark, released Dory 2.0 4B vs trained weights. Multiple choice, scored like
train_torchtpu.evaluate(): chat prompt, "Answer with only the letter.", argmax over the letter tokens,
loops=2 (or $MCQ_LOOPS, 1-4: compare loop counts), exact torch delta rule on CPU. ARC-Challenge test + MMLU test (seed-0 shuffles).
  TPU_VISIBLE_DEVICES= JAX_PLATFORMS=cpu python mcq_check.py WHICH N [trainer_state.pt]     WHICH = base | trained
Writes /tmp/dory/mcq_<WHICH>.json, or $MCQ_OUT."""
import json
import os
import sys
import time
os.environ.setdefault("JAX_PLATFORMS", "cpu")
os.environ["TORCH_DEVICE_BACKEND_AUTOLOAD"] = "0"
sys.modules["tokamax.experimental.torch_tpu.ops.gdn2"] = None
import torch
os.makedirs("/tmp/dory", exist_ok=True)
torch.set_num_threads(int(os.environ.get("MCQ_THREADS", "24")))
sys.path.insert(0, "/workspace/code")
import dory2_torchtpu as dory2  # noqa: E402
from datasets import load_dataset  # noqa: E402
from transformers import PreTrainedTokenizerFast  # noqa: E402

WHICH, N = sys.argv[1], int(sys.argv[2])
LOOPS = int(os.environ.get("MCQ_LOOPS", "2"))
BASE = "/workspace/base"
STATE = sys.argv[3] if len(sys.argv) > 3 else "/workspace/out/trainer_state.pt"
cfg = json.load(open(f"{BASE}/tokenizer_config.json", encoding="utf-8"))
tok = PreTrainedTokenizerFast(tokenizer_file=f"{BASE}/tokenizer.json", eos_token=cfg["eos_token"])
if cfg.get("chat_template"):
    tok.chat_template = cfg["chat_template"]
elif os.path.exists(f"{BASE}/chat_template.jinja"):
    tok.chat_template = open(f"{BASE}/chat_template.jinja", encoding="utf-8").read()
letters = "ABCDE"


def item(question, options, answer):
    text = question + "\n" + "\n".join(f"{l}. {o}" for l, o in zip(letters, options))
    prompt = tok.apply_chat_template([{"role": "user", "content": text + "\nAnswer with only the letter."}],
                                     tokenize=False, add_generation_prompt=True, enable_thinking=False)
    return tok(prompt, add_special_tokens=False)["input_ids"], [tok(l, add_special_tokens=False)["input_ids"][0] for l in letters[:len(options)]], answer


arc = load_dataset("allenai/ai2_arc", "ARC-Challenge", split="test").shuffle(seed=0)
mmlu = load_dataset("cais/mmlu", "all", split="test").shuffle(seed=0)
sets = {"arc_challenge": [item(r["question"], r["choices"]["text"], r["choices"]["label"].index(r["answerKey"]))
                          for r in arc.select(range(N))],
        "mmlu": [item(r["question"], r["choices"], int(r["answer"])) for r in mmlu.select(range(N))]}
model = dory2.load_dory2(BASE, device="cpu", dtype=torch.float32)
model.eval()
info = "released model"
if WHICH == "trained":
    st = torch.load(STATE, map_location="cpu", weights_only=True)
    for n, p in model.model.layers.named_parameters():
        p.data.copy_(st["weights"][f"model.layers.{n}"])
    info = f"trained step {st['step']}, {st['tokens'] / 1e6:.1f}M tokens"
    step_tokens = {"step": int(st["step"]), "tokens": int(st["tokens"])}
    del st
print(info, flush=True)
res = {"which": WHICH, "info": info, "n": N, "loops": LOOPS, **(step_tokens if WHICH == "trained" else {})}
with torch.no_grad():
    for name, items in sets.items():
        right, t0 = 0, time.time()
        for i, (ids, choices, answer) in enumerate(items):
            hidden = model(torch.tensor([ids]), loops=LOOPS)
            logits = model.logits(hidden[:, len(ids) - 1])[0]
            right += int(int(logits[choices].argmax()) == answer)
            if (i + 1) % 25 == 0:
                print(f"  {name} {i + 1}/{len(items)} acc {right / (i + 1):.3f} ({time.time() - t0:.0f}s)", flush=True)
        res[name] = right / len(items)
        print(f"{WHICH} {name}: {right}/{len(items)} = {right / len(items):.3f}", flush=True)
json.dump(res, open(os.environ.get("MCQ_OUT", f"/tmp/dory/mcq_{WHICH}.json"), "w"), indent=1)
print("MCQ_DONE", flush=True)
