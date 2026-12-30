"""is Dory forgetting? Loss on held-out text from several domains, original model
(/workspace/merged) vs current training weights (/workspace/out/trainer_state.pt).

Runs on the VM CPU only (no TPU libraries are loaded), at low priority, while training runs:
  TPU_VISIBLE_DEVICES= JAX_PLATFORMS=cpu nice -n 19 python forget_check.py [blocks_per_domain]
Each block is 1024 tokens of documents joined with EOS, evaluated at loops=2, the same way
train_torchtpu.evaluate() does. None of the held-out sources are read by training as-is.
Writes /tmp/dory/forget_check_base.json.
"""
import json
import os
import sys
import time

os.environ.setdefault("JAX_PLATFORMS", "cpu")
sys.modules["tokamax.experimental.torch_tpu.ops.gdn2"] = None  # keep TPU kernels out: CPU delta rule
import torch
os.makedirs("/tmp/dory", exist_ok=True)
import torch.nn.functional as F

torch.set_num_threads(int(os.environ.get("FC_THREADS", "32")))
sys.path.insert(0, "/workspace/code")
import dory2_torchtpu as dory2  # noqa: E402
from datasets import load_dataset  # noqa: E402
from transformers import PreTrainedTokenizerFast  # noqa: E402

assert not dory2.USE_GDN2
NB = int(sys.argv[1]) if len(sys.argv) > 1 else 4
SEQ = 1024
MODEL = os.environ.get("FC_BASE", "/workspace/merged")
STATE = "/workspace/out/trainer_state.pt"

settings = json.load(open(f"{MODEL}/tokenizer_config.json", encoding="utf-8"))
tok = PreTrainedTokenizerFast(tokenizer_file=f"{MODEL}/tokenizer.json", eos_token=settings["eos_token"])
EOS = tok.eos_token_id


def chat(row):
    msgs = row.get("messages") or []
    return "\n\n".join(f"{m.get('role', '')}: {m.get('content', '')}" for m in msgs if m.get("content"))


def gutenberg(row):
    t = row.get("text", "")
    return t[len(t) // 3: len(t) // 3 + 20000]  # skip licence boilerplate, take a middle stretch


WIKI_LAST = "hf://datasets/wikimedia/wikipedia/20231101.en/train-00040-of-00041.parquet"
DOMAINS = [  # (name, loader, row -> text)
    ("web (fineweb, not -edu)", lambda: load_dataset("HuggingFaceFW/fineweb", name="sample-10BT", split="train", streaming=True), lambda r: r["text"]),
    ("wikipedia en (last shard)", lambda: load_dataset("parquet", data_files=WIKI_LAST, split="train", streaming=True), lambda r: f"{r['title']}\n\n{r['text']}"),
    ("chat (ultrachat test)", lambda: load_dataset("HuggingFaceH4/ultrachat_200k", split="test_sft", streaming=True), chat),
    ("code (codeparrot valid)", lambda: load_dataset("codeparrot/codeparrot-clean-valid", split="train", streaming=True), lambda r: r.get("content", "")),
    ("math (gsm8k test)", lambda: load_dataset("openai/gsm8k", "main", split="test", streaming=True), lambda r: f"Question: {r['question']}\nAnswer: {r['answer']}"),
    ("fiction (gutenberg en)", lambda: load_dataset("manu/project_gutenberg", split="en", streaming=True), gutenberg),
    ("chinese wikipedia", lambda: load_dataset("wikimedia/wikipedia", "20231101.zh", split="train", streaming=True), lambda r: f"{r['title']}\n\n{r['text']}"),
    ("chinese web (fineweb-2)", lambda: load_dataset("HuggingFaceFW/fineweb-2", name="cmn_Hani", split="train", streaming=True), lambda r: r["text"]),
]


def blocks_for(loader, to_text):
    buf, out = [], []
    for row in loader():
        text = to_text(row)
        if not text or len(text) < 200:
            continue
        buf += tok(text)["input_ids"] + [EOS]
        while len(buf) >= SEQ and len(out) < NB:
            out.append(buf[:SEQ]); buf = buf[SEQ:]
        if len(out) >= NB:
            return out
    return out


data = {}
for name, loader, fn in DOMAINS:
    t0 = time.time()
    try:
        data[name] = blocks_for(loader, fn)
        print(f"data {name}: {len(data[name])} blocks ({time.time() - t0:.0f}s)", flush=True)
    except Exception as e:  # noqa: BLE001
        print(f"data {name}: FAIL {type(e).__name__}: {str(e)[:150]}", flush=True)


@torch.no_grad()
def evaluate(model, tag):
    res = {}
    for name, blocks in data.items():
        t0, tot, n = time.time(), 0.0, 0
        for b in blocks:
            ids = torch.tensor([b])
            hidden = model(ids, loops=2)
            logits = model.logits(hidden[:, :-1]).float()
            tot += F.cross_entropy(logits[0], ids[0, 1:], reduction="sum").item(); n += ids.shape[1] - 1
        res[name] = tot / n
        print(f"  {tag:8s} {name:28s} loss {res[name]:.4f}  ({time.time() - t0:.0f}s)", flush=True)
    return res


t0 = time.time()
model = dory2.load_dory2(MODEL, device="cpu", dtype=torch.float32)
model.eval()
print(f"model loaded ({time.time() - t0:.0f}s)", flush=True)
base = evaluate(model, "original")
state = torch.load(STATE, map_location="cpu", weights_only=True)
for n, p in model.model.layers.named_parameters():
    p.data.copy_(state["weights"][f"model.layers.{n}"])
step, tokens = state["step"], state["tokens"]
del state
print(f"loaded training weights: step {step}, {tokens / 1e6:.1f}M tokens", flush=True)
now = evaluate(model, "current")
print(f"\n{'domain':30s} {'original':>9s} {'current':>9s} {'change':>8s}")
for name in base:
    print(f"{name:30s} {base[name]:9.4f} {now[name]:9.4f} {now[name] - base[name]:+8.4f}")
json.dump({"step": step, "tokens": tokens, "blocks_per_domain": NB, "original": base, "current": now},
          open("/tmp/dory/forget_check_base.json", "w"), indent=1)
print("FORGET_CHECK_DONE", flush=True)
