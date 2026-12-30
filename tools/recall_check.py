"""Long-context recall check (pass-key retrieval), released model vs saves or blends.

A 5-digit pass key is hidden at a set depth inside filler text of a set length, in a chat
prompt ending with "What is the pass key?". The reply "The pass key is NNNNN." is scored
teacher-forced in one forward pass, so no generation code is needed:
  key_acc   share of samples where every key token is the model's top prediction
  key_logp  mean log-probability of the key tokens (higher is better)
Dory 2.0 was trained to 256K; this measures whether training at 1K wore that down.

  TPU_VISIBLE_DEVICES= JAX_PLATFORMS=cpu taskset -c 120-149 nice -n 19 \
    ~/venv312/bin/python tools/recall_check.py base /workspace/out/last_good_state.pt \
      /workspace/blend/blend_attn+gates_a0.70.pt --lengths 4096,16384,32768

MODELS: "base" = the released model, or any trainer_state-format file (saves, blends).
CPU only, at low priority, so training keeps running. Rough cost on 30 cores, loops=2:
~0.5 min per sample at 4K, ~2 min at 16K, ~5 min at 32K (estimates, not measured).
Writes /tmp/dory/recall_check.json (or $RECALL_OUT) after every model, so partial results survive.
"""
import argparse
import json
import os
import random
import sys
import time

os.environ.setdefault("JAX_PLATFORMS", "cpu")
os.environ["TORCH_DEVICE_BACKEND_AUTOLOAD"] = "0"
sys.modules["tokamax.experimental.torch_tpu.ops.gdn2"] = None  # CPU delta rule, no TPU kernels
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

torch.set_num_threads(int(os.environ.get("RECALL_THREADS", "30")))
sys.path.insert(0, "/workspace/code")
import dory2_torchtpu as dory2  # noqa: E402
from transformers import PreTrainedTokenizerFast  # noqa: E402

FILLER = ("The grass is green. The sky is blue. The sun is yellow. Here we go. "
          "There and back again. ")
INTRO = ("There is an important piece of information hidden inside a lot of irrelevant text. "
         "Find it and memorize it. I will quiz you about it.\n\n")
QUESTION = "\n\nWhat is the pass key?"


def load_tokenizer(base):
    cfg = json.load(open(f"{base}/tokenizer_config.json", encoding="utf-8"))
    tok = PreTrainedTokenizerFast(tokenizer_file=f"{base}/tokenizer.json", eos_token=cfg["eos_token"])
    if cfg.get("chat_template"):
        tok.chat_template = cfg["chat_template"]
    elif os.path.exists(f"{base}/chat_template.jinja"):
        tok.chat_template = open(f"{base}/chat_template.jinja", encoding="utf-8").read()
    return tok


def sample(tok, length, depth, rng):
    """(ids, key_positions): a prompt of about `length` tokens plus the scored reply."""
    key = str(rng.randint(10000, 99999))
    needle = f"The pass key is {key}. Remember it. {key} is the pass key. "
    per = len(tok(FILLER, add_special_tokens=False)["input_ids"])
    overhead = len(tok(INTRO + needle + QUESTION, add_special_tokens=False)["input_ids"]) + 40
    reps = max(1, (length - overhead) // per)
    at = int(reps * depth)
    text = INTRO + FILLER * at + needle + FILLER * (reps - at) + QUESTION
    prompt = tok.apply_chat_template([{"role": "user", "content": text}], tokenize=False,
                                     add_generation_prompt=True, enable_thinking=False)
    p_ids = tok(prompt, add_special_tokens=False)["input_ids"]
    reply = f"The pass key is {key}."
    enc = tok(reply, add_special_tokens=False, return_offsets_mapping=True)
    k0 = reply.index(key)
    k1 = k0 + len(key)
    span = [i for i, (a, b) in enumerate(enc["offset_mapping"]) if a < k1 and b > k0]
    return p_ids + enc["input_ids"], [len(p_ids) + i for i in span]


def load_model(base, which):
    model = dory2.load_dory2(base, device="cpu", dtype=torch.float32)
    model.eval()
    if which == "base":
        return model, "released model"
    st = torch.load(which, map_location="cpu", weights_only=True, mmap=True)
    for n, p in model.model.layers.named_parameters():
        p.data.copy_(st["weights"][f"model.layers.{n}"])
    info = f"{os.path.basename(which)}: step {st.get('step')}, {st.get('tokens', 0) / 1e6:.1f}M tokens"
    if "blend" in st:
        info += f", blend {st['blend']['set']} alpha {st['blend']['alpha']}"
    return model, info


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("models", nargs="+", help='"base" or trainer_state-format files')
    ap.add_argument("--base", default="/workspace/base")
    ap.add_argument("--lengths", default="4096,16384,32768")
    ap.add_argument("--depths", default="0.25,0.5,0.75")
    ap.add_argument("--per-depth", type=int, default=2, help="samples per (length, depth)")
    ap.add_argument("--loops", type=int, default=2)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    os.makedirs("/tmp/dory", exist_ok=True)
    out_path = os.environ.get("RECALL_OUT", "/tmp/dory/recall_check.json")

    tok = load_tokenizer(a.base)
    lengths = [int(x) for x in a.lengths.split(",")]
    depths = [float(x) for x in a.depths.split(",")]
    rng = random.Random(a.seed)  # same samples for every model
    samples = {L: [sample(tok, L, d, rng) for d in depths for _ in range(a.per_depth)] for L in lengths}
    results = {"lengths": lengths, "depths": depths, "per_depth": a.per_depth, "loops": a.loops, "models": []}
    for which in a.models:
        model, info = load_model(a.base, which)
        print(info, flush=True)
        row = {"model": which, "info": info, "by_length": {}}
        with torch.no_grad():
            for L in lengths:
                ok, logps, t0 = 0, [], time.time()
                for ids, pos in samples[L]:
                    hidden = model(torch.tensor([ids]), loops=a.loops)
                    logits = model.logits(hidden[0, [p - 1 for p in pos]]).float()  # only the key positions
                    tgt = torch.tensor([ids[p] for p in pos])
                    ok += int(bool((logits.argmax(-1) == tgt).all()))
                    logps.append(float(F.log_softmax(logits, -1).gather(1, tgt[:, None]).mean()))
                n = len(samples[L])
                row["by_length"][str(L)] = {"n": n, "key_acc": ok / n, "key_logp": sum(logps) / n,
                                            "tokens": len(samples[L][0][0]), "seconds": round(time.time() - t0)}
                print(f"  {L:>6} tokens: key_acc {ok}/{n}  key_logp {sum(logps) / n:7.3f}  "
                      f"({time.time() - t0:.0f}s)", flush=True)
        results["models"].append(row)
        json.dump(results, open(out_path, "w"), indent=1)
        del model
    print("RECALL_DONE", flush=True)


if __name__ == "__main__":
    main()
