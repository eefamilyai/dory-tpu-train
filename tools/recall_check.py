"""Long-context recall check, released model vs saves or blends.

Two tasks, both scored teacher-forced in one forward pass (no generation code needed):
  passkey   a 5-digit pass key hidden at a set depth in repeated filler text. Easy: the released
            model and a 158M-token save both scored 6/6 at 4K, 16K and 32K with key_logp about
            -1e-6, so it can't show damage at these lengths (2026-12-31).
  multikey  the whole context is lines like "One of the special magic numbers for quiet-river is:
            4829173." with a different key on every line; the question asks for one key's number,
            whose line sits at the set depth (the many-key needle test from RULER). Every line is a
            look-alike distractor, so it is hard well below 256K and leaves headroom at 4K-16K.
Scores per length:
  key_acc   share of samples where every answer token is the model's top prediction
  key_logp  mean log-probability of the answer tokens (higher is better; use it to rank blends)
Dory 2.0 was trained to 256K; this measures whether training at 1K wore that down.

  TPU_VISIBLE_DEVICES= JAX_PLATFORMS=cpu taskset -c 120-149 nice -n 19 \
    ~/venv312/bin/python tools/recall_check.py base /workspace/out/last_good_state.pt \
      /workspace/blend/blend_attn+gates_a0.70.pt --task multikey --lengths 4096,16384 \
      --depths 0.1,0.3,0.5,0.7,0.9 --per-depth 2

MODELS: "base" = the released model, or any trainer_state-format file (saves, blends).
CPU only, at low priority, so training keeps running. Measured on 30 cores, loops=2 (passkey,
6 samples per length): 4K ~40 s per sample, 16K ~160-300 s, 32K ~330 s.
Writes /tmp/dory/recall_check.json (or $RECALL_OUT) after every model, so partial results survive.
Use a different $RECALL_OUT per run: two runs writing one file overwrite each other.
Samples depend only on seed, task, length, depths and per-depth, so runs with different --lengths
lists score the same items at a length they share. (Up to commit d3ba668 one generator ran across
all lengths, so those runs' items at a length depended on the lengths before it.)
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


def encode(tok, text, reply, answer):
    """(ids, answer_positions) for a user turn `text` and assistant `reply` containing `answer`."""
    prompt = tok.apply_chat_template([{"role": "user", "content": text}], tokenize=False,
                                     add_generation_prompt=True, enable_thinking=False)
    p_ids = tok(prompt, add_special_tokens=False)["input_ids"]
    enc = tok(reply, add_special_tokens=False, return_offsets_mapping=True)
    k0 = reply.rindex(answer)
    k1 = k0 + len(answer)
    span = [i for i, (a, b) in enumerate(enc["offset_mapping"]) if a < k1 and b > k0]
    return p_ids + enc["input_ids"], [len(p_ids) + i for i in span]


def sample_passkey(tok, length, depth, rng):
    """A prompt of about `length` tokens with one pass key in filler text."""
    key = str(rng.randint(10000, 99999))
    needle = f"The pass key is {key}. Remember it. {key} is the pass key. "
    per = len(tok(FILLER, add_special_tokens=False)["input_ids"])
    overhead = len(tok(INTRO + needle + QUESTION, add_special_tokens=False)["input_ids"]) + 40
    reps = max(1, (length - overhead) // per)
    at = int(reps * depth)
    text = INTRO + FILLER * at + needle + FILLER * (reps - at) + QUESTION
    return encode(tok, text, f"The pass key is {key}.", key)


ADJ = ("quiet brave calm eager gentle happy jolly kind lively proud silly witty bold bright clever "
       "cool crisp dark deep dry fair fancy fast fresh glad golden grand green heavy hollow humble "
       "icy keen large light little loud lucky mellow mighty misty neat noble odd pale plain polite "
       "quick rapid rare rich rough royal rusty shiny short silent simple sleepy smooth soft solid "
       "sour steep").split()
NOUN = ("river mountain forest garden window lantern harbor meadow castle bridge valley island desert "
        "canyon village market temple tower ocean planet comet falcon tiger rabbit otter badger "
        "sparrow dolphin cactus maple willow pepper ginger walnut cherry lemon pebble crystal anchor "
        "compass rocket violin trumpet piano candle mirror ladder basket blanket button carpet kettle "
        "marble needle pillow saddle ticket tunnel wagon whistle engine helmet jacket pocket").split()
MK_INTRO = ("Some special magic numbers are hidden in the text below. Memorize them; I will ask you "
            "about one of them afterwards.\n\n")
MK_LINE = "One of the special magic numbers for {} is: {}.\n"


def sample_multikey(tok, length, depth, rng):
    """A prompt of about `length` tokens made only of key -> number lines; ask for one key."""
    per = len(tok(MK_LINE.format("quiet-river", 4829173), add_special_tokens=False)["input_ids"])
    n = max(2, (length - 120) // per)
    pairs = [f"{a}-{b}" for a in ADJ for b in NOUN]
    if n > len(pairs):
        raise SystemExit(f"multikey: {n} lines needed at {length} tokens, only {len(pairs)} keys")
    keys = rng.sample(pairs, n)
    vals = rng.sample(range(1_000_000, 10_000_000), n)
    t = min(n - 1, int(n * depth))
    body = "".join(MK_LINE.format(k, v) for k, v in zip(keys, vals))
    text = (MK_INTRO + body
            + f"\nWhat is the special magic number for {keys[t]} mentioned in the text above?")
    reply = f"The special magic number for {keys[t]} mentioned in the text above is {vals[t]}."
    return encode(tok, text, reply, str(vals[t]))


TASKS = {"passkey": sample_passkey, "multikey": sample_multikey}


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
    ap.add_argument("--task", choices=sorted(TASKS), default="passkey")
    a = ap.parse_args()
    os.makedirs("/tmp/dory", exist_ok=True)
    out_path = os.environ.get("RECALL_OUT", "/tmp/dory/recall_check.json")

    tok = load_tokenizer(a.base)
    lengths = [int(x) for x in a.lengths.split(",")]
    depths = [float(x) for x in a.depths.split(",")]
    make = TASKS[a.task]
    samples = {}
    for L in lengths:  # one generator per length: the same samples for every model, and for a
        rng = random.Random(f"{a.seed}:{a.task}:{L}")  # length whatever other lengths are run with it
        samples[L] = [make(tok, L, d, rng) for d in depths for _ in range(a.per_depth)]
    results = {"task": a.task, "lengths": lengths, "depths": depths, "per_depth": a.per_depth, "loops": a.loops, "models": []}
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
