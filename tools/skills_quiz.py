"""Skill quizzes (EQ, logic, math) on datasets training never reads, released model and saves, on CPU.

The sets come from train/honest_eval.py. Scored like the trainer's evaluate(): chat prompt, "Answer
with only the letter.", argmax over the letter tokens, exact torch delta rule, fp32.

  TPU_VISIBLE_DEVICES= JAX_PLATFORMS=cpu taskset -c 150-179 nice -n 19 \
    ~/venv312/bin/python tools/skills_quiz.py base /workspace/out/last_good_state.pt --loops 2

MODELS: "base" = the released model, or any trainer_state-format file (saves, blends).
--limit items per set (a fixed-seed sample, the same for every model), --sets to pick sets.
Writes --out (default /tmp/dory/skills_quiz.json) after every set, and prints a table: sets by
models, then the mean of each group. --dry only builds the sets and prints counts (no model).
"""
import argparse
import json
import os
import sys
import time

os.environ.setdefault("JAX_PLATFORMS", "cpu")
os.environ["TORCH_DEVICE_BACKEND_AUTOLOAD"] = "0"
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "train"))
import honest_eval as H  # noqa: E402


def load_tokenizer(model_dir):
    """As train_torchtpu.load_tokenizer (AutoTokenizer rejects the dory2 config)."""
    from transformers import PreTrainedTokenizerFast

    with open(f"{model_dir}/tokenizer_config.json", encoding="utf-8") as f:
        settings = json.load(f)
    tok = PreTrainedTokenizerFast(tokenizer_file=f"{model_dir}/tokenizer.json",
                                  eos_token=settings["eos_token"],
                                  pad_token=settings.get("pad_token") or settings["eos_token"])
    with open(f"{model_dir}/chat_template.jinja", encoding="utf-8") as f:
        tok.chat_template = f.read()
    return tok


def load_model(base, which):
    """As tools/val_loss.py."""
    sys.modules["tokamax.experimental.torch_tpu.ops.gdn2"] = None  # CPU delta rule, no TPU kernels
    import torch
    import dory2_torchtpu as dory2

    torch.set_num_threads(int(os.environ.get("QUIZ_THREADS", "30")))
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


def score(model, items, loops):
    import torch

    right = 0
    with torch.no_grad():
        for ids, choices, answer in items:
            hidden = model(torch.tensor([ids]), loops=loops)
            logits = model.logits(hidden[:, len(ids) - 1])[0]
            right += int(int(logits[choices].argmax()) == answer)
    return right / len(items)


def group_means(acc):
    """Unweighted mean over the sets of each group that were run."""
    out = {}
    for group, members in H.GROUPS.items():
        got = [acc[m] for m in members if m in acc]
        if got:
            out[group] = sum(got) / len(got)
    return out


def table(sets, chance, models):
    w = max([12] + [len(m["name"]) + 2 for m in models])
    cell = lambda v: f"{v:{w}.3f}" if v is not None else f"{'-':>{w}s}"  # noqa: E731
    print(f"{'set':38s}{'n':>5s}{'chance':>8s}" + "".join(f"{m['name']:>{w}s}" for m in models))
    for name, items in sets.items():
        print(f"{name:38s}{len(items):5d}{chance[name]:8.3f}"
              + "".join(cell(m["acc"].get(name)) for m in models))
    for group, members in H.GROUPS.items():
        if not any(n in sets for n in members):
            continue
        ran = [n for n in members if n in sets]
        print(f"{'mean ' + group:38s}{'':5s}{sum(chance[n] for n in ran) / len(ran):8.3f}"
              + "".join(cell(group_means(m["acc"]).get(group)) for m in models))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("models", nargs="*", help='"base" or trainer_state-format files')
    ap.add_argument("--base", default="/workspace/base")
    ap.add_argument("--loops", type=int, default=2)
    ap.add_argument("--limit", type=int, default=200, help="items per set")
    ap.add_argument("--sets", default="", help="comma list, default all: " + ",".join(H.QUIZ_SETS))
    ap.add_argument("--out", default="/tmp/dory/skills_quiz.json")
    ap.add_argument("--dry", action="store_true", help="build the sets and print counts, no model")
    a = ap.parse_args()
    if not a.models and not a.dry:
        ap.error('name at least one model ("base" or a save), or use --dry')

    tok = load_tokenizer(a.base)
    names = [x for x in a.sets.split(",") if x] or None
    sets = H.skill_sets(tok, limit=a.limit, sets=names)
    chance = {n: sum(1 / len(c) for _, c, _ in items) / len(items) for n, items in sets.items()}
    for name, items in sets.items():
        print(f"{name}: {len(items)} items, chance {chance[name]:.3f}, "
              f"longest prompt {max(len(it[0]) for it in items)} tokens", flush=True)
    if a.dry:
        print("DRY_DONE", flush=True)
        return

    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    results = {"loops": a.loops, "limit": a.limit, "version": H.VERSION, "chance": chance,
               "items": {n: len(items) for n, items in sets.items()}, "models": []}
    for which in a.models:
        model, info = load_model(a.base, which)
        print(info, flush=True)
        row = {"model": which, "name": os.path.basename(which), "info": info, "acc": {}}
        results["models"].append(row)
        for name, items in sets.items():
            t0 = time.time()
            row["acc"][name] = score(model, items, a.loops)
            row["groups"] = group_means(row["acc"])
            print(f"  {name}: {row['acc'][name]:.3f} ({time.time() - t0:.0f}s)", flush=True)
            with open(a.out, "w", encoding="utf-8") as f:
                json.dump(results, f, indent=1)
        del model
    table(sets, chance, results["models"])
    print(f"written: {a.out}\nQUIZ_DONE", flush=True)


if __name__ == "__main__":
    main()
    sys.stdout.flush()
    os._exit(0)  # streaming-dataset threads can keep the interpreter alive
