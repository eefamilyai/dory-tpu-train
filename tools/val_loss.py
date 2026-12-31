"""Held-out loss (val loss) of the released model, saves or blends, on CPU.

The same blocks as the trainer's own closing evaluation: for each source of the mix, the first
20 blocks of 512 tokens from the held-out head of the stream (the first 500 rows, which training
skips by content hash). Chat-format sources are scored on assistant tokens only, like training.
The model runs in fp32 on CPU, the trainer in bf16 on TPU, so compare models within this tool.

  TPU_VISIBLE_DEVICES= JAX_PLATFORMS=cpu DORY_MIX=v3 taskset -c 90-119 nice -n 19 \
    ~/venv312/bin/python tools/val_loss.py base /workspace/blend/src.pt --loops 2

MODELS: "base" = the released model, or any trainer_state-format file (saves, blends).
--loops 1,2,4 scores each loop count (the loop gap in loss terms; costs one pass per count).
The blocks are streamed once and cached in $VAL_BLOCKS (default /tmp/dory/val_blocks_<len>x<n>.json),
so parallel runs on other cores, and later runs on the final save, score exactly the same tokens.
Writes $VAL_OUT (default /tmp/dory/val_loss.json) after every model. Needs the HF token for the
gated nemo_chat source (or DORY_DROP=nemo_chat). Give each run its own VAL_OUT.
"""
import argparse
import json
import os
import sys
import time

os.environ.setdefault("JAX_PLATFORMS", "cpu")
os.environ["TORCH_DEVICE_BACKEND_AUTOLOAD"] = "0"
os.environ.setdefault("DORY_MIX", "v3")
sys.modules["tokamax.experimental.torch_tpu.ops.gdn2"] = None  # CPU delta rule, no TPU kernels
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

torch.set_num_threads(int(os.environ.get("VAL_THREADS", "30")))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "train"))
import train_torchtpu as T  # noqa: E402  (the repo copy: its heldout_blocks has the 2026-12-31 fix)

dory2 = T.dory2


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


def get_blocks(tok, length, per_source):
    path = os.environ.get("VAL_BLOCKS", f"/tmp/dory/val_blocks_{length}x{per_source}.json")
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            return json.load(f), path
    blocks = {name: [[list(b), list(m)] for b, m in got]
              for name, got in T.heldout_blocks(tok, length, per_source).items()}
    tmp = f"{path}.{os.getpid()}"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(blocks, f)
    os.replace(tmp, path)
    return blocks, path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("models", nargs="+", help='"base" or trainer_state-format files')
    ap.add_argument("--base", default="/workspace/base")
    ap.add_argument("--length", type=int, default=512)
    ap.add_argument("--per-source", type=int, default=20)
    ap.add_argument("--loops", default="2", help="comma list, e.g. 1,2,4")
    a = ap.parse_args()
    os.makedirs("/tmp/dory", exist_ok=True)
    out_path = os.environ.get("VAL_OUT", "/tmp/dory/val_loss.json")
    loops_list = [int(x) for x in a.loops.split(",")]

    tok = T.load_tokenizer(a.base)
    blocks, path = get_blocks(tok, a.length, a.per_source)
    shares = dict(T.MIX)
    print(f"blocks: {path}, " + ", ".join(f"{n} {len(b)}" for n, b in blocks.items()), flush=True)
    results = {"mix": os.environ.get("DORY_MIX"), "length": a.length, "per_source": a.per_source,
               "blocks": path, "models": []}
    for which in a.models:
        model, info = load_model(a.base, which)
        print(info, flush=True)
        row = {"model": which, "info": info, "by_loops": {}}
        with torch.no_grad():
            for loops in loops_list:
                per, t0 = {}, time.time()
                tot_loss, tot_n = 0.0, 0
                for name, items in blocks.items():
                    s, n = 0.0, 0
                    for block, mask in items:
                        keep = torch.tensor(mask[1:]).bool()
                        if not keep.any():
                            continue
                        ids = torch.tensor([block])
                        hidden = model(ids, loops=loops)
                        logits = model.logits(hidden[0, :-1][keep]).float()  # scored positions only
                        s += float(F.cross_entropy(logits, ids[0, 1:][keep], reduction="sum"))
                        n += int(keep.sum())
                    if n:
                        per[name] = round(s / n, 4)
                        tot_loss, tot_n = tot_loss + s, tot_n + n
                mix_w = sum(shares.get(k, 0) for k in per)
                summary = {"by_source": per,
                           "mean_tokens": round(tot_loss / max(tot_n, 1), 4),  # every scored token
                           "mean_mix": round(sum(per[k] * shares.get(k, 0) for k in per) / max(mix_w, 1e-9), 4),
                           "tokens": tot_n, "seconds": round(time.time() - t0)}
                row["by_loops"][str(loops)] = summary
                print(f"  loops {loops}: mean {summary['mean_tokens']:.4f} (mix-weighted "
                      f"{summary['mean_mix']:.4f}) over {tot_n} tokens, {summary['seconds']}s", flush=True)
                print("    " + "  ".join(f"{k} {v:.3f}" for k, v in per.items()), flush=True)
        results["models"].append(row)
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(results, f, indent=1)
        del model
    print("VAL_DONE", flush=True)


if __name__ == "__main__":
    main()
