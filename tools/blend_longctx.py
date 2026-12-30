"""Blend only the long-range weights of a trained state back toward the released model.

Training at 1K tokens gives the parts that carry long-range memory no reason to keep it.
This resets those parts partway (or fully) to the released model and leaves every other
trained weight exactly as it is (the "attention-only" merge of PRISM, arXiv 2603.17074).

  python tools/blend_longctx.py --state /workspace/out/last_good_state.pt --alpha 0.7
  python tools/blend_longctx.py --state /workspace/out/last_good_state.pt --drift-only

  --alpha  share of the released value in each selected tensor: 1.0 = fully reset to released,
           0.5 = halfway, 0 = unchanged. The other tensors are always kept as trained.
  --set    which tensors count as long-range:
           attn        q/k/v/o of the 6 full-attention layers (PRISM's attention-only merge)
           gates       delta-rule memory controls: A_log, dt_bias, a_proj (decay), b_proj
                       (write strength), conv1d
           attn+gates  both (default)
           attn+gdn    attention plus every delta-rule mixer weight
  --drift-only  print how far the selected tensors moved from the released model and stop.

Writes a trainer_state-format file (default /workspace/blend/blend_<set>_a<alpha>.pt, ~6.6 GB):
mcq_check.py (`trained N <file>`), recall_check.py and merge_state.py read it like any save.
CPU only; a minute or two.
"""
import argparse
import json
import os
import time

import torch
from safetensors import safe_open

ATTN = ("mixer.q_proj.weight", "mixer.k_proj.weight", "mixer.v_proj.weight", "mixer.o_proj.weight")
GATES = ("mixer.A_log", "mixer.dt_bias", "mixer.a_proj.weight", "mixer.b_proj.weight",
         "mixer.conv1d.weight")


def selected(name, layer_types, which):
    """True if `name` (model.layers.I.SUB) is a long-range tensor under set `which`."""
    parts = name.split(".")
    if len(parts) < 4 or parts[1] != "layers":
        return False
    kind, sub = layer_types[int(parts[2])], ".".join(parts[3:])
    attn = kind == "full_attention" and sub in ATTN
    if which == "attn":
        return attn
    if kind != "linear_attention":
        return attn and which != "gates"
    if which in ("gates", "attn+gates"):
        return sub in GATES
    return which == "attn+gdn" and sub.startswith("mixer.")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="/workspace/base", help="released model (safetensors)")
    ap.add_argument("--state", required=True, help="trainer_state-format save to blend")
    ap.add_argument("--alpha", type=float, default=1.0)
    ap.add_argument("--set", dest="which", default="attn+gates",
                    choices=("attn", "gates", "attn+gates", "attn+gdn"))
    ap.add_argument("--out", default=None)
    ap.add_argument("--drift-only", action="store_true")
    a = ap.parse_args()
    if not 0.0 <= a.alpha <= 1.0:
        raise SystemExit("--alpha must be between 0 and 1")

    t0 = time.time()
    layer_types = json.load(open(os.path.join(a.base, "config.json")))["layer_types"]
    ck = torch.load(a.state, map_location="cpu", weights_only=True, mmap=True)
    W = ck["weights"]
    names = [n for n in W if selected(n, layer_types, a.which)]
    if not names:
        raise SystemExit(f"no tensors selected for --set {a.which}")
    base = {}
    for shard in sorted(f for f in os.listdir(a.base) if f.endswith(".safetensors")):
        with safe_open(os.path.join(a.base, shard), framework="pt") as f:
            for n in names:
                if n in f.keys():
                    base[n] = f.get_tensor(n).float()
    missing = [n for n in names if n not in base]
    if missing:
        raise SystemExit(f"{len(missing)} selected tensors missing from the base model, e.g. {missing[:3]}")

    # how far training moved the selected tensors (relative L2 per group)
    groups = {}
    for n in names:
        sub = layer_types[int(n.split(".")[2])].replace("_attention", "") + " " + ".".join(n.split(".")[3:])
        d, b =(W[n].float() - base[n]).norm().item() ** 2, base[n].norm().item() ** 2
        g = groups.setdefault(sub, [0.0, 0.0, 0])
        g[0] += d
        g[1] += b
        g[2] += 1
    print(f"state: step {ck.get('step')}, {ck.get('tokens', 0) / 1e6:.1f}M tokens; set {a.which}: "
          f"{len(names)} tensors, {sum(W[n].numel() for n in names) / 1e6:.0f}M weights "
          f"of {sum(t.numel() for t in W.values()) / 1e6:.0f}M trained")
    for sub, (d, b, k) in sorted(groups.items()):
        print(f"  {sub:27s} x{k:<3d} moved {100 * (d / b) ** 0.5:.3f}% from released")
    if a.drift_only:
        return

    out = a.out or f"/workspace/blend/blend_{a.which}_a{a.alpha:.2f}.pt"
    os.makedirs(os.path.dirname(out), exist_ok=True)
    new = dict(W)
    for n in names:
        new[n] = (a.alpha * base[n] + (1.0 - a.alpha) * W[n].float()).to(W[n].dtype)
    meta = {k: v for k, v in ck.items() if k != "weights"}
    meta["blend"] = {"set": a.which, "alpha": a.alpha, "tensors": len(names), "from": a.state}
    torch.save({**meta, "weights": new}, out + ".tmp")
    os.replace(out + ".tmp", out)
    print(f"wrote {out} ({os.path.getsize(out) / 1e9:.1f} GB) in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
