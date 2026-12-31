"""Labels from the teacher-forced scores, then the router's MLP on frozen e5-small embeddings.

  python train_router.py labels     label distributions and the trade-off tables (data/labels.json)
  python train_router.py train      embed, train, evaluate, export router_weights.npz (data/report.json)

Loop label  = the smallest loop count whose mean reply NLL is within LOOP_TOL of the best of the four.
Think label = 0 if the full trace lowers the final reply's NLL by less than MIN_GAIN nats per token,
              else the smallest budget that gets FRAC of that drop. Rows without a trace have none.
The loop head does not learn that label directly: it predicts each loop count's NLL gap to loops 4
and takes the fewest loops within a tolerance (better than a 4-class head on the same data).
CPU only; run on the TPU VM from /workspace/speed/router.
"""
import collections
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data")
sys.path.insert(0, HERE)

import router  # noqa: E402

LOOP_TOL = float(os.environ.get("LOOP_TOL", "0.02"))
MIN_GAIN = float(os.environ.get("MIN_GAIN", "0.1"))
FRAC = float(os.environ.get("FRAC", "0.8"))
MAX_TOKENS = int(os.environ.get("MAX_TOKENS", router.MAX_TOKENS))
TOLS = (0.0, 0.005, 0.01, 0.02, 0.03, 0.05, 0.1)
PASSES = np.array([52, 76, 100, 124], float)
SPEED = np.array([156, 111, 92, 74], float)   # decode tok/s at loops 1..4, measured on the .218 GPU
CAPS = (0, 256, 1024, 10**9)


def read(name):
    path = os.path.join(DATA, name)
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f]


class Set:
    """Prompts joined with their scores."""

    def __init__(self):
        rows = read("prompts.jsonl")
        loops = [{r["id"]: r for r in read(f"scores_loops{n}.jsonl")} for n in (1, 2, 3, 4)]
        think = collections.defaultdict(dict)
        for r in read("scores_think.jsonl"):
            think[r["id"]][r["level"]] = r
        self.rows = [r for r in rows if all(r["id"] in s for s in loops)]
        n = len(self.rows)
        self.nll = np.array([[s[r["id"]]["nll"] for s in loops] for r in self.rows])
        first = [loops[0][r["id"]] for r in self.rows]
        self.reply = np.array([x["tokens"] - x["prompt_tokens"] for x in first], float)
        self.mcq = np.array([bool(r["choices"]) for r in self.rows])
        self.right = np.zeros((n, 4))
        for i, r in enumerate(self.rows):
            if r["choices"]:
                for k, s in enumerate(loops):
                    self.right[i, k] = int(np.argmax(s[r["id"]]["choice_logp"])) == r["correct"]
        # think: NLL per budget level; a level past the trace's end equals the last one measured
        self.think_nll = np.full((n, 4), np.nan)
        self.trace_len = np.full(n, np.nan)
        for i, r in enumerate(self.rows):
            got = think.get(r["id"])
            if not got or 0 not in got or len(got) < 2:
                continue
            last = max(got)
            length = got[last]["trace_len"]
            need = 1 + sum(1 for cap in CAPS[:3] if cap < length)  # levels that differ for this trace
            if len(got) < need:
                continue
            self.think_nll[i] = [got[min(level, last)]["nll"] for level in range(4)]
            self.trace_len[i] = length
        self.traced = ~np.isnan(self.trace_len)
        self.cat = np.array([r["cat"] for r in self.rows])
        self.src = np.array([r["src"] for r in self.rows])
        self.heldout = np.array([bool(r["heldout"]) for r in self.rows])
        # expected thinking tokens per budget, per category, from the reference traces
        self.think_tokens = np.zeros((n, 4))
        every = self.trace_len[self.traced]
        for cat in set(self.cat):
            mine = self.trace_len[self.traced & (self.cat == cat)]
            mine = mine if len(mine) >= 30 else every
            self.think_tokens[self.cat == cat] = [np.minimum(mine, cap).mean() for cap in CAPS]
        for k, cap in enumerate(CAPS):
            self.think_tokens[self.traced, k] = np.minimum(self.trace_len[self.traced], cap)
        # the reference traces are often much shorter than Dory's own thinking: a second estimate from
        # its measured thinking lengths (validate_think.py, GSM8K only), the same for every prompt
        self.dory_think = None
        if os.path.exists(os.path.join(DATA, "validate.jsonl")):
            length = np.array([max(r["on_tokens"] - r["off_tokens"], 0) for r in read("validate.jsonl")])
            self.dory_think = np.array([np.minimum(length, cap).mean() for cap in CAPS])

    def loop_labels(self, tol):
        """0..3 (loops - 1)."""
        return np.argmax(self.nll <= self.nll.min(1, keepdims=True) + tol, axis=1)

    def think_labels(self, min_gain, frac):
        """0..3, or -1 for rows without a trace."""
        out = np.full(len(self.rows), -1)
        t = self.think_nll[self.traced]
        gain = t[:, :1] - t
        full = gain[:, 3]
        level = np.argmax(gain >= frac * full[:, None], axis=1)
        out[self.traced] = np.where(full < min_gain, 0, level)
        return out

    def cost(self, loops, think, mask):
        """loops 0..3, think 0..3 arrays -> (mean layer passes, mean seconds per request, mean tokens)."""
        i = np.flatnonzero(mask)
        tokens = self.reply[i] + self.think_tokens[i, think[i]]
        dory = {}
        if self.dory_think is not None:
            own = self.reply[i] + self.dory_think[think[i]]
            dory = {"tokens_dory_lengths": float(own.mean()),
                    "seconds_dory_lengths": float((own / SPEED[loops[i]]).mean())}
        return {**dory, "passes_per_token": float(PASSES[loops[i]].mean()),
                "tokens_per_request": float(tokens.mean()),
                "seconds_per_request": float((tokens / SPEED[loops[i]]).mean()),
                "mega_passes_per_request": float((tokens * PASSES[loops[i]]).mean() / 1e3)}

    def quality(self, loops, think, mask):
        i = np.flatnonzero(mask)
        j = np.flatnonzero(mask & self.traced)
        m = np.flatnonzero(mask & self.mcq)
        return {"reply_nll": float(self.nll[i, loops[i]].mean()),
                "mcq_accuracy": float(self.right[m, loops[m]].mean()) if len(m) else None,
                "final_nll_after_thinking": float(self.think_nll[j, think[j]].mean()) if len(j) else None}


def dist(labels, n=4):
    c = np.bincount(labels[labels >= 0], minlength=n)
    return [round(float(x) / max(c.sum(), 1), 3) for x in c]


def fixed(s, loops, budget):
    return np.full(len(s.rows), loops - 1), np.full(len(s.rows), budget)


BASELINES = {"loops3_think2 (serving default)": (3, 2), "loops2_think3 (always think)": (2, 3),
             "loops4_think3": (4, 3), "loops4_off": (4, 0), "loops3_off": (3, 0), "loops1_off": (1, 0)}


def labels_report(s):
    n = len(s.rows)
    out = {"rows": n, "heldout": int(s.heldout.sum()), "traced": int(s.traced.sum()), "mcq": int(s.mcq.sum()),
           "by_source": dict(collections.Counter(s.src.tolist())), "by_cat": dict(collections.Counter(s.cat.tolist()))}
    out["mean_reply_nll_by_loops"] = [round(float(x), 4) for x in s.nll.mean(0)]
    out["mcq_accuracy_by_loops"] = [round(float(x), 4) for x in s.right[s.mcq].mean(0)]
    gap = s.nll - s.nll.min(1, keepdims=True)
    out["gap_quantiles_by_loops"] = {q: [round(float(x), 4) for x in np.quantile(gap, q, axis=0)]
                                     for q in (0.25, 0.5, 0.75, 0.9, 0.97)}
    out["best_loops_share"] = dist(np.argmin(s.nll, 1))
    everything = np.ones(n, bool)
    out["tolerance"] = {}
    for tol in TOLS:
        lab = s.loop_labels(tol)
        out["tolerance"][tol] = {
            "labels_loops1to4": dist(lab),
            "passes_per_token": round(float(PASSES[lab].mean()), 1),
            "nll_over_best": round(float((s.nll[everything, lab] - s.nll.min(1)).mean()), 4),
            "nll_over_loops3": round(float((s.nll[everything, lab] - s.nll[:, 2]).mean()), 4),
            "mcq_accuracy": round(float(s.right[s.mcq, lab[s.mcq]].mean()), 4)}
    t = s.think_nll[s.traced]
    full = t[:, 0] - t[:, 3]
    out["full_trace_gain_quantiles"] = {q: round(float(np.quantile(full, q)), 3)
                                        for q in (0.05, 0.1, 0.25, 0.5, 0.75, 0.9)}
    out["final_nll_by_budget"] = [round(float(x), 4) for x in t.mean(0)]
    out["trace_len_quantiles"] = {q: int(np.quantile(s.trace_len[s.traced], q)) for q in (0.1, 0.5, 0.9)}
    out["think_grid"] = {}
    j = np.flatnonzero(s.traced)
    for min_gain in (0.05, 0.1, 0.2):
        for frac in (0.7, 0.8, 0.9):
            lab = s.think_labels(min_gain, frac)
            out["think_grid"][f"gain{min_gain}_frac{frac}"] = {
                "labels_budget0to3": dist(lab),
                "mean_think_tokens": round(float(s.think_tokens[j, lab[j]].mean())),
                "final_nll": round(float(s.think_nll[j, lab[j]].mean()), 4)}
    out["by_source_labels"] = {}
    lab, tl = s.loop_labels(LOOP_TOL), s.think_labels(MIN_GAIN, FRAC)
    for src in sorted(set(s.src)):
        m = s.src == src
        out["by_source_labels"][src] = {"n": int(m.sum()), "loops": dist(lab[m]), "think": dist(tl[m]),
                                        "traced": int((tl[m] >= 0).sum()),
                                        "nll_by_loops": [round(float(x), 3) for x in s.nll[m].mean(0)]}
    return out


def features(s):
    path = os.path.join(DATA, f"embeddings_{MAX_TOKENS}.npz")
    ids = np.array([r["id"] for r in s.rows])
    if os.path.exists(path):
        with np.load(path) as f:
            if len(f["ids"]) == len(ids) and (f["ids"] == ids).all():
                return f["x"]
    enc = router.Encoder(threads=int(os.environ.get("EMB_THREADS", "32")), max_tokens=MAX_TOKENS)
    texts = [r["router"] for r in s.rows]
    order = np.argsort([len(t) for t in texts])
    out = np.zeros((len(texts), 384), np.float32)
    for a in range(0, len(order), 64):
        part = order[a:a + 64]
        out[part] = enc([texts[i] for i in part])
    x = np.concatenate([out, np.stack([router.text_features(t) for t in texts])], 1)
    np.savez(path, ids=ids, x=x)
    return x


def fit(z, target, mask, train, val, kind, seed=0, hidden=(256, 128)):
    """One small MLP, three outputs. kind "gap": regression (MSE); "ordinal": BCE, target k = "label > k".
    Early stopping on val; rows with mask 0 are ignored. Returns (layers as numpy, outputs for all rows)."""
    import torch
    torch.manual_seed(seed)
    torch.set_num_threads(int(os.environ.get("FIT_THREADS", "16")))
    z = torch.tensor(z, dtype=torch.float32)
    y = torch.tensor(target, dtype=torch.float32)
    layers, width = [], z.shape[1]
    for h in hidden:
        layers += [torch.nn.Linear(width, h), torch.nn.ReLU(), torch.nn.Dropout(0.3)]
        width = h
    net = torch.nn.Sequential(*layers, torch.nn.Linear(width, 3))
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=0.1)
    ti = torch.tensor(np.flatnonzero(train & mask))
    vi = torch.tensor(np.flatnonzero(val & mask))

    def loss(i):
        if kind == "gap":
            return torch.nn.functional.mse_loss(net(z[i]), y[i])
        return torch.nn.functional.binary_cross_entropy_with_logits(net(z[i]), y[i])

    best, state, bad = 1e9, None, 0
    for epoch in range(80):
        net.train()
        for batch in ti[torch.randperm(len(ti))].split(256):
            opt.zero_grad()
            loss(batch).backward()
            opt.step()
        net.eval()
        with torch.no_grad():
            v = loss(vi).item()
        if v < best - 1e-5:
            best, state, bad = v, {k: a.clone() for k, a in net.state_dict().items()}, 0
        else:
            bad += 1
            if bad >= 8:
                break
    net.load_state_dict(state)
    net.eval()
    linear = [m for m in net if isinstance(m, torch.nn.Linear)]
    arrays = [(m.weight.detach().numpy().T.copy(), m.bias.detach().numpy().copy()) for m in linear]
    return arrays


GAP_SCALE = 5.0
TOLERANCES = (0.0, 0.0025, 0.005, 0.0075, 0.01, 0.0125, 0.015, 0.02, 0.025, 0.03, 0.04, 0.06)


def fit_router(s, x, yt, train, val):
    mean, std = x[train].mean(0), x[train].std(0) + 1e-4
    z = (x - mean) / std
    w = {"mean": mean.astype(np.float32), "std": std.astype(np.float32),
         "gap_scale": np.array(GAP_SCALE, np.float32), "max_tokens": np.array(MAX_TOKENS)}
    gaps = np.clip(s.nll[:, :3] - s.nll[:, 3:4], -0.3, 0.6) * GAP_SCALE
    heads = {"loops": fit(z, gaps, np.ones(len(x), bool), train, val, "gap"),
             "think": fit(z, (yt[:, None] > np.arange(3)).astype(np.float32), yt >= 0, train, val, "ordinal")}
    for name, arrays in heads.items():
        w[f"{name}_layers"] = np.array(len(arrays) - 1)
        for i, (a, b) in enumerate(arrays[:-1]):
            w[f"{name}_w{i}"], w[f"{name}_b{i}"] = a, b
        w[f"{name}_out_w"], w[f"{name}_out_b"] = arrays[-1]
    return w


def predict(w, x, tolerance, threshold):
    return (router.pick_loops(router.loop_gaps(w, x), tolerance),
            router.pick_budget(router.mlp(w, "think", x), threshold))


def loop_point(s, loops, mask):
    """(mean layer passes, reply NLL over the per-prompt best, MCQ accuracy) of a loop choice."""
    i = np.flatnonzero(mask)
    j = np.flatnonzero(mask & s.mcq)
    return {"passes_per_token": round(float(PASSES[loops[i]].mean()), 1),
            "nll_over_best": round(float((s.nll[i, loops[i]] - s.nll[i].min(1)).mean()), 4),
            "mcq_accuracy": round(float(s.right[j, loops[j]].mean()), 4) if len(j) else None}


def frontier(s, w, x, train, mask):
    """Compute against quality: the router at several tolerances, next to policies that need no router."""
    out = {f"always loops {k + 1}": loop_point(s, np.full(len(s.rows), k), mask) for k in range(4)}
    gap = s.nll - s.nll.min(1, keepdims=True)
    for tau in (0.005, 0.02, 0.05):  # knows only which dataset the prompt came from
        pick = np.zeros(len(s.rows), int)
        for src in set(s.src):
            mine = gap[train & (s.src == src)].mean(0)
            pick[s.src == src] = np.argmax(mine <= mine.min() + tau)
        out[f"dataset only, tol {tau}"] = loop_point(s, pick, mask)
    for tau in TOLERANCES:
        out[f"router, tol {tau}"] = loop_point(s, predict(w, x, tau, 0.5)[0], mask)
    out["oracle labels"] = loop_point(s, s.loop_labels(LOOP_TOL), mask)
    return out


def classify(true, pred):
    cm = np.zeros((4, 4), int)
    np.add.at(cm, (true, pred), 1)
    return {"accuracy": round(float((true == pred).mean()), 4),
            "within_one": round(float((np.abs(true - pred) <= 1).mean()), 4),
            "majority_class_accuracy": round(float(np.bincount(true, minlength=4).max() / len(true)), 4),
            "confusion_rows_true_cols_pred": cm.tolist(),
            "mean_abs_error": round(float(np.abs(true - pred).mean()), 3)}


def evaluate(s, w, x, yl, yt, mask, lt, tt):
    pl, pt = predict(w, x, lt, tt)
    j = mask & s.traced
    on_true, on_pred = yt[j] > 0, pt[j] > 0
    tp = int((on_true & on_pred).sum())
    ot = np.where(yt < 0, pt, yt)
    out = {"loops": classify(yl[mask], pl[mask]), "think_budget": classify(yt[j], pt[j]),
           "think_on_precision": round(tp / max(int(on_pred.sum()), 1), 4),
           "think_on_recall": round(tp / max(int(on_true.sum()), 1), 4),
           "think_on_base_rate": round(float(on_true.mean()), 4),
           "predicted_loops_share": dist(pl[mask]), "predicted_think_share": dist(pt[mask]),
           "router": {**s.cost(pl, pt, mask), **s.quality(pl, pt, mask)},
           "oracle_labels": {**s.cost(yl, ot, mask), **s.quality(yl, ot, mask)}}
    for name, (loops, budget) in BASELINES.items():
        a, b = fixed(s, loops, budget)
        base = {**s.cost(a, b, mask), **s.quality(a, b, mask)}
        base["router_saves_passes_per_token"] = round(1 - out["router"]["passes_per_token"] / base["passes_per_token"], 4)
        base["router_saves_time"] = round(1 - out["router"]["seconds_per_request"] / base["seconds_per_request"], 4)
        if s.dory_think is not None:
            base["router_saves_time_dory_lengths"] = round(
                1 - out["router"]["seconds_dory_lengths"] / base["seconds_dory_lengths"], 4)
        out[name] = base
    return out


def main():
    s = Set()
    if sys.argv[1] == "labels":
        report = labels_report(s)
        with open(os.path.join(DATA, "labels.json"), "w") as f:
            json.dump(report, f, indent=1)
        for k, v in report.items():
            if isinstance(v, dict):
                print(k)
                for a, b in v.items():
                    print("   ", a, b)
            else:
                print(k, v)
        return
    x = features(s)
    yl, yt = s.loop_labels(LOOP_TOL), s.think_labels(MIN_GAIN, FRAC)
    group = np.array([int(r["group"][-6:], 16) for r in s.rows])
    val = ~s.heldout & (group % 9 == 1)
    train = ~s.heldout & ~val
    w = fit_router(s, x, yt, train, val)
    report = {"loop_tol": LOOP_TOL, "min_gain": MIN_GAIN, "frac": FRAC, "max_tokens": MAX_TOKENS,
              "n": {"train": int(train.sum()), "val": int(val.sum()), "heldout": int(s.heldout.sum()),
                    "train_traced": int((train & s.traced).sum()),
                    "heldout_traced": int((s.heldout & s.traced).sum())}}
    report["frontier_val"] = frontier(s, w, x, train, val)
    report["frontier_heldout"] = frontier(s, w, x, train, s.heldout)
    # default tolerance: the largest that is, on validation, no worse than always using loops 3
    bar = report["frontier_val"]["always loops 3"]["nll_over_best"]
    fine = [t for t in TOLERANCES if report["frontier_val"][f"router, tol {t}"]["nll_over_best"] <= bar]
    lt = float(os.environ.get("LOOPS_TOLERANCE", max(fine) if fine else 0.0))
    tt = float(os.environ.get("THINK_THRESHOLD", "0.5"))
    w["loops_tolerance"], w["think_threshold"] = np.array(lt, np.float32), np.array(tt, np.float32)
    report["loops_tolerance"], report["think_threshold"] = lt, tt
    report["heldout"] = evaluate(s, w, x, yl, yt, s.heldout, lt, tt)
    # thinking cost rests on the reference traces: repeat on the held-out prompts that have one
    both = evaluate(s, w, x, yl, yt, s.heldout & s.traced, lt, tt)
    report["heldout_traced_only"] = {k: both[k] for k in ["router", "oracle_labels", *BASELINES]}
    pl, pt = predict(w, x, lt, tt)
    report["heldout_by_cat"] = {}
    for cat in sorted(set(s.cat)):
        m = s.heldout & (s.cat == cat)
        j = m & s.traced
        report["heldout_by_cat"][cat] = {
            "n": int(m.sum()), "loops_acc": round(float((pl[m] == yl[m]).mean()), 3),
            "loops": loop_point(s, pl, m), "always_loops3": loop_point(s, np.full(len(s.rows), 2), m),
            "think_acc": round(float((pt[j] == yt[j]).mean()), 3) if j.any() else None,
            "predicted_loops": dist(pl[m]), "predicted_think": dist(pt[m])}
    # how much is just knowing the dataset: leave one source out of training, test on it
    report["leave_source_out"] = {}
    for src in ("math", "knights", "csqa", "nemo_chat_on", "dolly", "cqia", "mot_code"):
        out_src = s.src == src
        w2 = fit_router(s, x, yt, train & ~out_src, val & ~out_src)
        a, b = predict(w2, x, lt, tt)
        m, j = out_src, out_src & s.traced
        report["leave_source_out"][src] = {
            "n": int(m.sum()), "loops": loop_point(s, a, m),
            "always_loops3": loop_point(s, np.full(len(s.rows), 2), m),
            "think_acc": round(float((b[j] == yt[j]).mean()), 3) if j.any() else None,
            "think_majority": round(float(np.bincount(yt[j], minlength=4).max() / j.sum()), 3) if j.any() else None}
    np.savez_compressed(os.path.join(HERE, "router_weights.npz"), **w)
    with open(os.path.join(DATA, "report.json"), "w") as f:
        json.dump(report, f, indent=1)
    print(json.dumps(report))


if __name__ == "__main__":
    main()
