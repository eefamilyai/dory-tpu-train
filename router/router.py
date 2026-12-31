"""Pick Dory 2.0's loop count and thinking budget for one user request. CPU only.

    from router import decide
    decide("What is 17 * 23 + 9?")  ->  {"loops": 3, "think_budget": 1}

loops 1..4 = recurrent loops. think_budget 0 = thinking off, 1 = up to 256 thinking tokens,
2 = up to 1024, 3 = no limit (max_think_tokens() gives the number).

Needs numpy, torch (CPU), transformers, router_weights.npz next to this file, and the encoder
intfloat/multilingual-e5-small (MIT licence, about 470 MB, downloaded on first use).
"""
import os
import re

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
WEIGHTS = os.path.join(HERE, "router_weights.npz")
ENCODER = "intfloat/multilingual-e5-small"
MAX_TOKENS = 128          # encoder input tokens; longer text keeps its start and its end
THINK_TOKENS = (0, 256, 1024, None)

_CJK = re.compile("[\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff]")
_MATH = re.compile(r"[=+\-*/^<>$\\{}%|∫∑√≤≥×÷]")
_CODE = re.compile(r"```|\bdef |\bclass |\bimport |\breturn |\bfunction\b|#include|\bassert |;\s*\n")
_OPTIONS = re.compile(r"(?m)^\s*\(?[A-E][.)、]\s")


def max_think_tokens(budget: int):
    """think_budget -> token limit for the thinking part (0 = off, None = no limit)."""
    return THINK_TOKENS[budget]


def text_features(text: str) -> np.ndarray:
    """A few cheap surface features next to the sentence embedding."""
    n = max(len(text), 1)
    return np.array([
        np.log1p(len(text)) / 8.0,
        np.log1p(text.count("\n")) / 4.0,
        len(_CJK.findall(text)) / n,
        sum(c.isdigit() for c in text) / n * 4.0,
        len(_MATH.findall(text)) / n * 4.0,
        float(bool(_CODE.search(text))),
        float(len(_OPTIONS.findall(text)) >= 2),
        float("?" in text or "？" in text),
    ], np.float32)


class Encoder:
    """multilingual-e5-small, mean pooled and L2 normalised, frozen."""

    def __init__(self, name=ENCODER, threads=None, max_tokens=MAX_TOKENS):
        import torch
        from transformers import AutoModel, AutoTokenizer
        if threads:
            torch.set_num_threads(threads)
        self.torch = torch
        self.max_tokens = max_tokens
        self.tok = AutoTokenizer.from_pretrained(name)
        self.model = AutoModel.from_pretrained(name).eval()

    def ids(self, text):
        # characters are cut first so that a very long request costs no tokenizer time
        if len(text) > 8000:
            text = text[:4000] + "\n" + text[-4000:]
        ids = self.tok("query: " + text, add_special_tokens=False)["input_ids"]
        room = self.max_tokens - 2
        if len(ids) > room:
            ids = ids[:room // 2] + ids[-(room - room // 2):]
        return [self.tok.cls_token_id] + ids + [self.tok.sep_token_id]

    def __call__(self, texts):
        torch = self.torch
        rows = [self.ids(t) for t in texts]
        width = max(map(len, rows))
        ids = torch.full((len(rows), width), self.tok.pad_token_id)
        mask = torch.zeros((len(rows), width), dtype=torch.long)
        for i, r in enumerate(rows):
            ids[i, :len(r)] = torch.tensor(r)
            mask[i, :len(r)] = 1
        with torch.inference_mode():
            h = self.model(input_ids=ids, attention_mask=mask).last_hidden_state
            v = (h * mask[..., None]).sum(1) / mask.sum(1, keepdim=True)
            v = torch.nn.functional.normalize(v, dim=-1)
        return v.numpy()


def mlp(weights, head, x):
    """x [N, F] -> the outputs [N, 3] of the "loops" or "think" network."""
    h = (x - weights["mean"]) / weights["std"]
    for i in range(int(weights[f"{head}_layers"])):
        h = np.maximum(h @ weights[f"{head}_w{i}"] + weights[f"{head}_b{i}"], 0.0)
    return h @ weights[f"{head}_out_w"] + weights[f"{head}_out_b"]


def loop_gaps(weights, x):
    """Predicted reply NLL at loops 1..4 minus that at loops 4, [N, 4] (the last column is 0)."""
    gaps = mlp(weights, "loops", x) / float(weights["gap_scale"])
    return np.concatenate([gaps, np.zeros((len(gaps), 1))], 1)


def pick_loops(gaps, tolerance):
    """Level 0..3: the fewest loops predicted within `tolerance` of the best."""
    return np.argmax(gaps <= gaps.min(1, keepdims=True) + tolerance, axis=1)


def pick_budget(logits, threshold):
    """Level 0..3 from ordinal logits (k = "needs more than budget k"): step up while likely enough."""
    p = 1.0 / (1.0 + np.exp(-logits))
    return np.cumprod(p > threshold, axis=-1).sum(-1)


class Router:
    def __init__(self, weights=WEIGHTS, encoder=None, threads=None):
        with np.load(weights) as f:
            self.w = {k: f[k] for k in f.files}
        max_tokens = int(self.w.get("max_tokens", MAX_TOKENS))
        self.encoder = encoder or Encoder(threads=threads, max_tokens=max_tokens)

    def decide(self, text: str, loops_tolerance=None, think_threshold=None) -> dict:
        """Higher values spend less compute, lower ones more. None = the trained default.

        loops_tolerance: how much predicted reply NLL (nats per token) may be given up for fewer loops.
        think_threshold: probability needed to step up to the next thinking budget."""
        x = np.concatenate([self.encoder([text])[0], text_features(text)])[None]
        lt = float(self.w["loops_tolerance"]) if loops_tolerance is None else loops_tolerance
        tt = float(self.w["think_threshold"]) if think_threshold is None else think_threshold
        return {"loops": int(pick_loops(loop_gaps(self.w, x), lt)[0]) + 1,
                "think_budget": int(pick_budget(mlp(self.w, "think", x), tt)[0])}


_router = None


def decide(text: str) -> dict:
    global _router
    if _router is None:
        _router = Router()
    return _router.decide(text)


if __name__ == "__main__":
    import sys
    print(decide(" ".join(sys.argv[1:]) or "Hello! How are you today?"))
