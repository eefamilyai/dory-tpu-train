"""Teacher-forced scoring of the router prompts with the released Dory 2.0 4B (jaxtrain/model.py).

  loops   mean NLL of the reference reply (thinking off) at loops 1, 2, 3, 4; for multiple choice also
          the log-probability of every choice letter at the first reply position.
  think   for rows with a reasoning trace: NLL of the final reply after (0) no trace, (1) the first 256
          trace tokens, (2) the first 1024, (3) the whole trace, each inside <think>...</think>.

Results are appended to data/scores_*.jsonl; a rerun skips what is there. One TPU chip.

  cd /workspace/speed/router && . ./env.sh && python score.py loops && python score.py think
"""
import collections
import json
import os
import sys
import time

os.environ.setdefault("TORCH_DEVICE_BACKEND_AUTOLOAD", "0")
HERE = os.path.dirname(os.path.abspath(__file__))
for extra in (os.path.join(HERE, "..", "jaxtrain"), os.path.join(HERE, "lib")):
    sys.path.insert(0, extra)

import numpy as np  # noqa: E402

BASE = os.environ.get("DORY_BASE", "/workspace/base")
DATA = os.path.join(HERE, "data")
EOS = 11
MAX_PROMPT = 1536        # longer prompts are left out
MAX_REPLY = 512          # reply tokens scored for the loop labels
MAX_FINAL = 384          # reply tokens scored after a trace
TRACE_HEAD, TRACE_TAIL = 1024, 2048   # a longer trace keeps its start and its end
BUDGETS = (0, 256, 1024, None)        # think_budget 0..3
BUCKETS = ((256, 32), (512, 20), (1024, 10), (2048, 5), (3072, 3), (5120, 2))
THINK_LOOPS = 3          # the serving default
THINK_PER_SOURCE = 1000


def load_rows():
    with open(os.path.join(DATA, "prompts.jsonl"), encoding="utf-8") as f:
        return [json.loads(line) for line in f]


class Encoder:
    def __init__(self):
        # not AutoTokenizer: it would parse config.json, whose layer types transformers rejects
        from transformers import PreTrainedTokenizerFast
        self.tok = PreTrainedTokenizerFast.from_pretrained(BASE)
        assert self.tok.chat_template, "no chat template in the model directory"

    def ids(self, text):
        return self.tok(text, add_special_tokens=False)["input_ids"]

    def prompt(self, user, think):
        text = self.tok.apply_chat_template([{"role": "user", "content": user}], tokenize=False,
                                            add_generation_prompt=True, enable_thinking=think)
        return self.ids(text)

    def loop_item(self, r):
        prompt = self.prompt(r["user"], False)
        if len(prompt) > MAX_PROMPT:
            return None
        reply = self.ids(r["resp"])[:MAX_REPLY]
        if not reply:
            return None
        item = {"id": r["id"], "ids": prompt + reply + [EOS], "scored": len(prompt), "choices": []}
        if r["choices"]:
            words = r["choices"]
            item["choices"] = [self.ids(c)[0] for c in words]
            assert len(set(item["choices"])) == len(words), (r["id"], words)
        return item

    def think_items(self, r):
        """One item per distinct budget: budgets that cover the whole trace share the last one."""
        if not r["trace"] or not r["final"]:
            return []
        off = self.prompt(r["user"], False)
        if len(off) > MAX_PROMPT:
            return []
        on = self.prompt(r["user"], True)
        trace = self.ids(r["trace"])
        final = self.ids(r["final"])[:MAX_FINAL] + [EOS]
        close = self.ids("</think>")
        out = []
        for level, budget in enumerate(BUDGETS):
            if budget == 0:
                head = off
            else:
                if level > 1 and len(trace) <= BUDGETS[level - 1]:
                    break  # the previous budget already held the whole trace
                if budget is None and len(trace) > TRACE_HEAD + TRACE_TAIL:
                    part = trace[:TRACE_HEAD] + trace[-TRACE_TAIL:]
                else:
                    part = trace if budget is None else trace[:budget]
                head = on + part + close
            out.append({"id": r["id"], "level": level, "ids": head + final, "scored": len(head),
                        "choices": [], "trace_len": len(trace)})
        return out


def bucket_of(n):
    for length, batch in BUCKETS:
        if n <= length:
            return length, batch
    return None


def main():
    what = sys.argv[1]
    limit = int(os.environ.get("SCORE_LIMIT", "0"))
    import jax
    import jax.numpy as jnp

    import model as M

    jax.config.update("jax_compilation_cache_dir", os.path.join(HERE, "jaxcache"))
    jax.config.update("jax_persistent_cache_min_compile_time_secs", 1.0)

    cfg = M.load_config(BASE)
    params = M.load_params(BASE)
    print("loaded", jax.devices(), flush=True)
    enc = Encoder()
    rows = load_rows()
    if limit:
        rows = rows[::max(1, len(rows) // limit)]

    def make(loops):
        @jax.jit
        def f(params, ids, labels, mask, pos, choice_ids):
            hidden = M.forward(params, ids, loops, cfg)
            nll = M.head_nll(params, hidden, labels, mask)
            at = hidden[jnp.arange(ids.shape[0]), pos]
            logp = jax.nn.log_softmax(M.chunk_logits(params, at))
            return (nll * mask).sum(1), jnp.take_along_axis(logp, choice_ids, 1)
        return f

    def score(items, loops, path, key):
        done = set()
        if os.path.exists(path):
            with open(path, encoding="utf-8") as f:
                done = {tuple(json.loads(line)[k] for k in key) for line in f}
        todo = [x for x in items if tuple(x[k] for k in key) not in done]
        groups = {}
        for x in todo:
            b = bucket_of(len(x["ids"]) - 1)
            if b:
                groups.setdefault(b, []).append(x)
        fn = make(loops)
        t0, total = time.time(), 0
        with open(path, "a", encoding="utf-8") as out:
            for (length, batch), group in sorted(groups.items()):
                group.sort(key=lambda x: len(x["ids"]))
                t1 = time.time()
                for at in range(0, len(group), batch):
                    part = group[at:at + batch]
                    ids = np.full((batch, length), EOS, np.int32)
                    labels = np.zeros((batch, length), np.int32)
                    mask = np.zeros((batch, length), np.float32)
                    pos = np.zeros(batch, np.int32)
                    choice_ids = np.zeros((batch, 5), np.int32)
                    for i, x in enumerate(part):
                        t = x["ids"]
                        n = len(t) - 1
                        ids[i, :n], labels[i, :n] = t[:-1], t[1:]
                        first = x["scored"] - 1  # position whose target is the first reply token
                        mask[i, first:n] = 1
                        pos[i] = first
                        choice_ids[i, :len(x["choices"])] = x["choices"]
                    nll, clp = jax.device_get(fn(params, ids, labels, mask, pos, choice_ids))
                    for i, x in enumerate(part):
                        rec = {"id": x["id"], "n": int(mask[i].sum()), "nll": float(nll[i]) / float(mask[i].sum()),
                               "tokens": len(x["ids"])}
                        if "level" in x:
                            rec.update(level=x["level"], trace_len=x["trace_len"])
                        else:
                            rec["prompt_tokens"] = x["scored"]
                            if x["choices"]:
                                rec["choice_logp"] = [round(float(v), 4) for v in clp[i, :len(x["choices"])]]
                        out.write(json.dumps(rec) + "\n")
                    out.flush()
                    total += sum(len(x["ids"]) for x in part)
                print(f"loops {loops} bucket {length}: {len(group)} items in {time.time() - t1:.0f} s "
                      f"(overall {total / (time.time() - t0):.0f} tok/s)", flush=True)
        print(f"loops {loops}: {len(todo)} scored, {len(done)} cached, {time.time() - t0:.0f} s", flush=True)

    if what == "loops":
        items = [x for x in (enc.loop_item(r) for r in rows) if x]
        print(f"{len(items)} loop items, {sum(len(x['ids']) for x in items) / 1e6:.2f} M tokens", flush=True)
        for loops in [int(a) for a in sys.argv[2:]] or [3, 2, 4, 1]:
            score(items, loops, os.path.join(DATA, f"scores_loops{loops}.jsonl"), ("id",))
    else:
        # all held-out rows and at most THINK_PER_SOURCE rows of each source, in prompt order
        taken = collections.Counter()
        chosen = []
        for r in sorted(rows, key=lambda r: not r["heldout"]):
            if r["trace"] and r["final"] and taken[r["src"]] < THINK_PER_SOURCE:
                taken[r["src"]] += 1
                chosen.append(r)
        items = [x for r in chosen for x in enc.think_items(r)]
        print(f"{len(items)} think items over {len({x['id'] for x in items})} prompts, "
              f"{sum(len(x['ids']) for x in items) / 1e6:.2f} M tokens", flush=True)
        score(items, THINK_LOOPS, os.path.join(DATA, "scores_think.jsonl"), ("id", "level"))
    os._exit(0)


if __name__ == "__main__":
    main()
