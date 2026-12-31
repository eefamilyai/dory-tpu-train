"""Build the router's prompt set (train splits only) -> data/prompts.jsonl.

One row per prompt:
  id, cat, src, group, user (what Dory is asked), router (what the router sees), resp (reference
  reply with thinking off), trace (reference reasoning, "" if none), final (the reply after that
  reasoning), choices / correct (multiple choice only), heldout (1 = never trained on).
Rows that train/honest_eval.contaminated() flags are dropped. Held-out = md5(group) % 10 == 0.

Run fetch.py first. On the TPU VM, from /workspace/speed/router (lib/ = train/{data_v4,honest_eval,chatfmt}.py).
"""
import collections
import json
import os
import random
import re
import sys
import traceback

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(HERE, "lib"), os.path.join(HERE, "..", "train")]

from chatfmt import split_think  # noqa: E402
from data_v4 import hash64, normalise  # noqa: E402
from honest_eval import contaminated  # noqa: E402

SEED = 7
OUT = os.path.join(HERE, "data")
MAX_USER_CHARS = 6000
MAX_RESP_CHARS = 6000    # the scorer cuts the reply again, to tokens
MAX_TRACE_CHARS = 60000
LETTERS = "ABCDE"
_CALC = re.compile(r"<<[^<>]*>>")


def raw(name, seed=SEED):
    """The rows fetch.py saved for one source, in a seeded order."""
    with open(os.path.join(HERE, "raw", f"{name}.jsonl"), encoding="utf-8") as f:
        rows = [json.loads(line) for line in f]
    random.Random(seed).shuffle(rows)
    return rows


def row(cat, src, user, resp, router=None, trace="", final="", group="", choices=None, correct=-1):
    return {"cat": cat, "src": src, "user": (user or "").strip(), "router": (router or user or "").strip(),
            "resp": (resp or "").strip(), "trace": (trace or "").strip(), "final": (final or "").strip(),
            "group": group or "", "choices": choices or [], "correct": correct}


def mcq(cat, src, question, options, correct):
    body = question.strip() + "\n" + "\n".join(f"{LETTERS[i]}. {o}" for i, o in enumerate(options))
    return row(cat, src, body + "\nAnswer with only the letter.", LETTERS[correct], router=body,
               choices=list(LETTERS[:len(options)]), correct=correct, group=question)


# ------------------------------------------------------------------------------ math

def gsm8k():
    for r in raw("gsm8k"):
        sol = _CALC.sub("", r["answer"])
        steps, _, num = sol.partition("####")
        num = num.strip()
        final = f"The answer is {num}."
        yield row("math", "gsm8k", r["question"], f"{steps.strip()}\n\n{final}", trace=steps, final=final,
                  group=r["question"])


def _boxed(solution):
    at = solution.rfind("\\boxed{")
    if at < 0:
        return ""
    depth = 0
    for i in range(at + 6, len(solution)):
        depth += {"{": 1, "}": -1}.get(solution[i], 0)
        if depth == 0:
            return solution[at:i + 1]
    return ""


def math_hendrycks():
    for r in raw("math"):
        box = _boxed(r["solution"])
        if box:
            yield row("math", "math", r["problem"], r["solution"], trace=r["solution"],
                      final=f"The answer is ${box}$.", group=r["problem"])


def gsm8k_zh():
    for r in raw("gsm8k_zh"):
        if r.get("split") != "train" or not r.get("answer_zh") or not r.get("question_zh"):
            continue
        sol = _CALC.sub("", r["answer_zh"])
        steps, _, num = sol.partition("####")
        num = num.strip()
        if not num:
            continue
        final = f"答案是{num}。"
        yield row("math", "gsm8k_zh", r["question_zh"], f"{steps.strip()}\n\n{final}", trace=steps,
                  final=final, group=r["question"])


# ------------------------------------------------------------------------------ logic

def folio():
    for r in raw("folio"):
        label = {"True": "True", "False": "False", "Uncertain": "Unknown"}.get(r["label"])
        if not label:
            continue
        body = (f"Premises:\n{r['premises']}\n\nConclusion: {r['conclusion']}\n"
                "Is the conclusion True, False, or Unknown?")
        yield row("logic", "folio", body + " Answer with one word.", label, router=body,
                  choices=["True", "False", "Unknown"], correct=["True", "False", "Unknown"].index(label),
                  group=r["premises"])


def proofwriter():
    for r in raw("proofwriter"):
        label = r["answer"] if r["answer"] in ("True", "False", "Unknown") else None
        if not label:
            continue
        body = (f"{r['theory']}\n\nStatement: {r['question']}\n"
                "Is the statement True, False, or Unknown?")
        yield row("logic", "proofwriter", body + " Answer with one word.", label, router=body,
                  trace=(r.get("allProofs") or ""), final=label,
                  choices=["True", "False", "Unknown"], correct=["True", "False", "Unknown"].index(label),
                  group=r["theory"])


def knights():
    for r in raw("knights"):
        steps = "\n".join(s for s in [r["cot_head"], *r["cot_repeat_steps"], r["cot_foot"]] if s)
        final = r["solution_text"]
        yield row("logic", "knights", r["quiz"], f"{steps}\n\nAnswer: {final}", trace=steps,
                  final=f"Answer: {final}", group=r["quiz"])


# ------------------------------------------------------------------------------ multiple choice

def _arc(name):
    def gen():
        for r in raw(name):
            labels, texts = r["choices"]["label"], r["choices"]["text"]
            if len(texts) > 5 or r["answerKey"] not in labels:
                continue
            yield mcq("mcq", name, r["question"], texts, labels.index(r["answerKey"]))
    return gen


def mmlu_aux():
    for r in raw("mmlu_aux"):
        d = r["train"]
        if len(d["choices"]) <= 5 and 0 <= d["answer"] < len(d["choices"]):
            yield mcq("mcq", "mmlu_aux", d["question"], d["choices"], d["answer"])


def csqa():
    for r in raw("csqa"):
        labels, texts = r["choices"]["label"], r["choices"]["text"]
        if r["answerKey"] in labels:
            yield mcq("mcq", "csqa", r["question"], texts, labels.index(r["answerKey"]))


# ------------------------------------------------------------------------------ code

def mbpp():
    for r in raw("mbpp"):
        tests = "\n".join(r["test_list"][:3])
        user = f"{r['text']}\nYour code should pass these tests:\n{tests}"
        code = r["code"].replace("\r\n", "\n")
        yield row("code", "mbpp", user, f"```python\n{code}\n```", group=r["text"])


# ------------------------------------------------------------------------------ chat, creative, casual

def writing():
    for r in raw("writing"):
        p = re.sub(r"^\s*\[\s*[A-Za-z]{2}\s*\]\s*", "", r["prompt"]).strip()
        p = p.replace(" ,", ",").replace(" .", ".").replace(" '", "'").replace("`` ", '"').replace(" ''", '"')
        if not p or not r["story"]:
            continue
        lead = ("Write a short story based on this prompt: ", "Story prompt: ", "Can you write a story about this? ",
                "")[hash64(p) % 4]
        yield row("creative", "writingprompts", lead + p, r["story"][:2500], group=p)


def dolly():
    for r in raw("dolly"):
        user = r["instruction"].strip()
        if r["context"]:
            user = f"{user}\n\n{r['context'].strip()}"
        cat = "creative" if r["category"] in ("creative_writing", "brainstorming") else "casual"
        yield row(cat, "dolly", user, r["response"], group=r["instruction"])


def everyday():
    for i, r in enumerate(raw("everyday")):
        msgs = r["messages"]
        users = [k for k, m in enumerate(msgs[:-1]) if m["role"] == "user" and msgs[k + 1]["role"] == "assistant"]
        if not users:
            continue
        # mostly a later, self-contained question; sometimes the greeting itself
        k = users[0] if i % 6 == 0 or len(users) == 1 else users[1 + i % (len(users) - 1)]
        yield row("casual", "everyday", msgs[k]["content"], msgs[k + 1]["content"], group=msgs[k]["content"])


def _chat_row(src, cat, r):
    """A one-turn {messages} row: the reply, and its trace if it has one."""
    msgs = [m for m in r["messages"] if m["role"] in ("user", "assistant") or (m.get("content") or "").strip()]
    if len(msgs) != 2 or msgs[0]["role"] != "user" or msgs[1]["role"] != "assistant":
        return None
    content = msgs[1]["content"] or ""
    if "<think>" in content and "</think>" not in content:
        return None
    trace, answer = split_think(content)
    if not trace and msgs[1].get("reasoning_content"):
        trace = msgs[1]["reasoning_content"].strip()
    if "<think>" in answer or not answer or len(trace) > MAX_TRACE_CHARS:
        return None
    return row(cat, src, msgs[0]["content"], answer, trace=trace, final=answer if trace else "",
               group=msgs[0]["content"])


def _chats(name, cat, traced=False):
    def gen():
        for r in raw(name):
            out = _chat_row(name, cat, r)
            if out and (out["trace"] or not traced):
                yield out
    return gen


def cqia():
    for r in raw("cqia"):
        user = "\n".join(x for x in (r.get("instruction"), r.get("input")) if x)
        yield row("zh_chat", "cqia", user, r.get("output"), group=user)


def zh_distill():
    for r in raw("zh_distill"):
        if r["input"] and r["content"] and r.get("reasoning_content"):
            yield row("zh_chat", "zh_distill", r["input"], r["content"], trace=r["reasoning_content"],
                      final=r["content"], group=r["input"])


# name -> (rows wanted, generator)
SOURCES = {
    "gsm8k": (2000, gsm8k), "math": (1500, math_hendrycks), "gsm8k_zh": (800, gsm8k_zh),
    "folio": (600, folio), "proofwriter": (900, proofwriter), "knights": (900, knights),
    "arc_easy": (700, _arc("arc_easy")), "arc_challenge": (500, _arc("arc_challenge")),
    "mmlu_aux": (1100, mmlu_aux), "csqa": (800, csqa),
    "mbpp": (400, mbpp), "nemo_code": (400, _chats("nemo_code", "code")),
    "nemo_chat_on": (1800, _chats("nemo_chat_on", "chat", traced=True)),
    "nemo_stem": (600, _chats("nemo_stem", "science")),
    "openr1": (400, _chats("openr1", "math", traced=True)),
    "mot_code": (500, _chats("mot_code", "code", traced=True)),
    "mot_science": (600, _chats("mot_science", "science", traced=True)),
    "writing": (600, writing), "dolly": (700, dolly), "everyday": (800, everyday),
    "cqia": (1200, cqia), "zh_distill": (700, zh_distill),
}


def build(name):
    want, gen = SOURCES[name]
    path = os.path.join(OUT, f"{name}.jsonl")
    if os.path.exists(path):
        return name, sum(1 for _ in open(path, encoding="utf-8")), {"cached": 1}
    stats, seen, groups, rows = collections.Counter(), set(), collections.Counter(), []
    try:
        for r in gen():
            stats["read"] += 1
            if not r["user"] or not r["resp"]:
                stats["empty"] += 1
                continue
            if len(r["user"]) > MAX_USER_CHARS:
                stats["long"] += 1
                continue
            key = normalise(r["user"])
            group = normalise(r.pop("group") or r["user"])
            if key in seen or groups[group] >= 2:
                stats["dup"] += 1
                continue
            r["resp"] = r["resp"][:MAX_RESP_CHARS]
            if contaminated("\n".join((r["user"], r["resp"], r["trace"][:MAX_TRACE_CHARS]))):
                stats["contaminated"] += 1
                continue
            seen.add(key)
            groups[group] += 1
            h = hash64(group)
            r.update(id=f"{name}-{len(rows)}", heldout=int(h % 10 == 0), group=f"{h:016x}")
            rows.append(r)
            if len(rows) >= want:
                break
    except Exception:
        traceback.print_exc()
        stats["error"] += 1
    if rows and not stats["error"]:
        with open(path + ".part", "w", encoding="utf-8") as f:
            f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
        os.replace(path + ".part", path)
    return name, len(rows), dict(stats)


def main():
    os.makedirs(OUT, exist_ok=True)
    contaminated("warm up the test-set n-gram cache " * 3)
    for name in sys.argv[1:] or list(SOURCES):
        name, n, stats = build(name)
        print(f"{name:16s} {n:6d} {stats}", flush=True)
    rows = []
    for name in SOURCES:
        path = os.path.join(OUT, f"{name}.jsonl")
        if os.path.exists(path):
            rows += [json.loads(line) for line in open(path, encoding="utf-8")]
    seen, unique = set(), []
    for r in rows:
        key = normalise(r["user"])
        if key not in seen:
            seen.add(key)
            unique.append(r)
    with open(os.path.join(OUT, "prompts.jsonl"), "w", encoding="utf-8") as f:
        f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in unique)
    print(f"prompts.jsonl: {len(unique)} rows, {sum(r['heldout'] for r in unique)} held out, "
          f"{sum(bool(r['trace']) for r in unique)} with a trace", flush=True)
    os._exit(0)


if __name__ == "__main__":
    main()
