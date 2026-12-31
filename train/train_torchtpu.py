"""Continue training Dory 2.0, updating the model's own weights.

Data format (DORY_MIX):
  v1 / v2  every source as plain text, loss on every token. This eroded the released model's chat
           answer format on 2026-12-30 (docs/LESSONS.md 16-17). Kept for comparison only.
  v3       dialogue and question/answer sources go through the tokenizer's chat template, loss on
           the assistant tokens only; reasoning traces become the template's thinking part. Raw text
           sources (web, wiki, books, code, ...) stay plain text with loss on every token.

Benchmark and tuning switches (all off by default; added 2026-12-30, see docs/RESEARCH.md 3.3c):
  DORY_BENCH_STEPS=N   stop after N steps and never save (scripts/bench_run.sh); records carry "wall"
  DORY_BENCH_LOOPS=L   fix the loop count (1-4) so runs compare step for step
  DORY_BENCH_GROUP=G   train only layer group G ("rot" or unset = rotate as in training)
  DORY_GC=N            automatic Python GC off, collect every N steps on every rank (TorchTitan's
                       gc_freq). Measured: no change at BATCH=2 (the chips are 98% busy).

A T4 cannot hold gradients and optimizer state for all 4B parameters, so the
decoder layers are trained a group at a time, cycling through all of them.
Embeddings and lm_head stay frozen.

Run with torchrun on TorchTPU (one process per TPU chip):
    eval $(python3 -m torch.tpu.distributed | sed 's/^/export /')
    torchrun --nproc_per_node=$WORLD_SIZE train_torchtpu.py --model /workspace/merged --out /workspace/out --hours 20
"""
import argparse
import gc
import glob
import hashlib
import json
import math
import os
import random
import sys
import time
import zlib
from datetime import timedelta

# TorchTPU: each torchrun process must be bound to its own TPU device node
# ("Failed to acquire a TPU device node ... already opened by another process"):
# set TPU_VISIBLE_DEVICES to this rank's local rank before torch_tpu is imported.
if "LOCAL_RANK" in os.environ:
    os.environ["TPU_VISIBLE_DEVICES"] = os.environ["LOCAL_RANK"]

import torch
import torch.distributed as dist
import torch.distributed._functional_collectives as funcol
import torch.nn.functional as F
from datasets import interleave_datasets, load_dataset
from transformers import PreTrainedTokenizerFast

import dory2_torchtpu as dory2

# name, share of training blocks. All raw text, no chat template.
# Focus: math, science, logic and reasoning (a small code-reasoning share keeps coding alive).
MIX = [("math", 0.14), ("math_reason", 0.11), ("reason_math", 0.11),
       ("science", 0.12), ("logic", 0.07), ("reason_code", 0.06),
       ("web", 0.14), ("wiki", 0.08), ("code", 0.09), ("chat", 0.08)]
# Claude 2026-12-30, user decision: a more varied mix against forgetting (DORY_MIX=v2).
# Math/reasoning 49% -> 33%; adds Chinese (17%), books, empathy/support dialogue, teaching.
MIX_V2 = [("math", 0.08), ("math_reason", 0.06), ("reason_math", 0.06),
          ("science", 0.07), ("logic", 0.07), ("reason_code", 0.06),
          ("web", 0.11), ("wiki", 0.05), ("code", 0.09), ("chat", 0.05),
          ("zh_web", 0.07), ("zh_wiki", 0.03), ("zh_lit", 0.04), ("zh_chat", 0.03),
          ("books", 0.04), ("eq", 0.04), ("teach", 0.05)]
# DORY_MIX=v3 (2026-12-30): v2's sources plus NVIDIA's post-training data for this model family,
# ~58% in chat format (CHAT_SOURCES, assistant-only loss), ~42% raw text.
MIX_V3 = [("nemo_chat", 0.10), ("math_reason", 0.06), ("reason_math", 0.06), ("science", 0.07),
          ("logic", 0.05), ("reason_code", 0.06), ("chat", 0.05), ("zh_chat", 0.04), ("eq", 0.04),
          ("math", 0.06), ("web", 0.09), ("wiki", 0.04), ("code", 0.07), ("zh_web", 0.06),
          ("zh_wiki", 0.03), ("zh_lit", 0.03), ("books", 0.04), ("teach", 0.05)]
CHAT_SOURCES = {"nemo_chat", "math_reason", "reason_math", "science", "logic", "reason_code",
                "chat", "zh_chat", "eq"}
if os.environ.get("DORY_MIX") == "v2":
    MIX = MIX_V2
if os.environ.get("DORY_MIX") == "v3":
    MIX = MIX_V3
# DORY_DROP=a,b: leave these sources out and rescale the others (same on every rank).
_DROP = {x for x in os.environ.get("DORY_DROP", "").split(",") if x}
if _DROP:
    MIX = [(n, s) for n, s in MIX if n not in _DROP]
    MIX = [(n, s / sum(x for _, x in MIX)) for n, s in MIX]
CHAT_FORMAT = os.environ.get("DORY_MIX") == "v3"
GATED_SOURCES = {"nemo_chat"}  # need the owner's acceptance on Hugging Face and HF_TOKEN
assert abs(sum(s for _, s in MIX) - 1) < 1e-9, sum(s for _, s in MIX)
# DORY_FRESH_DATA=1: each relaunch starts every source at a random shard (and a random
# offset for single-file sources) instead of re-reading the head of the stream. Rows of the
# held-out head (the first `skip` rows) are excluded by content hash, cached on disk.
FRESH_DATA = os.environ.get("DORY_FRESH_DATA") == "1"
BENCH_LOOPS = int(os.environ.get("DORY_BENCH_LOOPS", "0"))
BENCH_GROUP = os.environ.get("DORY_BENCH_GROUP")
BENCH_GROUP = None if BENCH_GROUP in (None, "", "rot") else BENCH_GROUP
BENCH_STEPS = int(os.environ.get("DORY_BENCH_STEPS", "0"))
HELDOUT_CACHE = os.environ.get("DORY_HELDOUT_CACHE", "/workspace/out/heldout_keys")
# DORY_DISTILL=1 (2026-12-31, the owner's idea; docs/RL_PLAN.md phase 2): loop self-distillation.
# Each micro-batch runs the live weights at TEACHER_LOOPS under no_grad (the teacher), then the
# student pass at fewer loops, drawn from DORY_DISTILL_STUDENT ("loops:probability,...", the same
# on every rank). Loss = CE + W * T^2 * KL(teacher || student), both on the scored tokens and
# computed per 256-token chunk like the CE. "loss" in the log stays the CE; "kl" is logged beside it.
# Steps drawn at TEACHER_LOOPS or more are plain CE steps (no teacher pass): they keep training the
# 4-loop path itself, which would otherwise only serve as the teacher and could drift (DeepSeek's review).
DISTILL = os.environ.get("DORY_DISTILL") == "1"
DISTILL_W = float(os.environ.get("DORY_DISTILL_W", "0.5"))
DISTILL_T = float(os.environ.get("DORY_DISTILL_T", "1.0"))
DISTILL_TEACHER_LOOPS = int(os.environ.get("DORY_DISTILL_TEACHER_LOOPS", "4"))
DISTILL_STUDENT = [(int(a), float(b)) for a, b in (x.split(":") for x in os.environ.get(
    "DORY_DISTILL_STUDENT", "1:0.35,2:0.35,3:0.15,4:0.15").split(","))]


def note(rank, msg):
    if rank == 0:
        print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def load_tokenizer(model_dir):
    """Read the tokenizer files directly: AutoTokenizer would parse config.json,
    which transformers rejects for the unknown dory2 layer types."""
    with open(f"{model_dir}/tokenizer_config.json", encoding="utf-8") as f:
        settings = json.load(f)
    tok = PreTrainedTokenizerFast(tokenizer_file=f"{model_dir}/tokenizer.json",
                                  eos_token=settings["eos_token"],
                                  pad_token=settings.get("pad_token") or settings["eos_token"])
    with open(f"{model_dir}/chat_template.jinja", encoding="utf-8") as f:
        tok.chat_template = f.read()
    return tok


# ------------------------------------------------------------------------- data

LOCAL_DATA = os.environ.get("DORY_LOCAL_DATA", "")


def _local(kind, pattern):
    return load_dataset(kind, data_files=pattern, split="train", streaming=True)


def _map_text(ds, fn):
    return ds.map(fn, remove_columns=list(ds.column_names))


def local_stream(name):
    """Stream one MIX source from files already downloaded under $DORY_LOCAL_DATA/<name>/."""
    d = os.path.join(LOCAL_DATA, name)
    if name == "reason_math":
        a = _map_text(_local("parquet", f"{d}/openr1/*.parquet"), openr1_text)
        b = _map_text(_local("parquet", f"{d}/prism/*.parquet"), prism_text)
        return interleave_datasets([a, b], seed=0, stopping_strategy="all_exhausted")
    if name == "logic":
        parts = []
        for cfg in ("proofwriter", "folio", "rulebert", "logicNLI", "logiQA"):
            parts.append(_map_text(_local("json", f"{d}/logi_glue_{cfg}.jsonl"), logi_glue_text))
        parts.append(_map_text(_local("parquet", f"{d}/proofwriter/*.parquet"), proofwriter_text))
        parts.append(_map_text(_local("json", f"{d}/pool.jsonl"), logical_pool_text))
        ds = _local("json", f"{d}/krynex/*.jsonl")
        ds = ds.filter(lambda row: row.get("subcategory") == "logic")
        parts.append(_map_text(ds, krynex_text))
        return interleave_datasets(parts, seed=0, stopping_strategy="all_exhausted")
    if name == "reason_code":
        return _local("parquet", f"{d}/*.parquet")
    raise ValueError(f"no local layout for {name}")


def stream(name):
    if CHAT_FORMAT and name in CHAT_SOURCES:
        return chat_stream(name)
    if LOCAL_DATA and os.path.isdir(os.path.join(LOCAL_DATA, name)):
        return local_stream(name)
    if name == "math":
        return load_dataset("HuggingFaceTB/finemath", "finemath-4plus", split="train", streaming=True)
    if name == "math_reason":  # NVIDIA OpenMathReasoning, R1 chain-of-thought solutions
        ds = load_dataset("nvidia/OpenMathReasoning", "default", split="cot", streaming=True)
        return ds.map(omr_text, remove_columns=ds.column_names)
    if name == "reason_math":
        return interleave_datasets([
            load_dataset("open-r1/OpenR1-Math-220k", "default", split="train", streaming=True)
            .map(openr1_text, remove_columns=OPENR1_COLUMNS),
            load_dataset("nvidia/Nemotron-PrismMath", split="train", streaming=True)
            .map(prism_text, remove_columns=["id", "problem", "solution"]),
        ], seed=0, stopping_strategy="all_exhausted")
    if name == "science":  # NVIDIA OpenScience, science multiple-choice with R1 reasoning traces
        ds = load_dataset("nvidia/OpenScience", "OS-Q3-235B-4", split="train", streaming=True)
        return ds.map(science_text, remove_columns=ds.column_names)
    if name == "logic":
        return logic_stream()
    if name == "web":
        return load_dataset("HuggingFaceFW/fineweb-edu", name="sample-10BT", split="train", streaming=True)
    if name == "wiki":
        ds = load_dataset("wikimedia/wikipedia", "20231101.en", split="train", streaming=True)
        return ds.map(lambda row: {"text": f"{row['title']}\n\n{row['text']}"}, remove_columns=list(ds.column_names))
    if name == "code":
        ds = load_dataset("codeparrot/codeparrot-clean", split="train", streaming=True)
        return ds.map(lambda row: {"text": row.get("content", "")}, remove_columns=list(ds.column_names))
    if name == "chat":
        ds = load_dataset("HuggingFaceH4/ultrachat_200k", split="train_sft", streaming=True)
        return ds.map(chat_text, remove_columns=list(ds.column_names))
    if name in NEW_SOURCES:
        return NEW_SOURCES[name]()
    return load_dataset("nvidia/OpenCodeReasoning", "split_0", split="split_0", streaming=True)


# ---------------------------------------------------- MIX_V2 sources (Claude)

def _hf(*args, **kw):
    return load_dataset(*args, streaming=True, **kw)


def _mix(parts):
    return interleave_datasets(parts, seed=0, stopping_strategy="all_exhausted")


def _text_only(ds, fn=lambda r: {"text": r.get("text") or ""}):
    return ds.map(fn, remove_columns=list(ds.column_names))


def book_text(row):
    """Project Gutenberg book: drop the licence header/trailer, keep one 60k-character
    window so a single book does not fill hundreds of consecutive blocks."""
    t = row.get("text") or ""
    a = t.find("*** START OF")
    t = t[t.find("\n", a) + 1:] if a >= 0 else t[1500:]
    for marker in ("*** END OF", "End of the Project Gutenberg", "End of Project Gutenberg"):
        b = t.find(marker)
        if b > 0:
            t = t[:b]
            break
    start = zlib.crc32(str(row.get("id", "")).encode()) % (len(t) - 60000) if len(t) > 60000 else 0
    return {"text": t[start:start + 60000].strip()}


def esconv_text(row):
    try:
        d = json.loads(row.get("text") or "{}")
    except ValueError:
        return {"text": ""}
    lines = [f"Situation: {d.get('situation', '')}"] if d.get("situation") else []
    for turn in d.get("dialog", []):
        who = "user" if turn.get("speaker") in ("seeker", "usr", "user") else "assistant"
        said = (turn.get("content") or turn.get("text") or "").strip()
        if said:
            lines.append(f"{who}: {said}")
    return {"text": "\n\n".join(lines)}


def ed_text(row):
    msgs = row.get("conversations") or []
    return {"text": "\n\n".join(f"{m.get('role', '')}: {m.get('content', '')}" for m in msgs if m.get("content"))}


def prosocial_text(row):
    return {"text": f"user: {row.get('context', '')}\n\nassistant: {row.get('response', '')}"}


def cqia_text(row):
    q = "\n".join(x for x in (row.get("instruction"), row.get("input")) if x)
    return {"text": f"user: {q}\n\nassistant: {row.get('output', '')}" if q and row.get("output") else ""}


CQIA_CONFIGS = ("zhihu", "ruozhiba", "human_value", "wikihow", "xhs")
NEW_SOURCES = {
    "zh_web": lambda: _text_only(_hf("opencsg/Fineweb-Edu-Chinese-V2.1", split="train")),
    "zh_wiki": lambda: _text_only(_hf("wikimedia/wikipedia", "20231101.zh", split="train"),
                                  lambda r: {"text": f"{r['title']}\n\n{r['text']}"}),
    "zh_lit": lambda: _mix([_text_only(_hf("nhatnguyet/sach-co", split="train")),
                            _text_only(_hf("hugfaceguy0001/ClassicChineseTexts", split="train")),
                            _text_only(_hf("manu/project_gutenberg", split="zh"), book_text)]),
    "zh_chat": lambda: _mix([_text_only(_hf("m-a-p/COIG-CQIA", c, split="train"), cqia_text) for c in CQIA_CONFIGS]),
    "books": lambda: _text_only(_hf("manu/project_gutenberg", split="en"), book_text),
    "eq": lambda: _mix([_text_only(_hf("thu-coai/esconv", split="train"), esconv_text),
                        _text_only(_hf("Estwld/empathetic_dialogues_llm", split="train"), ed_text),
                        _text_only(_hf("allenai/prosocial-dialog", split="train"), prosocial_text)]),
    "teach": lambda: _mix([_text_only(_hf("HuggingFaceTB/cosmopedia", c, split="train")) for c in
                           ("khanacademy", "openstax", "stories")]),
}


# ------------------------------------------- DORY_MIX=v3: chat-format sources
# Each chat mapper returns {"text": json of {"messages": [...], "think": bool}}; render_chat()
# applies the tokenizer's chat template and masks everything but the assistant replies.

def split_think(text):
    """'<think>trace</think>answer' -> (trace, answer). No tags -> ('', text)."""
    text = (text or "").strip()
    if "</think>" in text:
        head, tail = text.split("</think>", 1)
        return head.replace("<think>", "").strip(), tail.strip()
    return "", text


def _conv(messages, think=False):
    return {"text": json.dumps({"messages": messages, "think": think}, ensure_ascii=False)}


def qa_chat(question, answer, reasoning=None):
    """One user question and one assistant answer; a <think> trace in the answer becomes the
    template's reasoning part. Empty text (skipped) if either side is missing."""
    question = (question or "").strip()
    if reasoning is None:
        reasoning, answer = split_think(answer)
    answer = (answer or "").strip()
    if not question or not answer:
        return {"text": ""}
    msg = {"role": "assistant", "content": answer}
    if reasoning:
        msg["reasoning_content"] = reasoning.strip()
    return _conv([{"role": "user", "content": question}, msg], think=bool(reasoning))


def turns_chat(turns, first_context=""):
    """[(role, text), ...] -> alternating user/assistant messages (same-role runs merged)."""
    msgs = []
    for role, said in turns:
        said = (said or "").strip()
        if not said or role not in ("user", "assistant"):
            continue
        if msgs and msgs[-1]["role"] == role:
            msgs[-1]["content"] += "\n\n" + said
        else:
            msgs.append({"role": role, "content": said})
    while msgs and msgs[0]["role"] != "user":
        msgs.pop(0)
    if first_context and msgs:
        msgs[0]["content"] = f"{first_context}\n\n{msgs[0]['content']}"
    if not any(m["role"] == "assistant" for m in msgs):
        return {"text": ""}
    return _conv(msgs)


_THINK_SWITCHES = ("detailed thinking on", "detailed thinking off", "/think", "/no_think", "")


def messages_chat(row):
    """Rows with a `messages` list (ultrachat, Nemotron post-training data). A system message that
    only switches thinking on/off is dropped: the template's enable_thinking does that."""
    msgs, think = [], False
    reasoning_field = (row.get("reasoning") or "").strip()
    for m in row.get("messages") or []:
        role, content = m.get("role"), m.get("content") or ""
        if role == "system":
            if content.strip().lower() in _THINK_SWITCHES:
                continue
            msgs.append({"role": "system", "content": content.strip()})
        elif role == "assistant":
            trace, answer = split_think(content)
            msg = {"role": "assistant", "content": answer}
            if trace:
                msg["reasoning_content"] = trace
                think = True
            msgs.append(msg)
        elif role == "user":
            msgs.append({"role": "user", "content": content.strip()})
    # Nemotron rows mark reasoning with "on"/"off"; a longer value would be the trace itself
    if reasoning_field.lower() not in ("on", "off", "") and msgs and msgs[-1]["role"] == "assistant" \
            and "reasoning_content" not in msgs[-1]:
        msgs[-1]["reasoning_content"] = reasoning_field
        think = True
    if not any(m["role"] == "assistant" and m["content"] for m in msgs):
        return {"text": ""}
    return _conv(msgs, think)


def esconv_chat(row):
    try:
        d = json.loads(row.get("text") or "{}")
    except ValueError:
        return {"text": ""}
    turns = [("user" if t.get("speaker") in ("seeker", "usr", "user") else "assistant",
              t.get("content") or t.get("text")) for t in d.get("dialog", [])]
    situation = d.get("situation")
    return turns_chat(turns, f"(My situation: {situation})" if situation else "")


def proofwriter_chat(row):
    proof = (row.get("allProofs") or "").strip()
    answer = f"{proof}\n\nAnswer: {row['answer']}" if proof else f"Answer: {row['answer']}"
    return qa_chat(f"{row['theory']}\n\nQuestion: {row['question']}", answer, reasoning="")


def logi_glue_chat(row):
    question = (row.get("input") or f"Context: {row.get('context', '')}\nQuestion: {row.get('question', '')}")
    proof = (row.get("proof") or "").strip()
    answer = row.get("answer_text", "")
    return qa_chat(question, f"{proof}\n\nAnswer: {answer}" if proof else f"Answer: {answer}", reasoning="")


def logical_pool_chat(row):
    if "premises" in row:
        return qa_chat(f"{row['premises']}\n\nConclusion: {row['conclusion']}\n"
                       "Does the conclusion follow from the premises?", f"{row['answer']}", reasoning="")
    return qa_chat(f"{row['context']}\n\nQuestion: {row['question']}", f"{row['label']}", reasoning="")


def code_chat(row):
    answer = row.get("output") or ""
    if row.get("solution") and row["solution"] not in answer:
        answer = f"{answer}\n\n{row['solution']}"
    return qa_chat(row.get("input"), answer)


NEMO_SPLITS = ("chat", "math", "code", "stem")  # English splits of Nemotron-Post-Training-Dataset-v2


def chat_stream(name):
    """v3 streams for CHAT_SOURCES: same datasets as v2 (and the local copies, if any), mapped to
    chat messages instead of plain text."""
    local = os.path.join(LOCAL_DATA, name) if LOCAL_DATA else ""
    local = local if local and os.path.isdir(local) else ""
    m = _map_text
    if name == "nemo_chat":  # gated on Hugging Face: accept its terms and set HF_TOKEN on the VM
        return _mix([m(_hf("nvidia/Nemotron-Post-Training-Dataset-v2", split=sp), messages_chat)
                     for sp in NEMO_SPLITS])
    if name == "math_reason":
        return m(_hf("nvidia/OpenMathReasoning", "default", split="cot"),
                 lambda r: qa_chat(r["problem"], r["generated_solution"]))
    if name == "reason_math":
        a = (_local("parquet", f"{local}/openr1/*.parquet") if local
             else _hf("open-r1/OpenR1-Math-220k", "default", split="train"))
        b = (_local("parquet", f"{local}/prism/*.parquet") if local
             else _hf("nvidia/Nemotron-PrismMath", split="train"))
        # the hub streams need explicit columns, as in stream() above
        a = a.map(messages_chat, remove_columns=list(a.column_names) if local else OPENR1_COLUMNS)
        b = b.map(lambda r: qa_chat(r["problem"], r["solution"]),
                  remove_columns=list(b.column_names) if local else ["id", "problem", "solution"])
        return _mix([a, b])
    if name == "science":
        return m(_hf("nvidia/OpenScience", "OS-Q3-235B-4", split="train"),
                 lambda r: qa_chat(r["input"], r["output"]))
    if name == "logic":
        parts = []
        for cfg in ("proofwriter", "folio", "rulebert", "logicNLI", "logiQA"):
            ds = (_local("json", f"{local}/logi_glue_{cfg}.jsonl") if local
                  else _hf("logicreasoning/logi_glue", cfg, split="train"))
            parts.append(m(ds, logi_glue_chat))
        ds = _local("parquet", f"{local}/proofwriter/*.parquet") if local else _hf("tasksource/proofwriter", split="train")
        parts.append(m(ds, proofwriter_chat))
        ds = (_local("json", f"{local}/pool.jsonl") if local
              else _hf("Emulated-Inc/logical-reasoning-training-pool", split="train"))
        parts.append(m(ds, logical_pool_chat))
        ds = (_local("json", f"{local}/krynex/*.jsonl") if local
              else _hf("KrynexLabs/KrynexAI-Math-Logic-Reasoning-55k", split="train"))
        ds = ds.filter(lambda row: row.get("subcategory") == "logic")
        parts.append(m(ds, lambda r: qa_chat(r["problem"], f"Answer: {r['answer']}", reasoning=r.get("reasoning") or "")))
        return _mix(parts)
    if name == "reason_code":
        ds = (_local("parquet", f"{local}/*.parquet") if local
              else _hf("nvidia/OpenCodeReasoning", "split_0", split="split_0"))
        return m(ds, code_chat)
    if name == "chat":
        return m(_hf("HuggingFaceH4/ultrachat_200k", split="train_sft"), messages_chat)
    if name == "zh_chat":
        def cqia(r):
            q = "\n".join(x for x in (r.get("instruction"), r.get("input")) if x)
            return qa_chat(q, r.get("output"), reasoning="")
        return _mix([m(_hf("m-a-p/COIG-CQIA", c, split="train"), cqia) for c in CQIA_CONFIGS])
    if name == "eq":
        return _mix([
            m(_hf("thu-coai/esconv", split="train"), esconv_chat),
            m(_hf("Estwld/empathetic_dialogues_llm", split="train"),
              lambda r: turns_chat([(x.get("role"), x.get("content")) for x in r.get("conversations") or []])),
            m(_hf("allenai/prosocial-dialog", split="train"),
              lambda r: qa_chat(r.get("context"), r.get("response"), reasoning="")),
        ])
    raise ValueError(f"no chat stream for {name}")


def render_chat(text, tok):
    """Chat template over the messages; mask = 1 on each assistant reply (its end-of-turn token
    included), 0 on the system/user turns and template scaffolding. A turn whose rendering is not
    a prefix of the full conversation (e.g. earlier thinking that the template drops) is masked."""
    if not text:
        return None
    d = json.loads(text)
    msgs, kw = d["messages"], {"tokenize": False, "enable_thinking": bool(d.get("think"))}
    full = tok.apply_chat_template(msgs, **kw)
    spans = []
    for k, msg in enumerate(msgs):
        if msg["role"] != "assistant" or k == 0:
            continue
        before = tok.apply_chat_template(msgs[:k], add_generation_prompt=True, **kw)
        upto = tok.apply_chat_template(msgs[:k + 1], **kw)
        if full.startswith(upto) and upto.startswith(before) and len(upto) > len(before):
            spans.append((len(before), len(upto)))
    if not spans:
        return None
    enc = tok(full, add_special_tokens=False, return_offsets_mapping=True)
    mask = [int(any(a <= start < b for a, b in spans)) for start, _ in enc["offset_mapping"]]
    if not any(mask):
        return None
    return enc["input_ids"] + [tok.eos_token_id], mask + [0]


def row_key(row):
    return hashlib.md5(repr(sorted((k, str(v)[:300]) for k, v in row.items())).encode()).hexdigest()


def heldout_keys(name, n):
    """Content hashes of the first n rows of a source (the held-out head), cached on disk."""
    path = os.path.join(HELDOUT_CACHE, f"{name}.json")
    try:
        with open(path, encoding="utf-8") as f:
            return set(json.load(f))
    except (OSError, ValueError):
        pass
    keys = []
    for i, row in enumerate(stream(name)):
        if i >= n:
            break
        keys.append(row_key(row))
    os.makedirs(HELDOUT_CACHE, exist_ok=True)
    tmp = f"{path}.{os.getpid()}"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(keys, f)
    os.replace(tmp, path)
    return set(keys)


OPENR1_COLUMNS = ["problem", "solution", "answer", "problem_type", "question_type", "source", "uuid",
                  "is_reasoning_complete", "generations", "correctness_math_verify",
                  "correctness_llama", "finish_reasons", "correctness_count", "messages"]


def openr1_text(row):
    messages = row.get("messages") or []
    if len(messages) < 2 or not all(m.get("content") for m in messages[:2]):
        return {"text": ""}
    return {"text": f"{messages[0]['content']}\n\n{messages[1]['content']}"}


def prism_text(row):
    return {"text": f"{row['problem']}\n\n{row['solution']}"}


def omr_text(row):
    return {"text": f"{row['problem']}\n\n{row['generated_solution']}"}


def science_text(row):
    return {"text": f"{row['input']}\n\n{row['output']}"}


def chat_text(row):
    msgs = row.get("messages") or []
    return {"text": "\n\n".join(f"{m.get('role','')}: {m.get('content','')}" for m in msgs if m.get("content"))}


def proofwriter_text(row):
    text = f"{row['theory']}\n\nQuestion: {row['question']}\nAnswer: {row['answer']}"
    if row.get("allProofs"):
        text += f"\n\nProof:\n{row['allProofs']}"
    return {"text": text}


def logi_glue_text(row):
    question = (row.get("input") or f"Context: {row.get('context', '')}\nQuestion: {row.get('question', '')}")
    text = f"{question.strip()}\nAnswer: {row.get('answer_text', '')}"
    proof = (row.get("proof") or "").strip()
    if proof:
        text += f"\n\nProof:\n{proof}"
    return {"text": text}


def logical_pool_text(row):
    if "premises" in row:  # Emulated-Inc pool.jsonl (entailment)
        return {"text": f"{row['premises']}\n\nConclusion: {row['conclusion']}\nAnswer: {row['answer']}"}
    return {"text": f"{row['context']}\n\nQuestion: {row['question']}\nAnswer: {row['label']}"}


def krynex_text(row):
    return {"text": f"{row['problem']}\n\n{row['reasoning']}\n\nAnswer: {row['answer']}"}


def logic_stream():
    """Deductive logic: ProofWriter, LogiGlue (ProofWriter/FOLIO/RuleBERT/logicNLI/LogiQA),
    the logical-reasoning entailment pool, and the logic slice of KrynexAI."""
    parts = []
    for config in ("proofwriter", "folio", "rulebert", "logicNLI", "logiQA"):
        ds = load_dataset("logicreasoning/logi_glue", config, split="train", streaming=True)
        parts.append(ds.map(logi_glue_text, remove_columns=ds.column_names))
    ds = load_dataset("tasksource/proofwriter", split="train", streaming=True)
    parts.append(ds.map(proofwriter_text, remove_columns=ds.column_names))
    ds = load_dataset("Emulated-Inc/logical-reasoning-training-pool", split="train", streaming=True)
    parts.append(ds.map(logical_pool_text, remove_columns=ds.column_names))
    ds = load_dataset("KrynexLabs/KrynexAI-Math-Logic-Reasoning-55k", split="train", streaming=True)
    ds = ds.filter(lambda row: row.get("subcategory") == "logic")
    parts.append(ds.map(krynex_text, remove_columns=ds.column_names))
    return interleave_datasets(parts, seed=0, stopping_strategy="all_exhausted")


def render(name, row, tok):
    """One training document as (token ids ending in EOS, loss mask), or None to skip.
    The mask is 1 where the token is trained on: every token for plain text, the assistant
    tokens for chat-format sources (DORY_MIX=v3)."""
    if CHAT_FORMAT and name in CHAT_SOURCES:
        out = render_chat(row.get("text"), tok)
        if out and len(out[0]) > 6144:  # a reasoning trace cut off before its conclusion
            return None
        return out
    if name == "reason_code":
        answer = row.get("output") or ""
        if row.get("solution") and row["solution"] not in answer:
            answer = f"{answer}\n\n{row['solution']}"
        text = f"{row['input']}\n\n{answer}" if row.get("input") and answer.strip() else None
    else:
        text = row.get("text")
    if not text:
        return None
    ids = tok(text, add_special_tokens=False)["input_ids"] + [tok.eos_token_id]
    # A reasoning trace cut off before its conclusion teaches the wrong thing.
    if name in ("reason_math", "reason_code", "math_reason", "science", "logic") and len(ids) > 6144:
        return None
    return ids, [1] * len(ids)


class Blocks:
    """Endless fixed-length token blocks from one source; this rank's share only."""

    def __init__(self, name, tok, length, rank, world, skip, seed):
        self.name, self.tok, self.length = name, tok, length
        self.rank, self.world, self.skip, self.seed = rank, world, skip, seed
        self.buffer, self.mbuf = [], []
        self.rows = self._rows()

    def _rows(self):
        epoch = 0
        while True:
            try:
                # skip the held-out head of the stream BEFORE shuffling, or those
                # rows could be drawn into training
                if FRESH_DATA:
                    # shuffle BEFORE skipping so the shard order is shuffled too (datasets
                    # keeps shard order fixed when shuffle follows skip); drop held-out rows
                    held = heldout_keys(self.name, self.skip)
                    base = stream(self.name)
                    data = base.shuffle(seed=self.seed + epoch, buffer_size=1000)
                    # plus a seeded random offset: two relaunches that happen to open the same
                    # first shard would otherwise share part of their first ~1000 rows
                    few = getattr(base, "n_shards", 2) <= 2
                    data = data.skip(random.Random(self.seed + epoch).randrange(20000 if few else 3000))
                    for i, row in enumerate(data):
                        if i % self.world == self.rank and row_key(row) not in held:
                            yield row
                else:
                    data = stream(self.name).skip(self.skip).shuffle(seed=self.seed + epoch,
                                                                     buffer_size=1000)
                    for i, row in enumerate(data):
                        if i % self.world == self.rank:
                            yield row
                epoch += 1
            except Exception as error:  # a dropped connection must not end an 11 h run
                print(f"rank {self.rank}: {self.name} stream error {error!r}; reopening", flush=True)
                epoch += 1
                time.sleep(20)

    def next(self):
        """(block of token ids, its loss mask), both self.length long."""
        skipped = 0
        while len(self.buffer) < self.length:
            out = render(self.name, next(self.rows), self.tok)
            if out:
                self.buffer.extend(out[0])
                self.mbuf.extend(out[1])
                skipped = 0
            else:
                skipped += 1
                if skipped > 5000:  # e.g. a chat template that never matches: fail, don't hang
                    raise RuntimeError(f"source {self.name}: 5000 rows in a row rendered to nothing")
        block, self.buffer = self.buffer[:self.length], self.buffer[self.length:]
        mask, self.mbuf = self.mbuf[:self.length], self.mbuf[self.length:]
        return block, mask


def heldout_blocks(tok, length, per_source):
    """Fixed blocks from the head of each stream; training skips these rows."""
    out = {}
    for name, _ in MIX:
        buffer, mbuf, blocks = [], [], []
        for i, row in enumerate(stream(name)):
            r = render(name, row, tok) if i < 500 else None  # not `out`: that is the result dict
            if r:
                buffer.extend(r[0])
                mbuf.extend(r[1])
            while len(buffer) >= length and len(blocks) < per_source:
                blocks.append((buffer[:length], mbuf[:length]))
                buffer, mbuf = buffer[length:], mbuf[length:]
            if len(blocks) >= per_source or i >= 500:
                break
        out[name] = blocks
    return out


def multiple_choice(tok, limit):
    letters = "ABCDE"

    def item(question, options, answer):
        text = question + "\n" + "\n".join(f"{l}. {o}" for l, o in zip(letters, options))
        prompt = tok.apply_chat_template(
            [{"role": "user", "content": text + "\nAnswer with only the letter."}],
            tokenize=False, add_generation_prompt=True, enable_thinking=False)
        choices = [tok(l, add_special_tokens=False)["input_ids"][0] for l in letters[:len(options)]]
        return tok(prompt, add_special_tokens=False)["input_ids"], choices, answer

    arc = load_dataset("allenai/ai2_arc", "ARC-Challenge", split="test").shuffle(seed=0)
    mmlu = load_dataset("cais/mmlu", "all", split="test").shuffle(seed=0)
    sets = {"arc_challenge": [], "mmlu": []}
    for row in arc.select(range(min(limit, len(arc)))):
        labels = row["choices"]["label"]
        sets["arc_challenge"].append(item(row["question"], row["choices"]["text"],
                                          labels.index(row["answerKey"])))
    for row in mmlu.select(range(limit)):
        sets["mmlu"].append(item(row["question"], row["choices"], int(row["answer"])))
    return sets


# ------------------------------------------------------------------- evaluation

@torch.no_grad()
def evaluate(model, heldout, choice_sets, device, rank, world):
    result = {}
    for name, blocks in heldout.items():
        acc = torch.zeros(2, device=device)
        for block, mask in blocks[rank::world]:
            ids = torch.tensor([block], device=device)
            keep = torch.tensor(mask[1:], device=device).bool()
            targets = torch.where(keep, ids[0, 1:], torch.full_like(ids[0, 1:], -100))
            hidden = model(ids, loops=2)
            logits = model.logits(hidden[:, :-1]).float()
            acc[0] += F.cross_entropy(logits[0], targets, ignore_index=-100, reduction="sum")
            acc[1] += keep.sum()
        dist.all_reduce(acc)
        result[f"loss_{name}"] = round((acc[0] / acc[1]).item(), 4)
    for name, items in choice_sets.items():
        acc = torch.zeros(2, device=device)
        L = max(len(it[0]) for it in items)
        for ids, choices, answer in items[rank::world]:
            n = len(ids)
            ids = list(ids) + [11] * (L - n)  # right-pad to one shape (causal -> logits at n-1 unchanged)
            hidden = model(torch.tensor([ids], device=device), loops=2)
            logits = model.logits(hidden[:, n - 1])[0]
            acc[0] += float(int(logits[choices].argmax()) == answer)
            acc[1] += 1
        dist.all_reduce(acc)
        result[f"acc_{name}"] = round((acc[0] / acc[1]).item(), 4)
    return result


# --------------------------------------------------------------- layer groups

def layer_groups(model, budget):
    """Consecutive decoder layers, at most `budget` parameters per group, output side first."""
    groups, current, size = [], [], 0
    for i in reversed(range(len(model.model.layers))):
        n = sum(p.numel() for p in model.model.layers[i].parameters())
        if current and size + n > budget:
            groups.append(current)
            current, size = [], 0
        current.append(i)
        size += n
    return groups + [current]


def layer_params(model, layers):
    return [p for i in layers for p in model.model.layers[i].parameters()]


def set_trainable(params, on, storage_dtype):
    """Trainable weights are held in fp32 so small updates are not lost."""
    for p in params:
        p.grad = None
        p.data = p.data.float() if on else p.data.to(storage_dtype)
        p.requires_grad_(on)


def layer_weights(model):
    return {f"model.layers.{n}": p.detach().to(torch.float16).cpu()
            for n, p in model.model.layers.named_parameters()}


# ------------------------------------------------------------------------ train

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", default="out")
    ap.add_argument("--hours", type=float, default=11.0, help="whole run, including evals")
    ap.add_argument("--seq", type=int, default=768)
    ap.add_argument("--seq-max", type=int, default=0,
                    help="max context length for the curriculum (0 = stay at --seq)")
    ap.add_argument("--seq-grow-steps", type=int, default=200)
    ap.add_argument("--accum", type=int, default=2)
    ap.add_argument("--batch", type=int, default=1, help="sequences per micro-batch per chip")
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--group-params", type=float, default=170e6, help="parameters trained at once")
    ap.add_argument("--rotate-steps", type=int, default=40)
    ap.add_argument("--eval-items", type=int, default=200)
    ap.add_argument("--checkpoint-mode", choices=["all", "gdp", "none"], default="all",
                    help="which layers are gradient-checkpointed (recomputed in backward)")
    ap.add_argument("--log-every", type=int, default=5,
                    help="log interval in steps; each log syncs every chip (drains the queue)")
    ap.add_argument("--no-ckpt-output", action="store_true",
                    help="never checkpoint the output layers (after the loop): +~5 GB HBM, "
                         "saves their forward recompute on every step")
    ap.add_argument("--no-ckpt-loops", type=int, default=0,
                    help="skip checkpointing (no forward recompute) on steps with loops <= N; "
                         "HBM is ~12 GB of 31 at seq 1024, so 2 is safe-ish. 0 = always checkpoint")
    ap.add_argument("--resume-dir", default="/kaggle/input")
    ap.add_argument("--export", action="store_true", help="save the full updated model at the end")
    ap.add_argument("--skip-before-eval", dest="skip_before_eval", action="store_true", default=True,
                    help="skip the BEFORE evaluation (default on TPU: eager per-length compiles are slow)")
    ap.add_argument("--run-before-eval", dest="skip_before_eval", action="store_false",
                    help="run the BEFORE evaluation")
    args = ap.parse_args()

    start = time.time()
    dist.init_process_group("tpu_dist", timeout=timedelta(minutes=60))
    rank, world = dist.get_rank(), dist.get_world_size()
    if rank == 0 and os.environ.get("DORY_PROFILER_PORT"):
        try:
            from torch_tpu._internal.profiler import start_server
            start_server(int(os.environ["DORY_PROFILER_PORT"]))
        except Exception as e:
            print("profiler start failed:", repr(e), flush=True)
    device = torch.device("tpu")
    os.makedirs(args.out, exist_ok=True)

    note(rank, f"loading model on {world} TPU chip(s)")
    model = dory2.load_dory2(args.model, device=device, dtype=torch.bfloat16)
    storage = model.lm_head.weight.dtype
    model.checkpointing = args.checkpoint_mode != "none"
    if args.checkpoint_mode == "gdp":
        # only the (heaviest) linear-attention layers are recomputed; MLP/attention
        # keep their activations -> much less recompute, needs a bigger GPU
        model.checkpoint_filter = {i for i, layer in enumerate(model.model.layers)
                                   if isinstance(layer.mixer, dory2.GDP)}
    if args.no_ckpt_output:  # Claude 2026-12-30
        n_out_start = model.c["n_input_layers"] + model.c["n_recurrent_layers"]
        keep = {i for i in range(len(model.model.layers)) if i < n_out_start}
        model.checkpoint_filter = keep if model.checkpoint_filter is None else (model.checkpoint_filter & keep)
        note(rank, f"checkpointing off for output layers {n_out_start}+")

    step, tokens_done = 0, 0
    found = sorted(glob.glob(f"{args.resume_dir}/**/trainer_state.pt", recursive=True)
                   + glob.glob(f"{args.out}/trainer_state.pt"), key=os.path.getmtime)
    if found:
        state = torch.load(found[-1], map_location="cpu", weights_only=True)
        for n, p in model.model.layers.named_parameters():
            p.data.copy_(state["weights"][f"model.layers.{n}"])
        step, tokens_done = state["step"], state["tokens"]
        del state
        note(rank, f"resumed from {found[-1]} at step {step} ({tokens_done / 1e6:.1f}M tokens)")
    else:
        note(rank, "no previous checkpoint found, starting from the released model")

    groups = layer_groups(model, args.group_params)
    note(rank, f"{len(groups)} layer groups, {args.rotate_steps} steps each")

    tok = load_tokenizer(args.model)
    if args.skip_before_eval:
        heldout = choice_sets = None
        before = {}
        eval_seconds = 0.0
        note(rank, "SKIPPING the 'before' evaluation (--skip-before-eval)")
    else:
        heldout = heldout_blocks(tok, 512, per_source=20)
        choice_sets = multiple_choice(tok, args.eval_items)
        note(rank, "data ready, running the 'before' evaluation")
        model.eval()
        eval_start = time.time()
        before = evaluate(model, heldout, choice_sets, device, rank, world)
        eval_seconds = time.time() - eval_start
        note(rank, f"BEFORE {before}")

    for name, _ in MIX:  # fail now, not hang: Blocks retries a broken stream forever
        if name in GATED_SOURCES:
            try:
                next(iter(stream(name)))
            except Exception as error:
                raise SystemExit(f"cannot open source {name} ({error!r:.300}). Accept the dataset's terms "
                                 f"on huggingface.co and set HF_TOKEN, or relaunch with DORY_DROP={name}")
    sources = {name: Blocks(name, tok, args.seq, rank, world, skip=500, seed=1000 + step)
               for name, _ in MIX}
    note(rank, f"data mix {os.environ.get('DORY_MIX', 'v1')}: " + ", ".join(f"{n} {s:.3f}" for n, s in MIX)
         + (" (chat-format sources: assistant tokens only)" if CHAT_FORMAT else ""))
    names, shares = zip(*MIX)
    if DISTILL:
        note(rank, f"loop self-distillation: teacher {DISTILL_TEACHER_LOOPS} loops (no_grad), student "
                   f"{DISTILL_STUDENT}, loss = CE + {DISTILL_W} * T^2 * KL, T = {DISTILL_T}")
    seq_len = args.seq
    next_grow = step + args.seq_grow_steps

    def log(record):
        if rank == 0:
            with open(f"{args.out}/train_log.jsonl", "a", encoding="utf-8") as f:
                f.write(json.dumps(record) + "\n")

    log({"eval": "before", "step": step, **before})

    def save():
        if rank != 0 or BENCH_STEPS:
            return
        tmp = f"{args.out}/trainer_state.tmp"
        torch.save({"weights": layer_weights(model), "step": step, "tokens": tokens_done}, tmp)
        os.replace(tmp, f"{args.out}/trainer_state.pt")

    # leave room for the closing evaluation, export and Kaggle's own saving
    deadline = start + args.hours * 3600 - min(1.5 * eval_seconds + 420, args.hours * 1800)
    active, params, optimizer, in_group = None, [], None, 0
    last_save = last_log = train_start = time.time()
    running = torch.zeros((), device=device)
    running_kl = torch.zeros((), device=device)
    count, run_tokens = 0, 0
    model.train()
    stop = torch.zeros(1, device=device)
    bench_first = step
    # DORY_GC=N: automatic garbage collection off (startup objects frozen), collect every N steps
    # instead, the same on every rank (TorchTitan's gc_freq). No measurable change on 2026-12-30.
    GC_EVERY = int(os.environ.get("DORY_GC", "0"))
    gc_ms = 0.0
    if GC_EVERY:
        gc.collect()
        gc.freeze()
        gc.disable()
        note(rank, f"automatic GC off; collecting every {GC_EVERY} steps")
    while True:
        if step % 20 == 0:
            stop[0] = float(time.time() > deadline)
            dist.all_reduce(stop)
            if stop.item() > 0 and run_tokens > 0:
                break
        wanted = (step // args.rotate_steps) % len(groups)
        if BENCH_GROUP is not None:
            wanted = int(BENCH_GROUP) % len(groups)
        if wanted != active:
            set_trainable(params, False, storage)
            del optimizer
            active, params, in_group = wanted, layer_params(model, groups[wanted]), 0
            set_trainable(params, True, storage)
            if hasattr(dory2, "clear_float_cache"):
                dory2.clear_float_cache()
            # layers executed before this group need no gradient: run them under no_grad
            model.grad_layers = set(groups[wanted])
            optimizer = torch.optim.AdamW(params, lr=args.lr, betas=(0.9, 0.95),
                                          weight_decay=0.0, foreach=False)
            note(rank, f"training layers {min(groups[wanted])}-{max(groups[wanted])} "
                       f"({sum(p.numel() for p in params) / 1e6:.0f}M weights)")
        # Same loop count and data source on every rank. Every 10th step runs one
        # loop, as in NVIDIA's recipe, so one-loop quality is not lost.
        shared = random.Random(step)
        loops = 1 if step % 10 == 0 else shared.randint(1, 4)
        if DISTILL:
            loops = shared.choices([n for n, _ in DISTILL_STUDENT], [w for _, w in DISTILL_STUDENT])[0]
        if BENCH_LOOPS:
            loops = BENCH_LOOPS
        # Claude 2026-12-30: recompute costs ~22% of device time; skip it when memory allows
        model.checkpointing = args.checkpoint_mode != "none" and loops > args.no_ckpt_loops
        for g in optimizer.param_groups:  # fresh optimizer per group, so warm up again
            g["lr"] = args.lr * min(1.0, (in_group + 1) / 8)
        for micro in range(args.accum):
            rows, masks = [], []
            for _ in range(args.batch):
                name = shared.choices(names, shares)[0]
                block, mask = sources[name].next()
                rows.append(block)
                masks.append(mask)
            ids = torch.tensor(rows, device=device)
            distill = DISTILL and loops < DISTILL_TEACHER_LOOPS
            if distill:  # teacher: the same weights at more loops, no graph kept
                with torch.no_grad():
                    t_hidden = model(ids, loops=DISTILL_TEACHER_LOOPS)
            hidden = model(ids, loops=loops)
            loss = 0.0
            kl = 0.0
            targets = ids[:, 1:]
            weight = None
            if CHAT_FORMAT:  # train on assistant tokens only in chat-format blocks
                keep = torch.tensor(masks, device=device)[:, 1:].bool()
                targets = torch.where(keep, targets, torch.full_like(targets, -100))
                counted = keep.sum().clamp(min=1)
                weight = keep.float()
            else:
                counted = targets.numel()
            for i in range(0, targets.shape[1], 256):  # lm_head in pieces to save memory
                j = min(i + 256, targets.shape[1])
                logits = model.logits(hidden[:, i:j]).float()
                loss = loss + F.cross_entropy(logits.reshape(-1, logits.shape[-1]),
                                              targets[:, i:j].reshape(-1),
                                              ignore_index=-100, reduction="sum")
                if distill:
                    with torch.no_grad():
                        t_logp = F.log_softmax(model.logits(t_hidden[:, i:j]).float() / DISTILL_T, -1)
                    s_logp = F.log_softmax(logits / DISTILL_T, -1)
                    per_tok = F.kl_div(s_logp, t_logp, log_target=True, reduction="none").sum(-1)
                    kl = kl + (per_tok if weight is None else per_tok * weight[:, i:j]).sum()
            loss = loss / counted
            total = loss
            if distill:
                kl = kl / counted
                total = loss + DISTILL_W * DISTILL_T ** 2 * kl
                running_kl += kl.detach()
            (total / args.accum).backward()
            running += loss.detach()
            count += 1
        for p in params:
            if p.grad is None:
                p.grad = torch.zeros_like(p)
        # functional all_reduce inside the step (issue #4411: DDP is slow on TorchTPU)
        sizes = [p.numel() for p in params]
        flat = torch.cat([p.grad.reshape(-1) for p in params])
        flat = funcol.all_reduce(flat, "sum", dist.group.WORLD) / world
        for g, p in zip(torch.split(flat, sizes), params):
            p.grad = g.view_as(p)
        torch.nn.utils.clip_grad_norm_(params, 1.0, foreach=False)
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        step += 1
        in_group += 1
        if GC_EVERY and step % GC_EVERY == 0:
            t_gc = time.time()
            gc.collect(2 if step % (10 * GC_EVERY) == 0 else 1)
            gc_ms += (time.time() - t_gc) * 1000
        tokens_done += seq_len * args.accum * args.batch * world
        run_tokens += seq_len * args.accum * args.batch * world
        if args.seq_max and seq_len < args.seq_max and step >= next_grow:
            seq_len = min(seq_len * 2, args.seq_max)
            for s in sources.values():
                s.length = seq_len
            next_grow = step + args.seq_grow_steps
            note(rank, f"sequence length -> {seq_len}")

        if step % args.log_every == 0 or time.time() - last_log > 120:  # Claude: was % 5
            rate = run_tokens / (time.time() - train_start)
            loss_val = round(float(running.item()) / max(count, 1), 4)
            record = {"step": step, "loss": loss_val, "loops": loops, "seq": seq_len,
                      "tokens_total": tokens_done, "tokens_per_s": round(rate), "wall": round(time.time(), 3)}
            if DISTILL:
                record["kl"] = round(float(running_kl.item()) / max(count, 1), 4)
            if GC_EVERY:
                record["gc_ms"] = round(gc_ms)
                gc_ms = 0.0
            try:
                torch.accelerator.synchronize()
                free_mem, total_mem = torch.accelerator.get_memory_info()
                record["hbm_gb"] = round((total_mem - free_mem) / 1e9, 1)
            except Exception:
                pass
            log(record)
            note(rank, str(record))
            if not math.isfinite(record["loss"]) or not math.isfinite(record.get("kl", 0.0)):
                raise RuntimeError("loss became non-finite; stopping before saving bad weights")
            running = torch.zeros((), device=device)
            running_kl = torch.zeros((), device=device)
            count, last_log = 0, time.time()
        if BENCH_STEPS and step - bench_first >= BENCH_STEPS:
            note(rank, "BENCH_DONE")
            os._exit(0)
        if time.time() - last_save > 1800:
            save()
            last_save = time.time()

    set_trainable(params, False, storage)
    model.grad_layers = None
    del optimizer
    save()
    note(rank, "running the 'after' evaluation")
    model.eval()
    if heldout is None:
        heldout = heldout_blocks(tok, 512, per_source=20)
        choice_sets = multiple_choice(tok, args.eval_items)
    after = evaluate(model, heldout, choice_sets, device, rank, world)
    log({"eval": "after", "step": step, "tokens_total": tokens_done, **after})
    note(rank, f"AFTER  {after}")
    if rank == 0:
        print(f"{'metric':22s}{'before':>10s}{'after':>10s}")
        for key in before:
            print(f"{key:22s}{before[key]:10.4f}{after[key]:10.4f}")
        print("loss_*: lower is better.  acc_*: higher is better.")
    if args.export and rank == 0:
        export(model, args.model, f"{args.out}/merged")
        note(rank, "updated model written")
    dist.barrier()
    dist.destroy_process_group()


def export(model, source, target):
    """Write the full model beside its config, in fp16 so small updates survive."""
    import shutil
    from safetensors.torch import save_file

    os.makedirs(target, exist_ok=True)
    tensors = {n: p.detach().to(torch.float16).cpu().contiguous() for n, p in model.named_parameters()}
    save_file(tensors, f"{target}/model.safetensors", metadata={"format": "pt"})
    for file in glob.glob(f"{source}/*"):
        if file.endswith((".json", ".jinja")) and "index" not in file:
            shutil.copy(file, target)


if __name__ == "__main__":
    main()
    # Streaming-dataset threads can keep the interpreter alive forever after the
    # work is done, which would hold the GPUs until Kaggle times the session out.
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)
