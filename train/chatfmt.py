"""Chat-format helpers shared by the trainer (DORY_MIX=v3/v4), the v4 data pipeline and the honest
evaluation sets. Pure Python (no torch), so data checks run anywhere. Moved out of train_torchtpu.py
unchanged on 2026-12-31."""
import hashlib
import json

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
