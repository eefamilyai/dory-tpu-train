"""Unit tests of train/data_v4.py with tiny in-memory datasets (no network, no torch).

  python tools/data_v4_selftest.py
"""
import json
import os
import re
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "train"))
from datasets import Dataset  # noqa: E402

import data_v4 as D  # noqa: E402

D._contaminated = lambda text: "CONTAMINATED" in text  # stand-in for honest_eval
D.BUFFER = 50


class CharTokenizer:
    """One token per character; a minimal chat template, enough for chatfmt.render_chat."""
    eos_token_id = 0

    def __call__(self, text, add_special_tokens=False, return_offsets_mapping=False):
        out = {"input_ids": [ord(c) for c in text]}
        if return_offsets_mapping:
            out["offset_mapping"] = [(i, i + 1) for i in range(len(text))]
        return out

    def apply_chat_template(self, messages, tokenize=False, enable_thinking=False, add_generation_prompt=False):
        text = "".join(f"<{m['role']}>{m['content']}</{m['role']}>" for m in messages)
        return text + ("<assistant>" if add_generation_prompt else "")


TOK = CharTokenizer()


def word(n):
    """A distinct word without digits (digits all normalise to "0")."""
    s = ""
    while True:
        s += "abcdefghij"[n % 10]
        n //= 10
        if not n:
            return s


def part(name, rows, weight=1, fn=D.plain_map, **kw):
    ds = Dataset.from_list(rows).to_iterable_dataset(num_shards=min(2, len(rows)))
    return D.Part(name, lambda: D.mapped(ds, fn), weight, **kw)


def raw_rows(tag, n, pad=0):
    return [{"text": f"{tag} {word(i)} |" + "x" * (pad * (i % 7))} for i in range(n)]


def source(parts, rank=0, world=1, **kw):
    kw.setdefault("chat", False)
    kw.setdefault("reserve", 3)
    return D.Blocks("t", TOK, 64, rank, world, parts=parts, **kw)


def drain(src):
    rows = []
    while True:
        got = src.draw()
        if got is None:
            return rows
        rows.append((got[0], got[1].part.name))


def group_of(text):
    return D.hash64(D.normalise(text[:400]))


def test_no_repeats():
    parts = [part("small", raw_rows("small", 40)), part("big", raw_rows("big", 800), weight=3)]
    src = source(parts)
    rows = [t for t, _ in drain(src)]
    expected = {r["text"] for tag, n in (("small", 40), ("big", 800)) for r in raw_rows(tag, n)
                if not D.is_heldout(group_of(r["text"]))}
    assert len(rows) == len(set(rows)), "a row came twice"
    assert set(rows) == expected, "rows are missing"
    assert src.exhausted and src.check_exhausted() and src.draw() is None
    # the small part ran out first and the rest came from the big one alone
    order = [t.split()[0] for t in rows]
    assert set(order[-200:]) == {"big"}


def test_passes():
    src = source([part("twice", raw_rows("p", 100), passes=2)])
    rows = [t for t, _ in drain(src)]
    assert len(rows) == 2 * len(set(rows)) and len(rows) > 150


def test_caps_and_duplicates():
    def theory_map(row):
        return {"text": f"{row['theory']} ? {row['q']}", "group": row["theory"]}

    rows = [{"theory": f"theory {word(t)}", "q": word(q)} for t in range(300) for q in range(12)]
    other = [{"text": f"theory {word(t)} ? {word(0)}"} for t in range(300)]  # exact copies, second part
    src = source([part("pw", rows, fn=theory_map, key=D.group_column, cap=2),
                  part("copy", other, cap=1)])
    got = drain(src)
    per_group = {}
    for text, name in got:
        if name == "pw":
            per_group[text.split(" ?")[0]] = per_group.get(text.split(" ?")[0], 0) + 1
    assert per_group and max(per_group.values()) == 2
    texts = [t for t, _ in got]
    assert len(texts) == len(set(texts)), "an exact duplicate across parts was kept"
    assert sum(r.stats["capped"] for r in src.runs) > 2000
    assert sum(r.stats["dup"] for r in src.runs) > 0


def test_heldout():
    rows = raw_rows("h", 6000) + [{"text": "h CONTAMINATED row"}]
    train = [t for t, _ in drain(source([part("p", rows)]))]
    held = [t for t, _ in drain(source([part("p", rows)], heldout=True))]
    assert 20 < len(held) < 150, len(held)
    assert not any(D.is_heldout(group_of(t)) for t in train)
    assert all(D.is_heldout(group_of(t)) for t in held)
    assert not set(train) & set(held)
    # near-copies (other digits, case, punctuation) land in the same group, so on the same side
    assert D.normalise("Tom has 5 apples!") == D.normalise("tom has 7  Apples")
    assert D.normalise("张三有3个苹果。") == D.normalise("张三有9个苹果")


def test_contaminated():
    rows = raw_rows("c", 300) + [{"text": f"c CONTAMINATED {word(i)}"} for i in range(30)]
    src = source([part("p", rows)])
    seen = ""
    while not src.exhausted:
        block, _ = src.next()
        seen += "".join(map(chr, block))
    assert "CONTAMINATED" not in seen and src.runs[0].stats["contaminated"] > 20


def test_ranks_disjoint():
    def theory_map(row):
        return {"text": row["text"], "group": row["text"].split(";")[0]}

    rows = [{"text": f"group {word(g)}; row {word(i)}"} for g in range(500) for i in range(4)]
    groups = []
    for rank in range(4):
        src = source([part("p", rows, fn=theory_map, key=D.group_column, cap=3)], rank=rank, world=4)
        got = [t.split(";")[0] for t, _ in drain(src)]
        assert max(got.count(g) for g in set(got)) == 3
        groups.append(set(got))
    assert all(not groups[a] & groups[b] for a in range(4) for b in range(a))
    expected = {f"group {word(g)}" for g in range(500) if not D.is_heldout(D.hash64(D.normalise(f"group {word(g)}")))}
    assert set().union(*groups) == expected


def mixed_parts(pad):
    def theory_map(row):
        return {"text": row["text"], "group": row["text"].split(";")[0]}

    if pad is None:  # every row is 15 characters + EOS = a quarter block
        def rows(tag, n):
            return [{"text": f"{tag}{word(i):>12}"[:13] + " |"} for i in range(n)]
    else:
        def rows(tag, n):
            return raw_rows(tag, n, pad)
    grouped = [{"text": f"g {word(g)}; {word(i)} |" if pad is not None else f"g{word(g):>4};{word(i):>7} |"}
               for g in range(200) for i in range(5)]
    return [part("short", rows("s", 60), weight=2), part("long", rows("l", 1500), weight=5),
            part("grouped", grouped, fn=theory_map, key=D.group_column, cap=2, weight=3),
            part("copy", rows("l", 300), weight=1), part("limited", rows("m", 500), limit=100),
            part("contam", [{"text": f"CONTAMINATED {word(i):>2}"} for i in range(50)])]


def test_resume_exact():
    # rows of a quarter block: the continuation must be identical block for block
    for blocks_before in (1, 7, 60, 200, 330):
        a = source(mixed_parts(None))
        for _ in range(blocks_before):
            a.next()
        state = json.loads(json.dumps(a.state()))
        b = source(mixed_parts(None))
        D.warm({"t": b})  # opening the parts ahead must not move any position
        b.load_state(state)
        assert b.state() == state, (blocks_before, state, b.state())
        steps = 0
        while not a.exhausted or a.queued >= 64:
            assert a.next() == b.next(), (blocks_before, steps)
            assert a.state() == b.state(), (blocks_before, steps)
            steps += 1
        assert b.exhausted
        if blocks_before < 200:
            assert steps > 50


def test_resume_uneven_rows():
    # rows that straddle blocks: the resumed stream is the original one minus the rest of the row
    # that was half used when the state was taken
    a = source(mixed_parts(9))
    for _ in range(25):
        a.next()
    state, half = a.state(), (len(a.queue[0][0]) - a.offset if a.offset else 0)
    b = source(mixed_parts(9))
    b.load_state(state)
    rest_a = [t for _ in range(60) for t in a.next()[0]]
    rest_b = [t for _ in range(60) for t in b.next()[0]]
    assert rest_a[half:] == rest_b[:len(rest_a) - half]
    assert half > 0, "pick another block count: the test did not split a row"


def test_trainer_vector():
    def make(rank):
        return {n: D.Blocks(n, TOK, 64, rank, 2, chat=False, reserve=2, parts=mixed_parts(3))
                for n in ("x", "y")}
    ranks = [make(0), make(1)]
    for sources in ranks:
        for _ in range(20):
            sources["x"].next()
        for _ in range(5):
            sources["y"].next()
    names = D.part_names(ranks[0])
    vectors = [D.data_vector(s) for s in ranks]
    assert len(vectors[0]) == len(names) * len(D.FIELDS) and names[0] == "x/short"
    for rank, sources in enumerate(ranks):
        fresh = make(rank)
        D.restore(fresh, names, vectors[rank])
        for n in ("x", "y"):
            assert fresh[n].state() == sources[n].state()
    total = D.summarise(names, vectors)
    assert total["x"]["kept"] > total["y"]["kept"] > 0 and total["x"]["heldout"] >= 0


def test_stream_error():
    rows = raw_rows("e", 400)
    fail = {"left": 2}

    def flaky(row):
        return row

    class Flaky:
        def __init__(self):
            self.ds = D.mapped(Dataset.from_list(rows).to_iterable_dataset(num_shards=2), flaky)

        def shuffle(self, **kw):
            shuffled = self.ds.shuffle(**kw)

            def gen():
                for i, row in enumerate(shuffled):
                    if i == 150 and fail["left"]:
                        fail["left"] -= 1
                        raise ConnectionError("dropped")
                    yield row
            return gen()

    sleep, D.time.sleep = D.time.sleep, lambda s: None
    try:
        got = [t for t, _ in drain(source([D.Part("flaky", Flaky, 1)]))]
    finally:
        D.time.sleep = sleep
    clean = [t for t, _ in drain(source([part("flaky", rows)]))]
    assert not fail["left"] and got == clean


def test_mapper_error():
    src = source([part("bad", [{"other": "x"}], fn=lambda row: {"text": row["missing"]})])
    try:
        src.draw()
    except D.MapperError as error:
        assert "t/bad" in str(error) and "missing" in str(error)
    else:
        raise AssertionError("no MapperError")


def test_chat_blocks():
    def chat_map(row):
        return D.qa_chat(f"question {row['q']}", f"answer {row['q']}", reasoning="")

    src = source([part("c", [{"q": word(i)} for i in range(100)], fn=chat_map)], chat=True)
    block, mask = src.next()
    scored = "".join(chr(t) for t, m in zip(block, mask) if m and t)
    assert "answer" in scored and "question" not in scored


def test_long_rows_leave_the_group_free():
    def chat_map(row):
        return dict(D.qa_chat("one question " + row["n"], row["a"], reasoning=""), group=row["n"])

    rows = [{"n": word(i), "a": answer} for i in range(200) for answer in ("y" * (D.MAX_CHAT_CHARS + 1), "short")]
    src = source([part("c", rows, fn=chat_map, key=D.group_column)], chat=True)
    got = [t for t, _ in drain(src)]
    assert len(got) > 190 and all("short" in t for t in got), len(got)
    assert src.runs[0].stats["long"] == 200


def test_table():
    parts = D.table()
    assert set(parts) == {n for n, _ in D.SHARES}
    assert all(p.weight > 0 and p.row_tokens > 0 and p.cap >= 1 for ps in parts.values() for p in ps)
    assert not any(re.search("esconv|folio|rulebert|Emulated|SynLogic", p.name) for ps in parts.values() for p in ps)


if __name__ == "__main__":
    tests = [(n, f) for n, f in list(globals().items()) if n.startswith("test_") and callable(f)]
    for name, fn in tests:
        fn()
        print("PASS", name, flush=True)
    print(f"{len(tests)} tests passed")
    sys.stdout.flush()
    os._exit(0)
