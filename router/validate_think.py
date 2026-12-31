"""Check the think labels by real generation: held-out GSM8K problems answered with thinking off and on
by the released model on a llama.cpp server (OpenAI API). One request at a time, greedy.

  python validate_think.py [--n 100] [--minutes 80] [--url http://127.0.0.1:8091]
Appends to data/validate.jsonl; prints the totals.
"""
import json
import os
import re
import sys
import time
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data")


def arg(name, default):
    return sys.argv[sys.argv.index(name) + 1] if name in sys.argv else default


URL = arg("--url", "http://127.0.0.1:8091")
MAX_TOKENS = 3000         # thinking reply; a lower cap cuts many GSM8K replies


def ask(user, think):
    body = {"messages": [{"role": "user", "content": user}], "temperature": 0, "max_tokens": MAX_TOKENS if think else 1024,
            "chat_template_kwargs": {"enable_thinking": think}}
    req = urllib.request.Request(URL + "/v1/chat/completions", json.dumps(body).encode(),
                                 {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=900) as r:
        d = json.load(r)
    choice = d["choices"][0]
    msg = choice["message"]
    return (msg.get("content") or "", msg.get("reasoning_content") or "",
            d.get("timings", {}).get("predicted_n"), choice.get("finish_reason"))


def last_number(text):
    found = re.findall(r"-?\d[\d,]*(?:\.\d+)?", text.replace("$", ""))
    return float(found[-1].replace(",", "")) if found else None


def summary(rows):
    n = len(rows)
    if not n:
        return "no rows"
    off = sum(r["off_ok"] for r in rows)
    on = sum(r["on_ok"] for r in rows)
    only_on = sum(r["on_ok"] and not r["off_ok"] for r in rows)
    only_off = sum(r["off_ok"] and not r["on_ok"] for r in rows)
    return (f"n {n}: thinking off {off / n:.3f}, on {on / n:.3f}; right only with thinking {only_on}, "
            f"only without {only_off}; mean tokens off {sum(r['off_tokens'] for r in rows) / n:.0f}, "
            f"on {sum(r['on_tokens'] for r in rows) / n:.0f}; thinking replies cut at the cap: "
            f"{sum(r['on_cut'] for r in rows)}")


def main():
    path = os.path.join(DATA, "validate.jsonl")
    done = []
    if os.path.exists(path):
        with open(path) as f:
            done = [json.loads(line) for line in f]
    with open(os.path.join(DATA, "prompts.jsonl"), encoding="utf-8") as f:
        rows = [r for r in map(json.loads, f) if r["src"] == "gsm8k" and r["heldout"]]
    seen = {r["id"] for r in done}
    stop = time.time() + 60 * float(arg("--minutes", 80))
    for r in rows[: int(arg("--n", 100))]:
        if r["id"] in seen or time.time() > stop:
            continue
        gold = last_number(r["final"])
        rec = {"id": r["id"]}
        try:
            for key, think in (("off", False), ("on", True)):
                content, reasoning, tokens, why = ask(r["user"], think)
                rec.update({f"{key}_ok": int(last_number(content) == gold), f"{key}_tokens": tokens or 0,
                            f"{key}_cut": int(why == "length"), f"{key}_think_chars": len(reasoning)})
        except Exception as e:
            print("request failed:", type(e).__name__, str(e)[:200], flush=True)
            time.sleep(30)
            continue
        done.append(rec)
        with open(path, "a") as f:
            f.write(json.dumps(rec) + "\n")
        print(summary(done), flush=True)
    print("TOTAL", summary(done), flush=True)


if __name__ == "__main__":
    main()
