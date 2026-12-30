"""What the host Python threads do while the chips are idle. CPU only.
Usage: python xp_gapcause.py <xplane.pb> [small|big]   (gaps under / over 200 ms)
Needs a profile captured with the Python tracer on (TorchTPU rank 0 profiler server does this).
Samples the main and autograd threads every 0.2 ms inside each chip-idle gap (> 1 ms on TPU:0
"XLA Modules") and prints the innermost frame and its parent, vs the whole window.
XSpace schema notes below are shared with xp_timeline.py.
Schema (tsl/profiler/protobuf/xplane.proto):
  XSpace{1:planes}  XPlane{1:id 2:name 3:lines 4:event_metadata(map) 5:stat_metadata(map) 6:stats}
  XLine{1:id 2:name 3:timestamp_ns 4:events 9:duration_ps 10:display_id 11:display_name}
  XEvent{1:metadata_id 2:offset_ps 3:duration_ps 4:stats 5:num_occurrences}
  XEventMetadata{1:id 2:name 3:metadata 4:display_name 5:stats 6:child_id}
"""
import collections
import sys


def varint(b, i):
    r = s = 0
    while True:
        c = b[i]; i += 1
        r |= (c & 0x7F) << s
        if c < 0x80:
            return r, i
        s += 7


def fields(b, lo=0, hi=None):
    """Yield (field_no, wire_type, value) where value is int or (start, end) for len-delimited."""
    i, hi = lo, len(b) if hi is None else hi
    while i < hi:
        k, i = varint(b, i)
        f, wt = k >> 3, k & 7
        if wt == 0:
            v, i = varint(b, i); yield f, wt, v
        elif wt == 2:
            n, i = varint(b, i); yield f, wt, (i, i + n); i += n
        elif wt == 1:
            yield f, wt, int.from_bytes(b[i:i + 8], "little"); i += 8
        elif wt == 5:
            yield f, wt, int.from_bytes(b[i:i + 4], "little"); i += 4
        else:
            raise ValueError(f"wire type {wt} at {i}")


def s(b, span):
    return b[span[0]:span[1]].decode("utf-8", "replace")



import bisect
buf = open(sys.argv[1], "rb").read()
planes = [v for f, wt, v in fields(buf) if f == 1 and wt == 2]
dev = None; threads = {}
for lo, hi in planes:
    name = ""; lines = []; md = {}
    for f, wt, v in fields(buf, lo, hi):
        if f == 2 and wt == 2: name = s(buf, v)
        elif f == 3 and wt == 2: lines.append(v)
        elif f == 4 and wt == 2:
            key = None; mname = ""
            for f2, wt2, v2 in fields(buf, *v):
                if f2 == 1 and wt2 == 0: key = v2
                elif f2 == 2 and wt2 == 2:
                    for f3, wt3, v3 in fields(buf, *v2):
                        if f3 == 2 and wt3 == 2: mname = s(buf, v3)
            md[key] = mname
    if name not in ("/device:TPU:0", "/host:CPU"):
        continue
    for llo, lhi in lines:
        lname = ""; ts = 0; evs = []
        for f, wt, v in fields(buf, llo, lhi):
            if f == 2 and wt == 2: lname = s(buf, v)
            elif f == 3 and wt == 0: ts = v
            elif f == 4 and wt == 2: evs.append(v)
        if name == "/device:TPU:0" and lname != "XLA Modules": continue
        if name == "/host:CPU" and (lname not in ("python", "pt_autograd_0") or len(evs) < 100000): continue
        out = []
        for e in evs:
            mid = off = dur = 0
            for f2, wt2, v2 in fields(buf, *e):
                if f2 == 1 and wt2 == 0: mid = v2
                elif f2 == 2 and wt2 == 0: off = v2
                elif f2 == 3 and wt2 == 0: dur = v2
            st = ts * 1000 + off
            out.append((st, st + dur, md.get(mid, "?")[:60]))
        out.sort(key=lambda e: (e[0], -e[1]))
        if name == "/device:TPU:0": dev = out
        else: threads[lname] = out
print("device modules", len(dev), "threads", {k: len(v) for k, v in threads.items()}, flush=True)
gaps = []
BIG = len(sys.argv) > 2 and sys.argv[2] == "big"
end = dev[0][1]
for i in range(1, len(dev)):
    g = dev[i][0] - end
    if g > 1e9 and ((g > 2e11) == BIG):  # > 1 ms idle; small = under 200 ms
        gaps.append((end, dev[i][0], dev[i - 1][2], dev[i][2]))
    end = max(end, dev[i][1])
span = dev[-1][1] - dev[0][0]
print(f"span {span / 1e9:.0f} ms, gaps>1ms {len(gaps)} total {sum(b - a for a, b, _, _ in gaps) / 1e9:.0f} ms", flush=True)
step = 2e8  # sample every 0.2 ms
samples = []
for a, b, _, _ in gaps:
    t = a + step / 2
    while t < b:
        samples.append(t); t += step
allsamp = []
t = dev[0][0]
while t < dev[-1][1]:
    allsamp.append(t); t += 5e8
for tn, evs in threads.items():
    for label, pts in (("during chip-idle gaps", samples), ("whole window", allsamp)):
        c = collections.Counter(); i = 0; stack = []
        for t in pts:
            while i < len(evs) and evs[i][0] <= t:
                while stack and stack[-1][1] <= evs[i][0]: stack.pop()
                stack.append(evs[i]); i += 1
            while stack and stack[-1][1] <= t: stack.pop()
            if not stack:
                c["(idle / no python frame)"] += 1
            else:
                leaf = stack[-1][2]; par = stack[-2][2] if len(stack) > 1 else ""
                c[f"{leaf}  <-  {par}"] += 1
        tot = sum(c.values())
        print(f"\n== thread {tn!r} {label}: {tot} samples")
        for k, n in c.most_common(14):
            print(f"  {100 * n / tot:5.1f}%  {k}")
print("GAPCAUSE_DONE")
