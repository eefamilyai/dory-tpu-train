"""Self time per function on the host Python threads of a TorchTPU profile. CPU only.
Usage: python xp_self.py <xplane.pb>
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


buf = open(sys.argv[1], "rb").read()
print("bytes", len(buf), flush=True)
planes = [v for f, wt, v in fields(buf) if f == 1 and wt == 2]
for lo, hi in planes:
    name = ""; lines = []; md = {}
    for f, wt, v in fields(buf, lo, hi):
        if f == 2 and wt == 2:
            name = s(buf, v)
        elif f == 3 and wt == 2:
            lines.append(v)
        elif f == 4 and wt == 2:  # map entry: 1 key, 2 value(XEventMetadata)
            key = None; mname = ""; dname = ""
            for f2, wt2, v2 in fields(buf, *v):
                if f2 == 1 and wt2 == 0:
                    key = v2
                elif f2 == 2 and wt2 == 2:
                    for f3, wt3, v3 in fields(buf, *v2):
                        if f3 == 2 and wt3 == 2:
                            mname = s(buf, v3)
                        elif f3 == 4 and wt3 == 2:
                            dname = s(buf, v3)
            md[key] = (mname, dname)
    if name != "/host:CPU":
        continue
    for llo, lhi in lines:
        lname = ""; ts = 0; evs = []
        for f, wt, v in fields(buf, llo, lhi):
            if f == 2 and wt == 2:
                lname = s(buf, v)
            elif f == 3 and wt == 0:
                ts = v
            elif f == 4 and wt == 2:
                mid = off = dur = 0
                for f2, wt2, v2 in fields(buf, *v):
                    if f2 == 1 and wt2 == 0: mid = v2
                    elif f2 == 2 and wt2 == 0: off = v2
                    elif f2 == 3 and wt2 == 0: dur = v2
                evs.append((off, dur, mid))
        if len(evs) < 20000 or lname not in ("python", "pt_autograd_0"):
            continue
        evs.sort(key=lambda e: (e[0], -e[1]))
        selft = collections.Counter(); incl = collections.Counter(); stack = []
        span = (max(o + d for o, d, _ in evs) - evs[0][0]) / 1e9
        for o, d, m in evs:
            while stack and o >= stack[-1][0] + stack[-1][1]:
                stack.pop()
            nm = md.get(m, ("?", ""))[0][:70]
            selft[nm] += d
            incl[nm] += d
            if stack:
                selft[stack[-1][2]] -= d
            stack.append((o, d, nm))
        top = sum(d for o, d, m in evs if True) / 1e9
        print(f"thread {lname!r}: {len(evs)} events over {span:.0f} ms")
        for nm, d in selft.most_common(28):
            print(f"   self {d / 1e9:8.1f} ms  {nm}")
print("SELF_DONE")
