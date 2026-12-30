"""Claude: minimal XSpace (xplane.pb) parser -> timeline of GDN-2 kernel launches per XLA module.
CPU only. Usage: python xp_timeline.py <xplane.pb>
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
    print(f"plane {name!r}: lines {len(lines)} metadata {len(md)}", flush=True)
    if "TPU:0" not in name:
        continue
    per_line = {}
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
                evs.append((ts * 1000 + off, dur, mid))
        print(f"  line {lname!r}: {len(evs)} events", flush=True)
        per_line[lname] = evs
    mods = sorted(per_line.get("XLA Modules", []))
    ops = sorted(per_line.get("XLA Ops", []))
    def kname(full):
        h = full.split(" ")[0]
        kind = "fwd" if "= (f32[96,96,32,32]" in full else ("vjp" if "= (f32[96,96,32,64]" in full else "oth")
        return f"{kind}{h[-6:]}"
    kern = [(t, d, kname(md.get(m, ("?", ""))[0])) for t, d, m in ops if "op_impl_call" in md.get(m, ("", ""))[0]]
    print("kernel launches in XLA Ops:", len(kern), collections.Counter(n for _, _, n in kern).most_common(8))
    # map kernel -> enclosing module
    import bisect
    mstarts = [t for t, _, _ in mods]
    def mod_of(t):
        j = bisect.bisect_right(mstarts, t) - 1
        if j >= 0 and mods[j][0] <= t <= mods[j][0] + mods[j][1]:
            return md.get(mods[j][2], ("?", ""))[0], j
        return "?", -1
    t0 = kern[0][0] if kern else 0
    # timeline sample: 120 consecutive kernel launches from the middle of the capture
    mid = len(kern) // 3
    print("\n time_ms  dur_ms  kernel            module_index module_name")
    for t, d, n in kern[mid:mid + 120]:
        mn, j = mod_of(t)
        print(f" {(t - t0) / 1e9:8.2f} {d / 1e9:6.2f}  {n:16s} {j:6d} {mn[:80]}")
    # per-module launch counts
    cnt = collections.Counter()
    for t, d, n in kern:
        mn, j = mod_of(t)
        cnt[(j, n)] += 1
    multi = collections.Counter(v for v in cnt.values())
    print("\nlaunches of the same kernel inside one module execution -> how many module executions:", dict(multi))
    # distinct module names that contain kernels, with counts
    mc = collections.Counter()
    for t, d, n in kern:
        mn, j = mod_of(t)
        mc[(mn[:70], n)] += 1
    print("\nmodule name x kernel -> launches (top 25):")
    for (mn, n), c in mc.most_common(25):
        print(f"  {c:5d}  {n:16s} {mn}")
    # module totals
    tot = collections.Counter(); num = collections.Counter()
    for t, d, m in mods:
        nm = md.get(m, ("?", ""))[0][:70]; tot[nm] += d; num[nm] += 1
    span = (mods[-1][0] + mods[-1][1] - mods[0][0]) / 1e9 if mods else 0
    busy = sum(d for _, d, _ in mods) / 1e9
    print(f"\nmodules: {len(mods)} executions, span {span:.0f} ms, busy {busy:.0f} ms ({100 * busy / max(span, 1):.0f}%)")
    for nm, d in tot.most_common(15):
        print(f"  {d / 1e9:8.1f} ms  x{num[nm]:4d}  {nm}")
    # gaps between modules
    gaps = [mods[i + 1][0] - (mods[i][0] + mods[i][1]) for i in range(len(mods) - 1)]
    gaps = [g for g in gaps if g > 0]
    if gaps:
        gaps.sort()
        print(f"gaps: n={len(gaps)} total {sum(gaps) / 1e9:.0f} ms median {gaps[len(gaps) // 2] / 1e6:.0f} us max {gaps[-1] / 1e9:.1f} ms; >1ms total {sum(g for g in gaps if g > 1e9) / 1e9:.0f} ms")
    break
print("TL_DONE")
