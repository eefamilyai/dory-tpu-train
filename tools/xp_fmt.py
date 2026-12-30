"""Claude: which ops make up 'data formatting', 'broadcast', 'loop fusion', 'reduce'? Top rows per
category with shapes and the framework op that produced them. CPU only."""
import json, sys, re
from xprof.convert import raw_to_tool_data as r
data, _ = r.xspace_to_tool_data([sys.argv[1]], "hlo_op_stats", {})
if isinstance(data, bytes): data = data.decode("utf-8", "replace")
j = json.loads(data); t = j[0] if isinstance(j, list) else j
cols = [c.get("id") for c in t["cols"]]
rows = [[(c or {}).get("v") for c in row["c"]] for row in t["rows"]]
ix = {k: cols.index(k) for k in cols}
tot = sum(x[ix["total_self_time"]] or 0 for x in rows)
for cat in ("data formatting", "pad", "loop fusion", "convolution fusion"):
    rs = [x for x in rows if x[ix["category"]] == cat]
    ct = sum(x[ix["total_self_time"]] or 0 for x in rs)
    print(f"\n=== {cat}: {ct/1e3:.0f} ms ({100*ct/tot:.1f}%), {len(rs)} distinct ops")
    groups = {}
    for x in rs:
        e = x[ix["hlo_op_expression"]] or ""
        lhs = e.split(" = ")[1].split(" ")[0] if " = " in e else "?"
        tf = (x[ix["tf_op_name"]] or "")
        tf = re.sub(r"\.\d+", "", tf.split("/")[-1])[:50]
        key = (tf, lhs[:60])
        g = groups.setdefault(key, [0, 0.0])
        g[0] += x[ix["occurrences"]] or 0; g[1] += x[ix["total_self_time"]] or 0
    for (tf, shp), (n, tt) in sorted(groups.items(), key=lambda kv: -kv[1][1])[:12]:
        print(f"  {tt/1e3:7.1f} ms  x{n:<6.0f} {shp:60s} {tf}")
