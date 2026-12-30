"""Claude: dump custom-call rows (fwd/bwd kernels) from hlo_op_stats with shapes. CPU only."""
import json, sys, re
from xprof.convert import raw_to_tool_data as r
data, _ = r.xspace_to_tool_data([sys.argv[1]], "hlo_op_stats", {})
if isinstance(data, bytes): data = data.decode("utf-8", "replace")
j = json.loads(data); t = j[0] if isinstance(j, list) else j
cols = [c.get("id") for c in t["cols"]]
rows = [[(c or {}).get("v") for c in row["c"]] for row in t["rows"]]
ix = {k: cols.index(k) for k in cols}
tot = sum(x[ix["total_self_time"]] or 0 for x in rows)
print("total device self time ms", round(tot/1e3, 1), "rows", len(rows))
cat = {}
for x in rows: cat[x[ix["category"]]] = cat.get(x[ix["category"]], 0) + (x[ix["total_self_time"]] or 0)
for k, v in sorted(cat.items(), key=lambda kv: -kv[1])[:14]: print(f"  cat {k}: {v/1e3:.1f} ms ({100*v/tot:.1f}%)")
cc = [x for x in rows if x[ix["category"]] == "custom-call"]
cc.sort(key=lambda x: -(x[ix["total_self_time"]] or 0))
groups = {}
for x in cc:
    e = x[ix["hlo_op_expression"]] or ""
    m = re.search(r'custom_call_target="([^"]+)"', e)
    tgt = m.group(1) if m else "?"
    shp = e.split("=")[0][:60] if "=" in e else e[:60]
    nm = re.search(r'kernel_name[^,]*?([A-Za-z_0-9]+)', e)
    key = (round(x[ix["avg_self_time"]] or 0), tgt)
    g = groups.setdefault(key, [0, 0.0, shp, (x[ix["tf_op_name"]] or "")[-90:], e[:300]])
    g[0] += x[ix["occurrences"]] or 0; g[1] += x[ix["total_self_time"]] or 0
for (avg, tgt), (n, ttot, shp, tf, e) in sorted(groups.items(), key=lambda kv: -kv[1][1])[:10]:
    print(f"\n avg {avg} us x{n} = {ttot/1e3:.0f} ms target {tgt}\n   out {shp}\n   tf  {tf}\n   expr {e}")
