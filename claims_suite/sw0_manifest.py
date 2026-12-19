#!/usr/bin/env python3
"""sw0_manifest.py -- SW0 (extended_validation.txt 19.1): swap file ranges, holes, coverage per block, rows and EMPTY MINUTES (inside file ranges) per block, and gate G4 is in sw4_labels.py."""
import sys; sys.path.insert(0, "./claims_suite"); import swap_lib as L, pandas as pd, json
P = L.Log(f"{L.OUT}/sw0_manifest.txt"); con = L.connect(); R = L.ranges("swap"); c = json.load(open(f"{L.OUT}/swap_ranges.json")); L._R["swap"] = R
P(f"swap files {len(R)}; rows (raw) {sum(v[2] for k, v in c.items() if k.split('|')[0] in R):,}; {min(a for a, _ in R.values())} -> {max(b for _, b in R.values())}"); P("holes > 30 min: " + "; ".join(f"{a} -> {b} ({(b - a).total_seconds() / 3600:.1f} h)" for a, b in L.holes("swap")))
m = []
for f in R: m.append(con.execute(f"SELECT date_trunc('minute', block_time) m, count(*) n FROM read_parquet('{f}') GROUP BY 1").df())
m = pd.concat(m); m["m"] = pd.to_datetime(m.m, utc=True); m = m.groupby("m").n.sum().sort_index(); m.to_frame().to_parquet(f"{L.OUT}/swap_minutes.parquet"); u = L.union("swap"); rows = []
for b, (t0, t1) in L.WIN.items():
    g = pd.date_range(L.ts(t0).ceil("min"), L.ts(t1).floor("min"), freq="min", inclusive="left"); ins = pd.Series(False, index=g)
    for a, z in u: ins |= (g >= a.ceil("min")) & (g < z.floor("min"))
    x = m.reindex(g).fillna(0)[ins.values]; med = x.rolling(61, center=True, min_periods=10).median()
    rows.append({"window": b, **{f"cov_{t}": round(L.cover(t, t0, t1), 3) for t in ("create", "trade", "graduate", "swap")}, "minutes_in_files": len(x), "empty_minutes": int((x == 0).sum()), "minutes_below_half_local_median": int(((x < .5 * med) & (x > 0)).sum()), "swap_rows": int(x.sum())})
D = pd.DataFrame(rows); D.to_csv(f"{L.OUT}/sw0_coverage.csv", index=False); P(D.to_string(index=False))
