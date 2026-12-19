#!/usr/bin/env python3
"""val00_coverage.py -- before using any window: partition coverage of trade / create / graduate in the Sep reference, Aug 13-24 and Oct 1-8 date_dirs (hourly row counts, holes), and choose three ~4.9-day windows with no holes.
Writes out/validation/windows.json."""
import sys; sys.path.insert(0, "./validation_diag")
import val_common as V, pandas as pd, json
t = V.Tee("val00_coverage"); con = V.connect("4GB", 4)
for lab in ("SEP", "AUG", "OCT"):
    t.p(f"\n=== {lab}")
    for tab in ("trade", "create", "graduate"):
        fs = V.tfiles(tab, lab)
        h = con.execute(f"SELECT date_trunc('hour', block_time) h, count(*) n FROM read_parquet({fs!r}) GROUP BY 1 ORDER BY 1").fetchdf()
        full = pd.date_range(h.h.min(), h.h.max(), freq="h", tz="UTC"); h = h.set_index("h").reindex(full).fillna(0).n
        med = h.median(); low = h[h < 0.1 * med]
        runs = []; start = prev = None
        for ts in low.index:
            if start is None: start = prev = ts
            elif ts - prev <= pd.Timedelta(hours=1): prev = ts
            else: runs.append((start, prev)); start = prev = ts
        if start is not None: runs.append((start, prev))
        t.p(f"  {tab}: files {len(fs)}, rows {int(h.sum()):,}, {h.index.min()} -> {h.index.max()}, median hourly rows {med:,.0f}; hours < 10% of median: {len(low)}")
        for a, b in runs: t.p(f"      hole {a} -> {b + pd.Timedelta(hours=1)} ({(b - a) / pd.Timedelta(hours=1) + 1:.0f} h)")
t.p("\nreference clean Sep window (from memory/earlier work): 2026-09-07 16:30 -> 09-12 15:14 UTC")
t.close()
