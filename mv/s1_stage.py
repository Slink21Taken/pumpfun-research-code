#!/usr/bin/env python3
"""s1_stage.py -- 21.2 S1: copies of trade / create / graduate / txmeta files (SEP, B07..B12) without the rows in c1g-masked slots (same mask and rule as coverage_diag/d1_stage_mask.py). Temporary."""
from mv_lib import *; import json
c = L.connect(); c.execute("SET memory_limit='2500MB'"); ST = f"{L.PROJ}/out/coverage/masked_stage"; P = L.Log(f"{O}/s1_stage.txt"); lo, hi = "2026-09-07 00:00:00", "2026-10-08 12:00:00"; c.execute(f"CREATE TABLE mb AS SELECT bin FROM '{L.PROJ}/out/coverage/d1_mask_bins.parquet'"); t0 = time.time()
tx = [f for f, (a, b) in json.load(open(f"{L.PROJ}/out/suite/txmeta_ranges.json")).items() if L.ts(b) >= L.ts(lo)]; J = [(t, f) for t in ("create", "graduate", "trade") for f in L.files(t, lo, hi)] + [("txmeta", f) for f in sorted(tx)]; i = o = 0
for k, (t, f) in enumerate(J):
    d = f"{ST}/{t}/{os.path.basename(f)}"; os.makedirs(os.path.dirname(d), exist_ok=True)
    if not os.path.exists(d): c.execute(f"COPY (SELECT * FROM read_parquet('{f}') WHERE slot IS NULL OR (slot // 150) NOT IN (SELECT bin FROM mb)) TO '{d}.tmp' (FORMAT PARQUET, COMPRESSION ZSTD)"); os.replace(d + ".tmp", d)
    a, b = [c.execute(f"SELECT count(*) FROM read_parquet('{x}')").fetchall()[0][0] for x in (f, d)]; i += a; o += b; P(f"{k + 1}/{len(J)} {t} {os.path.basename(f)} {a:,} -> {b:,} {time.time() - t0:.0f}s")
P(f"FINISHED {len(J)} files, rows {i:,} -> {o:,} ({1 - o / i:.2%} removed)")
