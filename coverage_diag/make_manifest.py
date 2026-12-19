#!/usr/bin/env python3
"""make_manifest.py -- per-file row count and first / last block_time of every downloaded file. Run this first: most scripts pick their input files from it.
Output: out/improvements/coverage_manifest.csv (file, rows, tmin, tmax, table)."""
import sys, os
sys.path.insert(0, "."); sys.path.insert(0, "./improvements_diag")
import pandas as pd, duckdb
import imp_common as C
con = duckdb.connect(); con.execute("SET TimeZone='UTC'; SET memory_limit='3GB'; SET threads=3"); rows = []
for tb in ("trade", "create", "graduate", "swap", "program"):
    recs = [(f.split("/")[-1], *con.execute(f"SELECT count(*), min(block_time), max(block_time) FROM read_parquet('{f}')").fetchone()) for f in C.files(tb, "ALL")]
    if not recs: continue
    df = pd.DataFrame(recs, columns=["file", "rows", "tmin", "tmax"]).sort_values("tmin").reset_index(drop=True); df["table"] = tb; rows.append(df); print(tb, len(df), "files", int(df["rows"].sum()), "rows", flush=True)
os.makedirs("out/improvements", exist_ok=True); pd.concat(rows, ignore_index=True).to_csv("out/improvements/coverage_manifest.csv", index=False)
