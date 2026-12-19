#!/usr/bin/env python3
"""
imp_common.py -- shared helpers for the improvements.md diagnostic run (2026-12-08).
READ-ONLY diagnostics: nothing here modifies any existing table, script or output; every diagnostic writes to out/improvements/.
Conventions fixed by earlier work (memory notes): UTC time, create rows deduped by mint, is_buy NULL = sell / buy = ix_name LIKE 'buy%',
ordering key (slot, coalesce(tx_index,0), payload_hash), pandas 3.1.1 microsecond timestamps.
"""
import glob, os, sys, time, json, re
import duckdb

PROJECT = "."
ROOT = glob.glob(f"{PROJECT}/hf_cache/datasets--Slinky21--Pumpfun_v2_dataset/snapshots/*/p01_2026-08_to_2026-11")[0]
TXMETA_DIR = glob.glob(f"{PROJECT}/hf_cache/hub/datasets--Slinky21--Pumpfun_v2_dataset/snapshots/*/p01_2026-08_to_2026-11/2026-09_d01-12/txmeta")[0]
DD = "2026-09_d01-12"
ALL_DD = ["2026-08_d01-12", "2026-08_d13-24", "2026-08_d25-end", "2026-09_d01-12", "2026-09_d13-24", "2026-09_d25-end", "2026-10_d01-12"]
OUT = f"{PROJECT}/out/improvements"
ORDER = "slot, coalesce(tx_index, 0), payload_hash"
PUMP_PROGRAM = "6EF8rrecthR5Dkzon8Nwu78hRvfCKubJ14M5uBEwF6P"
WSOL = "So11111111111111111111111111111111111111112"
os.makedirs(OUT, exist_ok=True)


def files(table, dd=None):
    """sorted parquet paths for a table; dd=None -> the local 2026-09_d01-12 date_dir; dd='ALL' -> every date_dir that has the table."""
    if dd == "ALL":
        return sorted(sum([glob.glob(f"{ROOT}/{d}/{table}/*.parquet") for d in ALL_DD], []))
    return sorted(glob.glob(f"{ROOT}/{dd or DD}/{table}/*.parquet"))


def txmeta_files():
    return sorted(glob.glob(f"{TXMETA_DIR}/*.parquet"))


def connect(mem="4GB", threads=4):
    os.makedirs(f"{PROJECT}/duckdb_tmp", exist_ok=True)
    con = duckdb.connect()
    con.execute(f"SET TimeZone='UTC'; SET temp_directory='{PROJECT}/duckdb_tmp'; SET memory_limit='{mem}'; SET threads={threads}; SET preserve_insertion_order=false")
    return con


class Tee:
    """write to stdout and to out/improvements/<name>.txt (flushing)."""
    def __init__(self, name):
        self.f = open(f"{OUT}/{name}.txt", "w"); self.t0 = time.time()
        self.p(f"# {name}   started {time.strftime('%Y-%m-%d %H:%M:%S UTC', time.gmtime())}")
    def p(self, *a):
        s = " ".join(str(x) for x in a)
        print(s, flush=True); self.f.write(s + "\n"); self.f.flush()
    def df(self, d, max_rows=60):
        import pandas as pd
        with pd.option_context("display.width", 250, "display.max_columns", 40, "display.max_colwidth", 70, "display.float_format", lambda x: f"{x:,.6g}"):
            self.p(d.head(max_rows).to_string(index=False) if hasattr(d, "to_string") else str(d))
    def q(self, con, sql, max_rows=60, title=None):
        if title: self.p(title)
        d = con.execute(sql).fetchdf(); self.df(d, max_rows); self.p(""); return d
    def verdict(self, item, verdict, headline):
        """verdict in {MATERIAL, MINOR, NOT_MATERIAL, REFUTED, INCONCLUSIVE, NOT_TESTABLE}; appended to out/improvements/verdicts.jsonl"""
        self.p(f"\n>>> VERDICT {item}: {verdict} -- {headline}")
        with open(f"{OUT}/verdicts.jsonl", "a") as g:
            g.write(json.dumps({"item": item, "verdict": verdict, "headline": headline, "t": time.strftime('%Y-%m-%d %H:%M:%S')}) + "\n")
    def close(self):
        self.p(f"\n# finished in {time.time() - self.t0:.0f}s"); self.f.close()


def coverage(tee, con, table_sql, label, tcol="block_time"):
    """H2-style coverage line: n files unknown here, rows, min/max time."""
    r = con.execute(f"SELECT count(*), min({tcol}), max({tcol}) FROM {table_sql}").fetchone()
    tee.p(f"  [coverage] {label}: rows {r[0]:,}  {r[1]} -> {r[2]}")
    return r
