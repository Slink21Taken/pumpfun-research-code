#!/usr/bin/env python3
"""
val_common.py -- helpers for the cross-window VALIDATION diagnostics (2026-12-08): do the main findings from the Sep 1-12 work hold in an August and an October window?
READ-ONLY; imports the existing improvements_diag/imp_common.py unchanged; outputs go to out/validation/.  Simple diagnostics only (stayed / drifted), not full re-runs.
"""
import glob, os, sys, time, json
sys.path.insert(0, "./improvements_diag")
import imp_common as C

PROJECT = C.PROJECT; ROOT = C.ROOT; WSOL = C.WSOL; PUMP = C.PUMP_PROGRAM
OUT = f"{PROJECT}/out/validation"; os.makedirs(OUT, exist_ok=True)
AGENT = "BwWK17cbHxwWBKZkUYvzxLcNQ1YVyaFezduWbtm2de6s"
# txmeta / program per date_dir (Sep txmeta lives in the hub root, Oct was downloaded into root 1 by download_hf_tables.py)
TXMETA = {"SEP": sorted(glob.glob(f"{PROJECT}/hf_cache/hub/datasets--Slinky21--Pumpfun_v2_dataset/snapshots/*/p01_2026-08_to_2026-11/2026-09_d01-12/txmeta/*.parquet")),
          "OCT": sorted(glob.glob(f"{ROOT}/2026-10_d01-12/txmeta/*.parquet")), "AUG": sorted(glob.glob(f"{ROOT}/2026-08_d13-24/txmeta/*.parquet"))}
# windows are set after the coverage check (val00): (date_dir, start, end) in UTC; same ~4.9-day length for comparability
WINDOWS = json.load(open(f"{OUT}/windows.json")) if os.path.exists(f"{OUT}/windows.json") else {}


def tfiles(table, label):
    dd = {"SEP": "2026-09_d01-12", "AUG": "2026-08_d13-24", "OCT": "2026-10_d01-12"}[label]
    return sorted(glob.glob(f"{ROOT}/{dd}/{table}/*.parquet"))


def connect(mem="6GB", threads=6):
    return C.connect(mem, threads)


class Tee:
    def __init__(self, name):
        self.f = open(f"{OUT}/{name}.txt", "w"); self.t0 = time.time()
        self.p(f"# {name}   started {time.strftime('%Y-%m-%d %H:%M:%S UTC', time.gmtime())}")
    def p(self, *a):
        s = " ".join(str(x) for x in a); print(s, flush=True); self.f.write(s + "\n"); self.f.flush()
    def df(self, d, max_rows=60):
        import pandas as pd
        with pd.option_context("display.width", 250, "display.max_columns", 40, "display.max_colwidth", 60, "display.float_format", lambda x: f"{x:,.6g}"):
            self.p(d.head(max_rows).to_string(index=False))
    def verdict(self, item, verdict, headline):
        self.p(f"\n>>> {item}: {verdict} -- {headline}")
        with open(f"{OUT}/verdicts.jsonl", "a") as g: g.write(json.dumps({"item": item, "verdict": verdict, "headline": headline, "t": time.strftime('%Y-%m-%d %H:%M:%S')}) + "\n")
    def close(self): self.p(f"\n# finished in {time.time() - self.t0:.0f}s"); self.f.close()


import pandas as pd
WINDOWS = json.load(open(f"{OUT}/windows.json"))
LABELS = ("SEP", "AUG", "OCT")
COHORT_HOURS = 6   # launch cohorts are created in [start, end - 6 h] so every launch has a 6 h follow-up inside the window


def win_files(con, table, label, t0=None, t1=None):
    """parquet files of a table (in the label's date_dir) that overlap [t0, t1] (default: the label's window)."""
    t0 = t0 or WINDOWS[label][0]; t1 = t1 or WINDOWS[label][1]; keep = []
    for f in tfiles(table, label):
        r = con.execute(f"SELECT min(block_time), max(block_time) FROM read_parquet('{f}')").fetchone()
        if r[0] is not None and r[1] >= pd.Timestamp(t0) and r[0] <= pd.Timestamp(t1): keep.append(f)
    return keep


def cohort_end(label):
    return (pd.Timestamp(WINDOWS[label][1]) - pd.Timedelta(hours=COHORT_HOURS)).strftime("%Y-%m-%d %H:%M:%S+00")


def judge(vals, tol_rel=0.25, tol_abs=0.0, ref="SEP"):
    """pre-declared rule: a metric STAYED in a window if |x - ref| <= max(tol_rel * |ref|, tol_abs); otherwise DRIFTED (with direction)."""
    out = {}
    for k, v in vals.items():
        if k == ref or v is None or vals[ref] is None or v != v or vals[ref] != vals[ref]: continue
        d = v - vals[ref]; out[k] = "stayed" if abs(d) <= max(tol_rel * abs(vals[ref]), tol_abs) else ("DRIFTED up" if d > 0 else "DRIFTED down")
    return out
