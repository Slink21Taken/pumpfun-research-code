#!/usr/bin/env python3
"""run_blocks.py -- Round 5, Part 2 (extended_validation.txt section 11, amendment A2): run an ORIGINAL validation script (validation_diag/valNN_*.py) unmodified on the 12 five-day blocks
instead of its three windows.  The script is executed with runpy after val_common has been patched IN MEMORY:
    V.LABELS  = ("SEP", "B01", ..., "B12")      SEP stays the reference window (2026-09-07 16:30 -> 09-12 15:04); every block is judged against it by the unchanged val_common2 rules
    V.WINDOWS = SEP + the 12 blocks             V.tfiles = files of a table that overlap the block (all date_dirs; ranges from out/improvements/coverage_manifest.csv; txmeta ranges cached)
    V.TXMETA  = txmeta files overlapping each label;  V.OUT = out/suite/blocks/<script>/;  V.connect = 4 GB / 3 threads (user's resource rule)
Usage: venv/bin/python -I claims_suite/run_blocks.py validation_diag/val10_timing_grad_nonswap.py [--blocks SEP,B07,B08]   (default: all 12)
BLOCKS (A2): B01 [08-09,08-14) B02 [08-14,08-19) B03 [08-19,08-24) B04 [08-24,08-29) B05 [08-29,09-03) B06 [09-03,09-08) B07 [09-08,09-13) | holdout B08 [09-13,09-18) B09 [09-18,09-23) B10 [09-23,09-28) B11 [09-28,10-03) B12 [10-03,10-08)."""
import sys, os, json, glob, runpy, argparse
import pandas as pd
PROJ = "."; sys.path.insert(0, f"{PROJ}/validation_diag")
ap = argparse.ArgumentParser(); ap.add_argument("script"); ap.add_argument("--blocks", default="all"); ap.add_argument("--pair", default=None, help="X,Y: for scripts that hard-code the columns SEP/AUG/OCT: AUG := block X, OCT := block Y"); a = ap.parse_args()
import val_common as V
STARTS = ["2026-08-09", "2026-08-14", "2026-08-19", "2026-08-24", "2026-08-29", "2026-09-03", "2026-09-08", "2026-09-13", "2026-09-18", "2026-09-23", "2026-09-28", "2026-10-03", "2026-10-08"]
BLOCKS = {f"B{i+1:02d}": [f"{STARTS[i]} 00:00:00+00", (pd.Timestamp(STARTS[i + 1], tz="UTC") - pd.Timedelta(seconds=1)).strftime("%Y-%m-%d %H:%M:%S+00")] for i in range(12)}
if os.environ.get("SUITE_GRID") == "12h":   # 2026-12-09, section 15 step 4 (A2 break-localization panel): 12-hour UTC bins H001..H120 from 2026-08-09 00:00 instead of the 5-day blocks; unset = unchanged
    _t0 = pd.Timestamp("2026-08-09", tz="UTC")
    BLOCKS = {f"H{i+1:03d}": [(_t0 + pd.Timedelta(hours=12 * i)).strftime("%Y-%m-%d %H:%M:%S+00"), (_t0 + pd.Timedelta(hours=12 * (i + 1)) - pd.Timedelta(seconds=1)).strftime("%Y-%m-%d %H:%M:%S+00")] for i in range(120)}
labels = list(BLOCKS) if a.blocks == "all" else [b for b in a.blocks.split(",") if b != "SEP"]
ref = dict(V.WINDOWS)["SEP"]; V.WINDOWS = {"SEP": ref, **{b: BLOCKS[b] for b in labels}}; V.LABELS = tuple(["SEP"] + labels)
SROOT = os.environ.get("SUITE_OUT_ROOT", f"{PROJ}/out/suite"); STAGE = os.environ.get("SUITE_STAGE")   # 2026-12-09 (step 1D masked reruns): optional output root and staged (masked) copies of trade/create/graduate; unset = unchanged behaviour
name = os.path.basename(a.script).replace(".py", ""); V.OUT = f"{SROOT}/blocks/{name}"
if a.pair:   # pair mode (A2 addendum): AUG := first block, OCT := second block, so scripts with hard-coded SEP/AUG/OCT columns run unmodified; output dir per pair
    x, y = a.pair.split(","); V.WINDOWS = {"SEP": ref, "AUG": BLOCKS[x], "OCT": BLOCKS[y]}; V.LABELS = ("SEP", "AUG", "OCT"); V.OUT = f"{SROOT}/blocks_pair/{name}/{x}_{y}"
os.makedirs(V.OUT, exist_ok=True)
if name == "val14_fingerprints" and not os.path.exists(f"{V.OUT}/val07_groups.csv"):   # val14 reads val07's output ONLY for one informational "extra" text line (line 117); an empty file with the header blanks that line, no metric is affected (A2 addendum, D40)
    open(f"{V.OUT}/val07_groups.csv", "w").write("window,groups_per_day\n")
man = pd.read_csv(f"{PROJ}/out/improvements/coverage_manifest.csv", parse_dates=["tmin", "tmax"])
ROOT1 = V.ROOT; HUB = glob.glob(f"{PROJ}/hf_cache/hub/datasets--Slinky21--Pumpfun_v2_dataset/snapshots/*/p01_2026-08_to_2026-11")[0]
path_of = {}
for root in (ROOT1, HUB):
    for f in glob.glob(f"{root}/*/*/*.parquet"): path_of.setdefault((f.split("/")[-2], os.path.basename(f)), f)
def overlap(t0, t1, a0, a1): return a1 >= pd.Timestamp(t0) and a0 <= pd.Timestamp(t1)
def tx_ranges():
    cp = f"{PROJ}/out/suite/txmeta_ranges.json"
    if os.path.exists(cp): return json.load(open(cp))
    import duckdb; con = duckdb.connect(); con.execute("SET TimeZone='UTC'; SET threads=2; SET memory_limit='2GB'"); r = {}
    for (tab, nm), f in path_of.items():
        if tab == "txmeta": x = con.execute(f"SELECT min(block_time), max(block_time) FROM read_parquet('{f}')").fetchone(); r[f] = [str(x[0]), str(x[1])]
    json.dump(r, open(cp, "w")); return r
def tfiles(table, label):
    t0, t1 = V.WINDOWS[label]; out = []
    if table == "txmeta":
        for f, (a0, a1) in tx_ranges().items():
            if overlap(t0, t1, pd.Timestamp(a0), pd.Timestamp(a1)):
                stx = os.environ.get("SUITE_STAGE_TX")   # 2026-12-12 (21.2 S1): staged copies of txmeta with the c1g mask rows removed; unset = unchanged behaviour
                if stx: f = f"{stx}/{os.path.basename(f)}"; assert os.path.exists(f), f
                out.append(f)
        return sorted(out)
    m = man[man.table == table]
    for _, r in m.iterrows():
        if overlap(t0, t1, r.tmin, r.tmax):
            if STAGE and table in ("trade", "create", "graduate"):
                sf = f"{STAGE}/{table}/{r.file}"
                if not os.path.exists(sf): raise FileNotFoundError(f"staged file missing: {sf}")
                out.append(sf); continue
            for (tab, nm), f in path_of.items():
                if tab == table and nm == r.file: out.append(f); break
    return sorted(out)
V.tfiles = tfiles; V.TXMETA = {lab: tfiles("txmeta", lab) for lab in V.LABELS}
import imp_common as _C
V.connect = lambda mem="4GB", threads=3: _C.connect("4GB", 3)
print(f"# run_blocks {name}: labels {V.LABELS}; out {V.OUT}; stage {STAGE or 'none (original files)'}; txmeta files per label " + ", ".join(f"{k}:{len(v)}" for k, v in V.TXMETA.items()), flush=True)
sys.argv = [a.script]; runpy.run_path(a.script, run_name="__main__")
