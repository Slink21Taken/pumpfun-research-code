#!/usr/bin/env python3
"""val12_blocks.py -- Round 5, section 15 step 4: the ORIGINAL validation_diag/val12_cross_launchpad.py (#24 creator overlap with Meteora-init wallets, #25 graduate mint/pool in program events, #27 clone launches)
run on the holdout blocks B08..B12, now that the program table exists locally for 2026-09-13 -> 10-08 (downloads of 2026-12-08).  The script is NOT edited; it is executed with runpy after val_common is patched in memory:
  V.ROOT -> a staging root out/suite/val12_stage/<block>/ whose 2026-09_d01-12/program holds symlinks to the REAL SEP program files (reference, unchanged) and whose 2026-10_d01-12/program holds symlinks to the program
           files that overlap the block (the script reads the 'OCT' program folder by that hard-coded name);
  V.WINDOWS['OCT'] = (block start, block end): the script's OCT window is then [block start, block start + 4.12 d] (the SEP program-comparable length, as in the original);
  V.tfiles(table, 'OCT') -> every create/trade/graduate file overlapping the block (all date_dirs); 'SEP' unchanged;  V.connect -> 4 GB / 3 threads (user's rule; the original asked for 8 GB / 8);  V.OUT -> out/suite/blocks_val12/<block>/.
B07 is not run (it contains the SEP reference window).  Judging: the script's own val_common2 rules (OCT column = the block).  Labels across B08..B12 with the A2 rules (claims_suite/val12_labels.py).
Resources: one block at a time, nice."""
import sys, os, glob, json, runpy
import pandas as pd, duckdb
PROJ = "."; sys.path.insert(0, f"{PROJ}/validation_diag"); sys.path.insert(0, f"{PROJ}/improvements_diag"); sys.path.insert(0, PROJ)
blk = sys.argv[1]
STARTS = {"B08": "2026-09-13", "B09": "2026-09-18", "B10": "2026-09-23", "B11": "2026-09-28", "B12": "2026-10-03"}; END = {"B08": "2026-09-18", "B09": "2026-09-23", "B10": "2026-09-28", "B11": "2026-10-03", "B12": "2026-10-08"}
t0, t1 = pd.Timestamp(STARTS[blk], tz="UTC"), pd.Timestamp(END[blk], tz="UTC") - pd.Timedelta(seconds=1)
import val_common as V
import imp_common as C
REAL = V.ROOT
# program file ranges (cached)
cp = f"{PROJ}/out/suite/program_ranges.json"
if os.path.exists(cp): PR = json.load(open(cp))
else:
    con = duckdb.connect(); con.execute("SET TimeZone='UTC'; SET threads=2; SET memory_limit='2GB'"); PR = {}
    for f in sorted(glob.glob(f"{REAL}/*/program/*.parquet")):
        x = con.execute(f"SELECT min(block_time), max(block_time) FROM read_parquet('{f}')").fetchone(); PR[f] = [str(x[0]), str(x[1])]
    json.dump(PR, open(cp, "w"), indent=0)
ST = f"{PROJ}/out/suite/val12_stage/{blk}"
for sub, files in (("2026-09_d01-12/program", sorted(glob.glob(f"{REAL}/2026-09_d01-12/program/*.parquet"))),
                   ("2026-10_d01-12/program", sorted(f for f, (a, b) in PR.items() if pd.Timestamp(b) >= t0 and pd.Timestamp(a) <= t1))):
    d = f"{ST}/{sub}"; os.makedirs(d, exist_ok=True)
    for f in files:
        l = f"{d}/{os.path.basename(f)}"
        if not os.path.lexists(l): os.symlink(os.path.abspath(f), l)
man = pd.read_csv(f"{PROJ}/out/improvements/coverage_manifest.csv", parse_dates=["tmin", "tmax"])
path_of = {}
for f in glob.glob(f"{REAL}/*/*/*.parquet"): path_of.setdefault((f.split("/")[-2], os.path.basename(f)), f)
def tfiles(table, label):
    if label != "OCT":   # val_common.tfiles builds paths from its module-global ROOT, which is redirected below -> resolve SEP/AUG against the REAL root here (same date_dir map as val_common.tfiles)
        dd = {"SEP": "2026-09_d01-12", "AUG": "2026-08_d13-24"}[label]; return sorted(glob.glob(f"{REAL}/{dd}/{table}/*.parquet"))
    m = man[(man.table == table) & (man.tmax >= t0) & (man.tmin <= t1)]
    return sorted(path_of[(table, r.file)] for r in m.itertuples() if (table, r.file) in path_of)
V.tfiles = tfiles; V.ROOT = ST; V.WINDOWS["OCT"] = [t0.strftime("%Y-%m-%d %H:%M:%S+00"), t1.strftime("%Y-%m-%d %H:%M:%S+00")]
V.OUT = f"{PROJ}/out/suite/blocks_val12/{blk}"; os.makedirs(V.OUT, exist_ok=True)
V.connect = lambda mem="4GB", threads=3: C.connect("4GB", 3)
print(f"# val12_blocks {blk}: OCT := {V.WINDOWS['OCT']}; program files staged: SEP {len(os.listdir(f'{ST}/2026-09_d01-12/program'))}, block {len(os.listdir(f'{ST}/2026-10_d01-12/program'))}; out {V.OUT}", flush=True)
sys.argv = [f"{PROJ}/validation_diag/val12_cross_launchpad.py"]; runpy.run_path(sys.argv[0], run_name="__main__")
