#!/usr/bin/env python3
"""d1_stage_mask.py -- Round 5, step 1D sensitivity reruns (declared in extended_validation.txt section 12 on 2026-12-09 BEFORE it was run).
Builds the DROPOUT MASK from c1g and writes MASKED staging copies of the trade / create / graduate files that overlap the rerun labels, so the ORIGINAL validation scripts can be re-run on data with the
partially-collected periods removed (claims_suite/run_blocks.py with SUITE_STAGE / SUITE_OUT_ROOT; scripts unmodified).
MASK (declared): every 150-slot bin that c1g marks DROPOUT (occ < baseline - 0.10, any run length) or EMPTY (no event row), widened by ONE bin on each side.  Rows are removed by SLOT (bin = slot // 150);
  rows with a NULL slot are kept.  The manifest file-holes (> 30 min) stay as they are (the block validity rule already handles them).
LABELS rerun: SEP (reference), B04 (early block, most empty bins outside B06), B07 (SEP-aligned control), B08 (the only unseen holdout block), B09 (the worst dropout block, 3.8% estimated row loss).
LIMITATION (stated before the result): removing rows truncates follow-up windows that cross a masked bin (a graduation inside a masked bin is then missing for a launch created before it) -- the same
  distortion the dropout itself causes, but now explicit; it is a sensitivity analysis, not a repair.
Output: out/coverage/masked_stage/<table>/<file> (temporary, deleted after the reruns), out/coverage/d1_mask_bins.parquet, d1_stage_mask.txt (row counts before / after per file)."""
import glob, os, time
import pandas as pd, duckdb
PROJ = "."; OUT = f"{PROJ}/out/coverage"; ST = f"{OUT}/masked_stage"
LOG = open(f"{OUT}/d1_stage_mask.txt", "w")
def P(*a):
    s = " ".join(str(x) for x in a); print(s, flush=True); LOG.write(s + "\n"); LOG.flush()
B = pd.read_parquet(f"{OUT}/c1g_bins.parquet"); bad = B.dropout | B.is_empty
m = bad | bad.shift(1, fill_value=False) | bad.shift(-1, fill_value=False)
M = B.loc[m, ["bin"]].copy(); M.to_parquet(f"{OUT}/d1_mask_bins.parquet", index=False)
P(f"# d1_stage_mask {time.strftime('%Y-%m-%d %H:%M:%S UTC', time.gmtime())}: mask bins {len(M):,} of {len(B):,} ({100*len(M)/len(B):.2f}%) = dropout {int(B.dropout.sum()):,} + empty {int(B.is_empty.sum()):,} + 1-bin guards")
WIN = {"SEP": ("2026-09-07 16:30:00+00", "2026-09-12 15:04:00+00"), "B04": ("2026-08-24", "2026-08-29"), "B07": ("2026-09-08", "2026-09-13"), "B08": ("2026-09-13", "2026-09-18"), "B09": ("2026-09-18", "2026-09-23")}
for k, (a, b) in WIN.items():
    g = B[(B.t_est >= pd.Timestamp(a, tz="UTC")) & (B.t_est < pd.Timestamp(b, tz="UTC"))]; mk = g.bin.isin(set(M.bin))
    P(f"  {k}: bins {len(g):,}, masked {int(mk.sum()):,} ({100*mk.mean():.2f}%), rows in masked bins {g[mk].rows.sum():,.0f} of {g.rows.sum():,.0f} ({100*g[mk].rows.sum()/g.rows.sum():.2f}%)")
man = pd.read_csv(f"{PROJ}/out/improvements/coverage_manifest.csv", parse_dates=["tmin", "tmax"]); man = man[man.table.isin(["trade", "create", "graduate"])]
roots = glob.glob(f"{PROJ}/hf_cache/datasets--Slinky21--Pumpfun_v2_dataset/snapshots/*/p01_2026-08_to_2026-11") + glob.glob(f"{PROJ}/hf_cache/hub/datasets--Slinky21--Pumpfun_v2_dataset/snapshots/*/p01_2026-08_to_2026-11")
path_of = {}
for root in roots:
    for f in glob.glob(f"{root}/*/*/*.parquet"): path_of.setdefault((f.split("/")[-2], os.path.basename(f)), f)
lo, hi = min(pd.Timestamp(a, tz="UTC") for a, _ in WIN.values()), max(pd.Timestamp(b, tz="UTC") for _, b in WIN.values())
def need(r): return any(r.tmax >= pd.Timestamp(a, tz="UTC") and r.tmin <= pd.Timestamp(b, tz="UTC") for a, b in WIN.values())
sel = man[[need(r) for r in man.itertuples()]]
P(f"files to stage: {len(sel)} (trade {int((sel.table=='trade').sum())}, create {int((sel.table=='create').sum())}, graduate {int((sel.table=='graduate').sum())})")
con = duckdb.connect(); con.execute(f"SET TimeZone='UTC'; SET memory_limit='3GB'; SET threads=3; SET temp_directory='{PROJ}/duckdb_tmp'; SET preserve_insertion_order=false")
con.execute(f"CREATE TABLE mb AS SELECT bin FROM read_parquet('{OUT}/d1_mask_bins.parquet')")
tot_in = tot_out = 0; fails = []
for r in sel.itertuples():
    src = path_of.get((r.table, r.file)); dst = f"{ST}/{r.table}/{r.file}"; os.makedirs(os.path.dirname(dst), exist_ok=True)
    if src is None: fails.append(r.file); P(f"WARNING: missing source {r.file} MISSING"); continue
    if not os.path.exists(dst):
        try:
            con.execute(f"COPY (SELECT * FROM read_parquet('{src}') WHERE slot IS NULL OR (slot // 150) NOT IN (SELECT bin FROM mb)) TO '{dst}.tmp' (FORMAT parquet, COMPRESSION zstd)"); os.replace(f"{dst}.tmp", dst)
        except Exception as e:
            fails.append(r.file); P(f"WARNING: failed {r.file}: {e}"); continue
    n0 = con.execute(f"SELECT count(*) FROM read_parquet('{src}')").fetchone()[0]; n1 = con.execute(f"SELECT count(*) FROM read_parquet('{dst}')").fetchone()[0]; tot_in += n0; tot_out += n1
    P(f"  {r.table:8s} {r.file:34s} rows {n0:>11,} -> {n1:>11,}  removed {n0-n1:>9,} ({100*(n0-n1)/max(n0,1):.2f}%)")
P(f"TOTAL rows {tot_in:,} -> {tot_out:,} (removed {100*(tot_in-tot_out)/max(tot_in,1):.2f}%); failures {len(fails)} {fails}")
P(f"# finished {time.strftime('%Y-%m-%d %H:%M:%S UTC', time.gmtime())}"); LOG.close()
