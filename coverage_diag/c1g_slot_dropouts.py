#!/usr/bin/env python3
"""c1g_slot_dropouts.py -- Round 5, Part 1, step 1C-4 (POST HOC; declared in extended_validation.txt section 12 on 2026-12-09 BEFORE it was run).
WHY: the census found its only event-family losses in ONE window (2026-09-18 05:22-05:52 UTC) and there they are WHOLE SLOTS (slot recall 0% next to slots with 100%): block-level dropout.
The minute-level dropout list of step 1A-2 (c1a2) only covers txmeta days of that time (Sep 1-12, Oct 1-8) and measures a different failure (txmeta row present, event row absent); it cannot see a
block that the collector skipped entirely, and it never looked at 2026-09-18.  This script measures block-level dropout over ALL 60 days from the corpus alone.
METHOD (all declared before the run):
  * slots seen = DISTINCT slot over trade U create U graduate (every manifest file; raw rows, no dedup needed for presence); per slot: min(block_time), rows (max over overlapping files of a table, summed over tables).
  * BINS of 150 consecutive slots (bin = slot // 150, ~60 s).  occ = slots seen / 150;  t = median block_time of the seen slots;  bins with 0 seen slots are EMPTY.
  * baseline = centered rolling median of occ over +-30 bins (61 bins, ~1 h), EMPTY bins excluded, >= 10 bins required.
  * DROPOUT BIN := occ < baseline - 0.10 ;  DROPOUT INTERVAL := >= 3 consecutive dropout bins (same length rule as c1a2's 3 minutes);  EMPTY runs are listed separately (short holes; > 30 min = the manifest holes).
  * lost rows per dropout bin (estimate) = (baseline - occ) * 150 * median rows per seen slot over the +-30 bins.
VALIDATION (declared): V1 the census episode 2026-09-18 05:22-05:46 must lie in a detected interval (else the detector is rejected);  V2 how many of the 8 c1a2 intervals overlap a c1g interval (descriptive: a
  different failure mode);  V3 the 27 census windows without whole-slot loss (c1f) must contain NO detected dropout bin inside their sampled slot range (a false-positive check; report any);
  V4 are the 190 missed truth signatures of the 09-18 window present in txmeta (Sep d13-24, ROOT1)?  (yes -> decoder loss, c1a2-type; no -> the whole block was not collected).
OUTPUT: out/coverage/c1g_slot_dropouts.txt, c1g_bins.parquet, c1g_dropout_intervals.csv, c1g_empty_runs.csv, c1g_by_block.csv; per-file cache out/coverage/c1g_cache/.
RESOURCES: one file at a time, DuckDB 3 GB / 3 threads (user's rule), reads only the slot and block_time columns."""
import glob, os, sys, time
import numpy as np, pandas as pd, duckdb
PROJ = "."; OUT = f"{PROJ}/out/coverage"; CACHE = f"{OUT}/c1g_cache"; os.makedirs(CACHE, exist_ok=True)
LOG = open(f"{OUT}/c1g_slot_dropouts.txt", "w")
def P(*a):
    s = " ".join(str(x) for x in a); print(s, flush=True); LOG.write(s + "\n"); LOG.flush()
con = duckdb.connect(); con.execute(f"SET TimeZone='UTC'; SET memory_limit='3GB'; SET threads=3; SET temp_directory='{PROJ}/duckdb_tmp'; SET preserve_insertion_order=false")
man = pd.read_csv(f"{PROJ}/out/improvements/coverage_manifest.csv", parse_dates=["tmin", "tmax"]); man = man[man.table.isin(["trade", "create", "graduate"])]
roots = glob.glob(f"{PROJ}/hf_cache/datasets--Slinky21--Pumpfun_v2_dataset/snapshots/*/p01_2026-08_to_2026-11") + glob.glob(f"{PROJ}/hf_cache/hub/datasets--Slinky21--Pumpfun_v2_dataset/snapshots/*/p01_2026-08_to_2026-11")
path_of = {}
for root in roots:
    for f in glob.glob(f"{root}/*/*/*.parquet"): path_of.setdefault((f.split("/")[-2], os.path.basename(f)), f)
P(f"# c1g_slot_dropouts {time.strftime('%Y-%m-%d %H:%M:%S UTC', time.gmtime())}: {len(man)} manifest files (trade/create/graduate)")
fails = []; t0 = time.time()
for i, r in enumerate(man.itertuples()):
    cp = f"{CACHE}/{r.file}"
    if os.path.exists(cp): continue
    f = path_of.get((r.table, r.file))
    if f is None: fails.append(r.file); P(f"WARNING: file not found locally: {r.file} MISSING"); continue
    try:
        con.execute(f"COPY (SELECT slot, min(block_time) AS bt, count(*) AS rows FROM read_parquet('{f}') WHERE slot IS NOT NULL GROUP BY slot) TO '{cp}.tmp' (FORMAT parquet)"); os.replace(f"{cp}.tmp", cp)
    except Exception as e:
        fails.append(r.file); P(f"WARNING: failed {r.file}: {e}")
    if i % 20 == 0: P(f"  {i + 1}/{len(man)} files ({time.time() - t0:.0f}s)")
P(f"per-file extraction done ({time.time() - t0:.0f}s); failures: {len(fails)} {fails}")
# union: per (table, slot) max rows over overlapping files, then sum over tables
parts = []
for tab in ("trade", "create", "graduate"):
    fs = [f"{CACHE}/{x}" for x in man[man.table == tab].file if os.path.exists(f"{CACHE}/{x}")]
    lst = ",".join(f"'{x}'" for x in fs)
    parts.append(f"SELECT '{tab}' AS tab, slot, min(bt) AS bt, max(rows) AS rows FROM read_parquet([{lst}]) GROUP BY slot")
S = con.execute(f"SELECT slot, min(bt) AS bt, sum(rows) AS rows FROM ({' UNION ALL '.join(parts)}) GROUP BY slot ORDER BY slot").df()
P(f"distinct slots seen: {len(S):,}; slot range {S.slot.min():,} .. {S.slot.max():,} ({S.slot.max() - S.slot.min() + 1:,} slots); time {S.bt.min()} .. {S.bt.max()}")
S["bin"] = S.slot // 150
B = S.groupby("bin").agg(seen=("slot", "size"), t=("bt", "median"), rows=("rows", "sum")).reset_index()
allb = pd.DataFrame({"bin": np.arange(B.bin.min(), B.bin.max() + 1)}); B = allb.merge(B, on="bin", how="left"); B["seen"] = B.seen.fillna(0).astype(int); B["rows"] = B.rows.fillna(0)
B["occ"] = B.seen / 150.0; B["is_empty"] = B.seen == 0
# the first and last bin are partial by construction: drop them
B = B.iloc[1:-1].reset_index(drop=True)
# time of EMPTY bins: interpolate on bin index (slot clock), for listing only
B["t"] = pd.to_datetime(B.t, utc=True); tsec = (B.t - pd.Timestamp("1970-01-01", tz="UTC")).dt.total_seconds(); B["t_est"] = pd.to_datetime(tsec.interpolate(limit_direction="both"), unit="s", utc=True)
occ_ne = B.occ.where(~B.is_empty)
B["baseline"] = occ_ne.rolling(61, center=True, min_periods=10).median()
B["rps"] = (B.rows / B.seen.replace(0, np.nan)).rolling(61, center=True, min_periods=10).median()
B["dropout"] = (~B.is_empty) & (B.occ < B.baseline - 0.10)
B["lost_rows_est"] = np.where(B.dropout, (B.baseline - B.occ) * 150 * B.rps, 0.0)
P(f"bins: {len(B):,} (150 slots each); EMPTY {int(B.is_empty.sum()):,}; baseline occupancy over non-empty bins: median {B.baseline.median():.4f}, p1 {B.baseline.quantile(.01):.4f}, p99 {B.baseline.quantile(.99):.4f}")
P(f"occupancy of non-empty bins: median {occ_ne.median():.4f}, p0.1 {occ_ne.quantile(.001):.4f}, p1 {occ_ne.quantile(.01):.4f}, p5 {occ_ne.quantile(.05):.4f}")
P(f"DROPOUT BINS (occ < baseline - 0.10): {int(B.dropout.sum()):,} = {100 * B.dropout.mean():.3f}% of bins")
def runs(mask):
    m = mask.values.astype(int); d = np.diff(np.r_[0, m, 0]); st = np.where(d == 1)[0]; en = np.where(d == -1)[0]; return list(zip(st, en))
iv = []
for a, b in runs(B.dropout):
    if b - a >= 3:
        g = B.iloc[a:b]; iv.append({"start": g.t_est.min(), "end": g.t_est.max() + pd.Timedelta(seconds=60), "bins": b - a, "mean_occ": g.occ.mean(), "baseline": g.baseline.mean(), "lost_rows_est": g.lost_rows_est.sum(),
                                    "slot_lo": int(g.bin.min() * 150), "slot_hi": int(g.bin.max() * 150 + 149)})
IV = pd.DataFrame(iv); IV.to_csv(f"{OUT}/c1g_dropout_intervals.csv", index=False)
er = []
for a, b in runs(B.is_empty):
    g = B.iloc[a:b]; er.append({"start": g.t_est.min(), "end": g.t_est.max() + pd.Timedelta(seconds=60), "bins": b - a, "slot_lo": int(g.bin.min() * 150), "slot_hi": int(g.bin.max() * 150 + 149)})
ER = pd.DataFrame(er); ER.to_csv(f"{OUT}/c1g_empty_runs.csv", index=False)
tot_rows = B.rows.sum()
P(f"\nDROPOUT INTERVALS (>= 3 consecutive dropout bins): {len(IV)}; total {int(IV.bins.sum()) if len(IV) else 0} bins (~minutes); estimated lost rows {IV.lost_rows_est.sum() if len(IV) else 0:,.0f} "
  f"= {100 * (IV.lost_rows_est.sum() if len(IV) else 0) / tot_rows:.4f}% of {tot_rows:,.0f} seen rows")
P(f"all dropout bins (incl. runs < 3): estimated lost rows {B.lost_rows_est.sum():,.0f} = {100 * B.lost_rows_est.sum() / tot_rows:.4f}% of seen rows")
with pd.option_context("display.width", 250, "display.max_rows", 200):
    if len(IV): P(IV.sort_values("start").to_string(index=False, float_format=lambda x: f"{x:,.3f}"))
P(f"\nEMPTY RUNS (no event row in any of 150-slot bins): {len(ER)}; >= 30 bins: {int((ER.bins >= 30).sum()) if len(ER) else 0} (the manifest holes); 3-29 bins: {int(((ER.bins >= 3) & (ER.bins < 30)).sum()) if len(ER) else 0}; 1-2 bins: {int((ER.bins < 3).sum()) if len(ER) else 0}")
with pd.option_context("display.width", 250, "display.max_rows", 200):
    if len(ER): P(ER[ER.bins >= 3].sort_values("start").to_string(index=False))
# per day and per block
B["day"] = B.t_est.dt.strftime("%Y-%m-%d")
D = B.groupby("day").agg(bins=("bin", "size"), is_empty=("is_empty", "sum"), dropout_bins=("dropout", "sum"), lost=("lost_rows_est", "sum"), rows=("rows", "sum")).reset_index(); D["lost_pct"] = 100 * D.lost / D.rows
P("\nPER DAY (bins, empty bins, dropout bins, estimated lost rows %):")
P(" ".join(f"{r.day[5:]}:{int(r.dropout_bins)}/{int(r.is_empty)}/{r.lost_pct:.2f}%" for r in D.itertuples()))
STARTS = ["2026-08-09", "2026-08-14", "2026-08-19", "2026-08-24", "2026-08-29", "2026-09-03", "2026-09-08", "2026-09-13", "2026-09-18", "2026-09-23", "2026-09-28", "2026-10-03", "2026-10-08"]
blk = []
for k in range(12):
    a, b = pd.Timestamp(STARTS[k], tz="UTC"), pd.Timestamp(STARTS[k + 1], tz="UTC"); g = B[(B.t_est >= a) & (B.t_est < b)]
    ivk = IV[(IV.start < b) & (IV.end > a)] if len(IV) else IV
    blk.append({"block": f"B{k + 1:02d}", "bins": len(g), "empty_bins": int(g.is_empty.sum()), "dropout_bins": int(g.dropout.sum()), "intervals": len(ivk), "interval_minutes": int(ivk.bins.sum()) if len(ivk) else 0,
                "lost_rows_est": g.lost_rows_est.sum(), "rows": g.rows.sum(), "lost_pct": 100 * g.lost_rows_est.sum() / max(g.rows.sum(), 1)})
BK = pd.DataFrame(blk); BK.to_csv(f"{OUT}/c1g_by_block.csv", index=False)
P("\nPER BLOCK (A2 blocks):"); P(BK.to_string(index=False, float_format=lambda x: f"{x:,.3f}"))
B.drop(columns=["day"]).to_parquet(f"{OUT}/c1g_bins.parquet", index=False)
# ---- validation
P("\nVALIDATION")
ep0, ep1 = pd.Timestamp("2026-09-18 05:22", tz="UTC"), pd.Timestamp("2026-09-18 05:46", tz="UTC")
hit = IV[(IV.start <= ep1) & (IV.end >= ep0)] if len(IV) else IV
cov = B[(B.t_est >= ep0) & (B.t_est <= ep1)]
P(f"V1 census episode 2026-09-18 05:22-05:46: overlapping intervals {len(hit)}; bins in the episode {len(cov)}, of which dropout {int(cov.dropout.sum())}, empty {int(cov.is_empty.sum())}; occ in episode {cov.occ.round(3).tolist()}")
P(f"   -> V1 {'PASS' if len(hit) else 'FAIL (detector rejected)'}")
if len(hit): P(hit.to_string(index=False))
c2 = pd.read_csv(f"{OUT}/c1a2_dropout_intervals.csv", parse_dates=["start", "end"]); ov = 0
for r in c2.itertuples():
    e = r.end + pd.Timedelta(minutes=1); o = IV[(IV.start <= e) & (IV.end >= r.start)] if len(IV) else IV; ovb = B[(B.t_est >= r.start) & (B.t_est < e)]
    ov += int(len(o) > 0); P(f"V2 c1a2 {r.start:%m-%d %H:%M}-{r.end:%H:%M} ({r.minutes} min, event-row share {r.share:.3f}): c1g intervals {len(o)}; bins {len(ovb)}, dropout {int(ovb.dropout.sum())}, empty {int(ovb.is_empty.sum())}, mean occ {ovb.occ.mean():.3f}")
P(f"V2 {ov} of {len(c2)} c1a2 (txmeta-row-without-event) intervals overlap a c1g (block-level) interval")
W = pd.read_csv(f"{OUT}/c1f_by_window.csv"); sl = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(f"{OUT}/census/slots_*.csv"))]); fp = []
for r in W[W.whole_slot_losses == 0].itertuples():
    s = sl[sl.wid == r.wid]; lo, hi = s.slot.min() // 150, s.slot.max() // 150; g = B[(B.bin >= lo) & (B.bin <= hi)]
    if g.dropout.any() or g.is_empty.any(): fp.append((r.wid, int(g.dropout.sum()), int(g.is_empty.sum())))
P(f"V3 census windows without whole-slot loss: {int((W.whole_slot_losses == 0).sum())}; windows whose slot range contains a dropout/empty bin: {len(fp)} {fp}")
# V4: are the 09-18 window's missed signatures in txmeta?
miss = pd.read_csv(f"{OUT}/census_missing.csv"); m18 = miss[miss.wid == "2026-09_d13-24_h00"]
txf = []
for f in sorted(glob.glob(f"{roots[0]}/2026-09_d13-24/txmeta/*.parquet")):
    r = con.execute(f"SELECT min(block_time), max(block_time) FROM read_parquet('{f}')").fetchone()
    if r[0] is not None and r[0] <= pd.Timestamp("2026-09-18 06:00", tz="UTC") and r[1] >= pd.Timestamp("2026-09-18 05:00", tz="UTC"): txf.append(f)
con.execute("SELECT 1").fetchall()
if txf:
    con.register("m18", m18[["signature", "slot"]]); lst = ",".join(f"'{x}'" for x in txf)
    q = con.execute(f"SELECT count(DISTINCT m.signature) FROM m18 m JOIN (SELECT signature FROM read_parquet([{lst}]) WHERE block_time BETWEEN '2026-09-18 05:00' AND '2026-09-18 06:00') t USING (signature)").fetchone()[0]
    ns = con.execute(f"SELECT count(DISTINCT slot) FROM read_parquet([{lst}]) WHERE slot IN (SELECT DISTINCT slot FROM m18)").fetchone()[0] if "slot" in con.execute(f"SELECT * FROM read_parquet('{txf[0]}') LIMIT 0").df().columns else None
    P(f"V4 missed truth signatures of the 09-18 window found in txmeta: {q} of {len(m18)} (txmeta files {len(txf)}); missed slots with any txmeta row: {ns} of {m18.slot.nunique()}")
else: P("V4 no txmeta file covers 2026-09-18 05:00-06:00 (NOT checked)")
P(f"\n# finished {time.strftime('%Y-%m-%d %H:%M:%S UTC', time.gmtime())}; extraction failures {len(fails)}"); LOG.close()
