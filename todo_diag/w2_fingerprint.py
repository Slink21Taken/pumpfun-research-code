#!/usr/bin/env python3
"""w2_fingerprint.py -- FULL re-run of N1 (#3 platform fee temperature vs graduation) and N2 (#5 tip routing) with the ORIGINAL functions
fingerprint.idea_3_fee_temperature / fingerprint.idea_5_tip_routing and the ORIGINAL idea3_grad_join.main() (only the HF loader of graduate rows is replaced by a local read of the same columns with the same dropna/drop_duplicates).
  mode sepgate : SEP reference gate.  (a) idea_3 on the first 2.0 days of SEP mints (48 chunks), per-mint equality vs the stored out/idea3_fee_temperature.parquet;
                 (b) idea3_grad_join.main() on the FULL stored SEP parquet (reproduces the logged correlations);
                 (c) idea_5 on all SEP txmeta rows that carry a tip_wallet (idea_5 only reads rows with tip_wallet IS NOT NULL -> identical result, far smaller table).
  mode oct2    : W2 (the 4 OCT2 txmeta files, create, graduate staged under out/todo/stage/OCT2): idea_3, grad-join, idea_5.
Resource rule: one process, DuckDB 4 GB / 4 threads, chunk workers 1 GB each (<= 4 parallel)."""
import sys, glob, time, os, io, contextlib, argparse
sys.path.insert(0, "."); sys.path.insert(0, "./validation_diag")
from pathlib import Path
import duckdb, pandas as pd, pyarrow.parquet as pq
import fingerprint as F
import idea3_grad_join as G
import concurrent.futures as _cf
_PAR = int(os.environ.get("W2_PAR", "1"))   # chunk workers in parallel (original: min(4, n_chunks)); results do not depend on parallelism
F.ThreadPoolExecutor = lambda max_workers=None, **kw: _cf.ThreadPoolExecutor(max_workers=min(_PAR, max_workers or _PAR), **kw)
ap = argparse.ArgumentParser(); ap.add_argument("mode", choices=["sepgate", "sepgate2", "oct2"]); ap.add_argument("--chunk-sec", type=int, default=3600); a = ap.parse_args()
PROJ = "."; ROOTG = glob.glob(f"{PROJ}/hf_cache/datasets--Slinky21--Pumpfun_v2_dataset/snapshots/*/p01_2026-08_to_2026-11")[0]
SEPTX = sorted(glob.glob(f"{PROJ}/hf_cache/hub/datasets--Slinky21--Pumpfun_v2_dataset/snapshots/*/p01_2026-08_to_2026-11/2026-09_d01-12/txmeta/*.parquet"))
OUTD = Path(f"{PROJ}/out/todo/w2_runs/fp_{a.mode}"); OUTD.mkdir(parents=True, exist_ok=True)
LOG = open(f"{PROJ}/out/todo/w2_fingerprint_{a.mode}.txt", "w")
def P(*x):
    s = " ".join(str(i) for i in x); print(s, flush=True); LOG.write(s + "\n"); LOG.flush()
def cap(fn, *args, **kw):
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf): r = fn(*args, **kw)
    P(buf.getvalue()); return r
def new_con():
    con = duckdb.connect(); con.execute("SET TimeZone='UTC'; SET memory_limit='4GB'; SET threads=4; SET preserve_insertion_order=false; SET temp_directory='./duckdb_tmp'"); return con
def load_create(files):
    df = pd.concat([pq.read_table(f, columns=["mint", "event_ts"]).to_pandas() for f in sorted(files)], ignore_index=True)
    return df.dropna(subset=["mint"]).drop_duplicates(subset=["mint"])
def graduate_loader_factory(files):
    def loader(repo_id, date_dir):
        dfs = [pq.read_table(f, columns=["mint", "event_ts"]).to_pandas() for f in sorted(files)]
        full = pd.concat(dfs, ignore_index=True).dropna(subset=["mint"]).drop_duplicates(subset=["mint"]).rename(columns={"event_ts": "graduate_event_ts"})
        print(f"[local graduate loader] {len(full):,} mint->graduate_event_ts rows from {len(dfs)} graduate file(s)"); return full
    return loader
def run_gradjoin(parquet, files, outdir):
    G.load_graduate_event_ts = graduate_loader_factory(files)
    sys.argv = ["idea3_grad_join.py", "--date-dir", "local", "--fee-temp-parquet", str(parquet), "--out-dir", str(outdir)]
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf): G.main()
    P(buf.getvalue())
P(f"# w2_fingerprint mode={a.mode}  {time.strftime('%Y-%m-%d %H:%M:%S UTC', time.gmtime())}")
if a.mode in ("sepgate", "sepgate2"):
    orig = f"{PROJ}/out/idea3_fee_temperature.parquet"
    if a.mode == "sepgate":
      P("\n######## (b) idea3_grad_join.main() on the FULL stored SEP fee-temperature parquet (original code; local graduate files) ########")
      sepgrad = sorted(glob.glob(f"{ROOTG}/2026-09_d01-12/graduate/*.parquet"))
      run_gradjoin(orig, sepgrad, OUTD)
    P("\n######## (a) idea_3_fee_temperature on the first 2.0 days of SEP mints: per-mint equality vs the stored output ########")
    con = new_con(); cdf = load_create(sorted(glob.glob(f"{ROOTG}/2026-09_d01-12/create/*.parquet")))
    o = duckdb.connect().execute(f"SELECT min(launch_time), max(launch_time) FROM read_parquet('{orig}')").fetchone()
    lo = pd.Timestamp(o[0]).tz_convert("UTC"); hi = lo + pd.Timedelta(hours=48 if a.mode == "sepgate" else 4)
    cdf["event_ts"] = pd.to_datetime(cdf["event_ts"], utc=True); sub = cdf[(cdf.event_ts >= lo) & (cdf.event_ts <= hi)]
    P(f"SEP create mints {len(cdf):,}; stored output first launch {lo}; gate subset: mints with event_ts in [{lo}, {hi}] = {len(sub):,}")
    con.register("sub_df", sub); con.execute("CREATE TABLE create_event_ts AS SELECT * FROM sub_df")
    t0 = lo - pd.Timedelta(seconds=900); t1 = hi + pd.Timedelta(seconds=900)
    con.execute(f"""CREATE TABLE tx_meta_events AS SELECT block_time, priority_fee, compute_unit_price FROM read_parquet({SEPTX!r}) WHERE block_time BETWEEN TIMESTAMPTZ '{t0}' AND TIMESTAMPTZ '{t1}'""")
    P(f"txmeta rows loaded (window +-900 s): {con.execute('SELECT count(*) FROM tx_meta_events').fetchone()[0]:,}")
    ok = cap(F.idea_3_fee_temperature, con, F.FEE_TEMPERATURE_WINDOW_SEC, OUTD, int(os.environ.get("W2_MEM", "3")), a.chunk_sec)
    new = con.execute("SELECT * FROM idea3_fee_temperature").df(); old = duckdb.connect().execute(f"SELECT * FROM read_parquet('{orig}')").df()
    m = new.merge(old, on="mint", suffixes=("_new", "_old"))
    P(f"\nGATE (a): new mints {len(new):,}; matched in stored output {len(m):,}")
    for c in ("n_platform_tx_in_window", "median_priority_fee", "p90_priority_fee", "median_cu_price", "p90_cu_price"):
        d = (m[c + "_new"] - m[c + "_old"]).abs(); rel = (d / m[c + "_old"].abs().clip(lower=1))
        P(f"  {c}: exactly equal {(d == 0).mean():.6f} of {len(m):,}; max abs diff {d.max():.4g}; max rel diff {rel.max():.3g}")
    if a.mode == "sepgate2": LOG.close(); sys.exit(0)
    P("\n######## (c) idea_5_tip_routing on SEP (tip rows only) ########")
    con5 = new_con()
    con5.execute(f"""CREATE TABLE tx_meta_events AS SELECT block_time, tip_wallet, tip_provider, first_signer FROM read_parquet({SEPTX!r}) WHERE tip_wallet IS NOT NULL""")
    P(f"SEP txmeta rows with a tip_wallet: {con5.execute('SELECT count(*) FROM tx_meta_events').fetchone()[0]:,}; distinct tip_wallets {con5.execute('SELECT count(DISTINCT tip_wallet) FROM tx_meta_events').fetchone()[0]:,}")
    cap(F.idea_5_tip_routing, con5, 100)
else:
    S = f"{PROJ}/out/todo/stage/OCT2"
    txf = sorted(glob.glob(f"{S}/txmeta/*.parquet")); crf = sorted(glob.glob(f"{S}/create/*.parquet")); grf = sorted(glob.glob(f"{S}/graduate/*.parquet"))
    con = new_con(); cdf = load_create(crf); con.register("c_df", cdf); con.execute("CREATE TABLE create_event_ts AS SELECT * FROM c_df")
    con.execute(f"CREATE TABLE tx_meta_events AS SELECT block_time, priority_fee, compute_unit_price, tip_wallet, tip_provider, first_signer FROM read_parquet({txf!r})")
    r = con.execute("SELECT count(*), min(block_time), max(block_time), count(tip_wallet), count(DISTINCT tip_wallet) FROM tx_meta_events").fetchone()
    P(f"OCT2 txmeta rows {r[0]:,}; {r[1]} .. {r[2]}; with tip_wallet {r[3]:,} ({r[4]:,} distinct); create mints {len(cdf):,}")
    cap(F.idea_3_fee_temperature, con, F.FEE_TEMPERATURE_WINDOW_SEC, OUTD, int(os.environ.get("W2_MEM", "3")), a.chunk_sec)
    con.execute(f"COPY idea3_fee_temperature TO '{OUTD}/idea3_fee_temperature.parquet' (FORMAT PARQUET)")
    P("\n######## idea3_grad_join.main() on the OCT2 fee-temperature table ########")
    run_gradjoin(f"{OUTD}/idea3_fee_temperature.parquet", grf, OUTD)
    P("\n######## sensitivity: excluding edge mints (window not fully covered by txmeta) ########")
    j = duckdb.connect().execute(f"SELECT * FROM read_parquet('{OUTD}/idea3_graduation_join.parquet')").df()
    tmin, tmax = pd.Timestamp(r[1]), pd.Timestamp(r[2]); lt = pd.to_datetime(j.launch_time, utc=True)
    keep = (lt >= tmin + pd.Timedelta(seconds=300)) & (lt <= tmax - pd.Timedelta(seconds=300)); j2 = j[keep]
    P(f"mints {len(j):,}; interior (>= 300 s from either txmeta edge) {len(j2):,}; graduation rate all {j.is_graduated.mean():.5f}, interior {j2.is_graduated.mean():.5f}")
    for c in ("median_priority_fee", "median_cu_price", "n_platform_tx_in_window"):
        x = j2[[c, "is_graduated"]].dropna(); P(f"  interior corr(is_graduated, {c}) = {x[c].astype(float).corr(x.is_graduated.astype(float)):.6f}  (n={len(x):,})")
    P("\n######## idea_5_tip_routing on OCT2 ########")
    cap(F.idea_5_tip_routing, con, 100)
LOG.close()
