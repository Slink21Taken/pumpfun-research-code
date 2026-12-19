#!/usr/bin/env python3
"""c1a_local.py -- Round 5, Part 1, step 1A (extended_validation.txt section 5.1): LOCAL internal-consistency check, no RPC.

For every txmeta file (Sep d01-12 in the hub cache root, Oct d01-12 in root 1; txmeta rows are all transactions that touch the pump program) take the DISTINCT transaction signatures and ask:
does at least one EVENT row (trade U create U graduate, same date_dir) exist for the signature?   Broken down by first_parent_program_discriminant (instruction class), by hour, and by
congestion bucket (number of txmeta signatures in the same slot).  Also: ingestion latency (ingested_at - block_time) of the trade table by hour.

IMPORTANT reading rule (declared before running): txmeta may contain FAILED transactions and NON-EVENT instructions; neither emits an event row.  So 'no event row' is an UPPER BOUND on the loss of the event tables,
not the loss itself.  The RPC census (step 1B/1C) separates failed / non-event / missed.

Output: out/coverage/c1a_internal_consistency.txt (log), out/coverage/c1a_cache/<file>.csv (per txmeta file, resumable), c1a_by_hour.csv, c1a_by_class.csv, c1a_by_density.csv.
Resources: nice, DuckDB 3 GB / 3 threads, one txmeta file at a time."""
import sys, glob, os, time
import duckdb, pandas as pd
PROJ = "."; OUT = f"{PROJ}/out/coverage"; os.makedirs(f"{OUT}/c1a_cache", exist_ok=True)
ROOT1 = glob.glob(f"{PROJ}/hf_cache/datasets--Slinky21--Pumpfun_v2_dataset/snapshots/*/p01_2026-08_to_2026-11")[0]
ROOT2 = glob.glob(f"{PROJ}/hf_cache/hub/datasets--Slinky21--Pumpfun_v2_dataset/snapshots/*/p01_2026-08_to_2026-11")[0]
LOG = open(f"{OUT}/c1a_internal_consistency.txt", "a")
def P(*a):
    s = " ".join(str(x) for x in a); print(s, flush=True); LOG.write(s + "\n"); LOG.flush()
con = duckdb.connect(); con.execute(f"SET TimeZone='UTC'; SET memory_limit='3GB'; SET threads=3; SET preserve_insertion_order=false; SET temp_directory='{PROJ}/duckdb_tmp'")
P(f"# c1a_local {time.strftime('%Y-%m-%d %H:%M:%S UTC', time.gmtime())}  (extended_validation.txt 5.1; frozen plan sha in out/ext/prereg_log.txt)")
jobs = []
for dd, root in (("2026-09_d01-12", ROOT2), ("2026-10_d01-12", ROOT1)):
    for f in sorted(glob.glob(f"{root}/{dd}/txmeta/*.parquet")): jobs.append((dd, f))
P(f"txmeta files: {len(jobs)}")
res_files = []
for dd, f in jobs:
    name = os.path.basename(f).replace(".parquet", ""); cp = f"{OUT}/c1a_cache/{name}.csv"; res_files.append(cp)
    if os.path.exists(cp): continue
    t_start = time.time()
    ev = {t: sorted(glob.glob(f"{ROOT1}/{dd}/{t}/*.parquet")) for t in ("trade", "create", "graduate")}
    r = con.execute(f"SELECT min(block_time), max(block_time), count(*) FROM read_parquet('{f}')").fetchone(); tmin, tmax, nrow = r
    lo, hi = f"{tmin} ", f"{tmax} "
    con.execute("DROP TABLE IF EXISTS ev"); con.execute("DROP TABLE IF EXISTS tm")
    con.execute(f"""CREATE TABLE ev AS SELECT DISTINCT signature FROM (
        SELECT signature, block_time FROM read_parquet({ev['trade']!r}) WHERE block_time BETWEEN TIMESTAMPTZ '{tmin}' - INTERVAL 300 SECOND AND TIMESTAMPTZ '{tmax}' + INTERVAL 300 SECOND
        UNION ALL SELECT signature, block_time FROM read_parquet({ev['create']!r}) WHERE block_time BETWEEN TIMESTAMPTZ '{tmin}' - INTERVAL 300 SECOND AND TIMESTAMPTZ '{tmax}' + INTERVAL 300 SECOND
        UNION ALL SELECT signature, block_time FROM read_parquet({ev['graduate']!r}) WHERE block_time BETWEEN TIMESTAMPTZ '{tmin}' - INTERVAL 300 SECOND AND TIMESTAMPTZ '{tmax}' + INTERVAL 300 SECOND)""")
    con.execute(f"""CREATE TABLE tm AS SELECT signature, any_value(first_parent_program_discriminant) d, min(block_time) bt, any_value(slot) slot
        FROM read_parquet('{f}') GROUP BY signature""")
    df = con.execute("""SELECT date_trunc('hour', bt) AS hour, coalesce(d, '(none)') AS disc,
               CASE WHEN ns = 1 THEN '1' WHEN ns <= 3 THEN '2-3' WHEN ns <= 7 THEN '4-7' ELSE '8+' END AS dens,
               count(*) AS n, sum(has::INT) AS k
        FROM (SELECT tm.*, (ev.signature IS NOT NULL) AS has, count(*) OVER (PARTITION BY tm.slot) AS ns FROM tm LEFT JOIN ev USING (signature))
        GROUP BY ALL""").df()
    # latency of the trade table inside the txmeta range (events side)
    lat = con.execute(f"""SELECT date_trunc('hour', block_time) AS hour, count(*) AS n_trade,
          quantile_cont(epoch(ingested_at) - epoch(block_time), 0.5) AS lat_p50, quantile_cont(epoch(ingested_at) - epoch(block_time), 0.99) AS lat_p99
        FROM read_parquet({ev['trade']!r}) WHERE block_time BETWEEN TIMESTAMPTZ '{tmin}' AND TIMESTAMPTZ '{tmax}' GROUP BY 1""").df()
    df = df.merge(lat, on="hour", how="left"); df["file"] = name; df["dd"] = dd
    df.to_csv(cp, index=False)
    P(f"  {name}: txmeta rows {nrow:,}, distinct signatures {df.n.sum():,}, with an event row {df.k.sum():,} ({100*df.k.sum()/df.n.sum():.2f}%)  [{time.time()-t_start:.0f}s]")
al = pd.concat([pd.read_csv(c) for c in res_files], ignore_index=True); al["hour"] = pd.to_datetime(al["hour"], utc=True)
# the first and last hour of each file are partial for txmeta; keep them but they are marked
P(f"\nALL: distinct txmeta signatures {al.n.sum():,}; with >=1 event row {al.k.sum():,} = {100*al.k.sum()/al.n.sum():.3f}%   ('no event row' = {100*(1-al.k.sum()/al.n.sum()):.3f}%, an UPPER BOUND on loss)")
g = al.groupby("disc").agg(n=("n", "sum"), k=("k", "sum")); g["share_with_event"] = g.k / g.n; g["share_of_txs"] = g.n / g.n.sum()
g = g.sort_values("n", ascending=False); g.to_csv(f"{OUT}/c1a_by_class.csv"); P("\nBY INSTRUCTION DISCRIMINANT (first parent instruction of the txmeta row; top 15):"); P(g.head(15).to_string(float_format=lambda x: f"{x:.4f}"))
d = al.groupby("dens").agg(n=("n", "sum"), k=("k", "sum")); d["share_with_event"] = d.k / d.n; d.to_csv(f"{OUT}/c1a_by_density.csv"); P("\nBY CONGESTION (txmeta signatures in the same slot):"); P(d.to_string(float_format=lambda x: f"{x:.4f}"))
h = al.groupby("hour").agg(n=("n", "sum"), k=("k", "sum"), lat_p50=("lat_p50", "first"), lat_p99=("lat_p99", "first")); h["share_with_event"] = h.k / h.n; h.to_csv(f"{OUT}/c1a_by_hour.csv")
P(f"\nBY HOUR: {len(h)} hours; share with an event row: min {h.share_with_event.min():.4f}, p5 {h.share_with_event.quantile(.05):.4f}, median {h.share_with_event.median():.4f}, max {h.share_with_event.max():.4f}")
P("  lowest 12 hours:"); P(h.sort_values("share_with_event").head(12)[["n", "k", "share_with_event"]].to_string(float_format=lambda x: f"{x:.4f}"))
hh = h.reset_index(); hh["h"] = hh.hour.dt.hour; hr = hh.groupby("h").agg(n=("n", "sum"), k=("k", "sum")); hr["share_with_event"] = hr.k / hr.n; P("\nBY HOUR OF DAY (UTC):"); P(hr.to_string(float_format=lambda x: f"{x:.4f}"))
P(f"\nLATENCY ingested_at - block_time of the trade table (seconds): median of hourly p50 {h.lat_p50.median():.2f}, median of hourly p99 {h.lat_p99.median():.2f}, max hourly p99 {h.lat_p99.max():.2f}")
LOG.close()
