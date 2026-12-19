#!/usr/bin/env python3
"""w2_idea14.py -- FULL re-run of #14 (creator self-trade timing precision) with the ORIGINAL function num2.run_idea_14 (unmodified) on (a) the whole 2026-09_d01-12 date_dir (reproduction: logged 283,566 raw creator self-trade pairs, 99.5% zero-slot)
and (b) W2 = OCT2 (the last four 12-h files of 2026-10_d01-12).  Output: out/todo/w2_idea14.txt.  Also prints the dedup-by-mint count (the log's 2026-12-06 correction) as a cross-check."""
import sys, glob, io, contextlib, time
sys.path.insert(0, ".")
import duckdb, num2
ROOT = glob.glob("./hf_cache/datasets--Slinky21--Pumpfun_v2_dataset/snapshots/*/p01_2026-08_to_2026-11")[0]
OUT = open("./out/todo/w2_idea14.txt", "w")
def P(*a):
    s = " ".join(str(x) for x in a); print(s, flush=True); OUT.write(s + "\n"); OUT.flush()
con = duckdb.connect(); con.execute("SET TimeZone='UTC'; SET memory_limit='5GB'; SET threads=4; SET temp_directory='./duckdb_tmp'; SET preserve_insertion_order=false")
runs = {"SEP (whole 2026-09_d01-12, original reproduction)": (sorted(glob.glob(f"{ROOT}/2026-09_d01-12/create/*.parquet")), sorted(glob.glob(f"{ROOT}/2026-09_d01-12/trade/*.parquet"))),
        "W2 = OCT2 (4 files, 2026-10-06 03:28 -> 10-08 03:30)": (sorted(glob.glob("./out/todo/stage/OCT2/create/*.parquet")), sorted(glob.glob("./out/todo/stage/OCT2/trade/*.parquet")))}
P(f"# w2_idea14  {time.strftime('%Y-%m-%d %H:%M:%S UTC', time.gmtime())}  (num2.run_idea_14 unmodified)")
for name, (cu, tu) in runs.items():
    P(f"\n########## {name}: {len(cu)} create files, {len(tu)} trade files ##########")
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf): res = num2.run_idea_14(con, cu, tu)
    P(buf.getvalue())
    d = con.execute(f"""WITH f AS (SELECT t.mint, t.creator, min(t.slot) s FROM {num2.parquet_scan_list_sql(tu)} t WHERE t.trade_user = t.creator GROUP BY 1, 2),
        c AS (SELECT mint, any_value(creator) creator, min(slot) slot FROM {num2.parquet_scan_list_sql(cu)} GROUP BY 1)
        SELECT count(*) n_dedup_pairs, sum((f.s - c.slot = 0)::INT) n_zero, avg((f.s - c.slot = 0)::INT) pct_zero, median(f.s - c.slot) med, quantile_cont(f.s - c.slot, 0.99) p99, (SELECT count(*) FROM c) creates_dedup FROM c JOIN f ON f.mint = c.mint AND f.creator = c.creator""").fetchdf()
    P("cross-check with creates deduped by mint (the 2026-12-06 correction):"); P(d.to_string(index=False))
OUT.close()
