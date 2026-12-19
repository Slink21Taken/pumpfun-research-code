#!/usr/bin/env python3
"""t3a_conservation.py -- T3 (a): SOL accounting of the SEP megabuy pools.  Population = the 1,140 megabuy mints of out/idea15/idea15b_megabuy_pairs.parquet (single wSOL leg >= 1,000 SOL in the first 5 slots after graduation, normal-seed band).
Per pool over its whole local PumpSwap life (swap table 08-31 -> 09-12 15:14): S_in = sum of wSOL input, S_out = sum of wSOL output, ratio = S_out / S_in; the log's 'cycle': megabuy in, then the pool is drained by sellers.
Declared rule (PREREG Part D): 'closed system' iff |out/in - 1| <= 0.05 for >= 90% of pools.  Pools with < 48 h of runway to the swap-table end are reported separately (their life is truncated).
Also the decomposition of S_in: megabuy legs / other buys, and S_out by seller class (creator, top seller, others); and the residual S_in - S_out relative to the megabuy size.  Output out/todo/t3a_conservation.txt"""
import glob, time
import numpy as np, pandas as pd, duckdb
PROJ = "."; WS = "So11111111111111111111111111111111111111112"
ROOT = glob.glob(f"{PROJ}/hf_cache/datasets--Slinky21--Pumpfun_v2_dataset/snapshots/*/p01_2026-08_to_2026-11")[0]
LOG = open(f"{PROJ}/out/todo/t3a_conservation.txt", "w")
def P(*a):
    s = " ".join(str(x) for x in a); print(s, flush=True); LOG.write(s + "\n"); LOG.flush()
con = duckdb.connect(); con.execute("SET TimeZone='UTC'; SET memory_limit='4GB'; SET threads=4; SET temp_directory='./duckdb_tmp'; SET preserve_insertion_order=false")
sw = sorted(glob.glob(f"{ROOT}/2026-09_d01-12/swap/*.parquet")); gr = sorted(glob.glob(f"{ROOT}/2026-09_d01-12/graduate/*.parquet")); cr = sorted(glob.glob(f"{ROOT}/*/create/*.parquet"))
con.execute(f"CREATE TABLE mb AS SELECT DISTINCT mint, trader mb_trader FROM 'out/idea15/idea15b_megabuy_pairs.parquet'")
con.execute(f"CREATE TABLE gp AS SELECT mint, any_value(pool) pool, min(block_time) gt FROM read_parquet({gr!r}) WHERE mint IN (SELECT mint FROM mb) GROUP BY 1")
con.execute(f"CREATE TABLE cc AS SELECT mint, any_value(creator) creator FROM read_parquet({cr!r}) WHERE mint IN (SELECT mint FROM mb) GROUP BY 1")
con.execute(f"""CREATE TABLE s AS SELECT g.mint, s.pool, s.trader, s.block_time, s.slot, CASE WHEN s.input_mint = '{WS}' THEN s.input_amount / 1e9 ELSE 0 END sol_in, CASE WHEN s.output_mint = '{WS}' THEN s.output_amount / 1e9 ELSE 0 END sol_out
   FROM (SELECT DISTINCT ON (payload_hash) * FROM read_parquet({sw!r}) WHERE dex = 'pumpswap' AND pool IN (SELECT pool FROM gp)) s JOIN gp g ON g.pool = s.pool""")
tend = con.execute("SELECT max(block_time) FROM s").fetchone()[0]
con.execute("CREATE TABLE a AS SELECT s.mint, any_value(gp.gt) gt, sum(sol_in) s_in, sum(sol_out) s_out, count(*) n_swaps, max(sol_in) max_leg, sum(sol_in) FILTER (WHERE sol_in >= 1000) mb_in FROM s JOIN gp USING (mint) GROUP BY 1")
A = con.execute(f"SELECT a.*, epoch(TIMESTAMPTZ '{tend}' - gt) / 3600.0 runway_h FROM a").df(); A["ratio"] = A.s_out / A.s_in
P(f"# t3a_conservation {time.strftime('%Y-%m-%d %H:%M:%S UTC', time.gmtime())}: megabuy mints {con.execute('SELECT count(*) FROM mb').fetchone()[0]:,}; with graduate pool {con.execute('SELECT count(*) FROM gp').fetchone()[0]:,}; with swap rows {len(A):,}; swap table end {tend}")
for lab, d in (("all pools", A), ("pools with >= 48 h runway", A[A.runway_h >= 48]), ("pools with >= 120 h runway", A[A.runway_h >= 120])):
    r = d.ratio; ok = ((r - 1).abs() <= 0.05)
    P(f"  {lab}: n {len(d):,}; out/in median {r.median():.3f} (p10 {r.quantile(.1):.3f}, p90 {r.quantile(.9):.3f}); |out/in - 1| <= 0.05: {ok.mean():.1%} of pools; out/in < 0.5: {(r < 0.5).mean():.1%}; median S_in {d.s_in.median():.0f} SOL, median megabuy-leg in {d.mb_in.median():.0f} SOL")
d48 = A[A.runway_h >= 48]; ok48 = ((d48.ratio - 1).abs() <= 0.05).mean()
P(f"\nDECISION (declared rule, pools with >= 48 h runway): closed system iff >= 90% of pools have |out/in - 1| <= 0.05 -> observed {ok48:.1%} -> " + ("CLOSED SYSTEM" if ok48 >= 0.9 else "NOT closed by the declared rule"))
# decomposition: who takes the SOL out
sell = con.execute("""SELECT s.mint, sum(sol_out) tot, sum(sol_out) FILTER (WHERE s.trader = cc.creator) by_creator, max(per.t) top_seller_sol FROM s LEFT JOIN cc USING (mint)
   JOIN (SELECT mint, trader, sum(sol_out) t FROM s GROUP BY 1, 2) per ON per.mint = s.mint AND per.trader = s.trader GROUP BY 1""").df()
sell = sell.merge(A[["mint", "s_in", "mb_in", "runway_h"]], on="mint"); sell = sell[(sell.runway_h >= 48) & (sell.tot > 0)]
P(f"decomposition of SOL out (pools >= 48 h runway, n {len(sell):,}): creator share median {(sell.by_creator.fillna(0) / sell.tot).median():.3f}; top single seller share median {(sell.top_seller_sol / sell.tot).median():.3f}; residual (S_in - S_out) / megabuy leg median {((sell.s_in - sell.tot) / sell.mb_in).median():.3f}")
A.to_csv(f"{PROJ}/out/todo/t3a_per_pool.csv", index=False); LOG.close()
