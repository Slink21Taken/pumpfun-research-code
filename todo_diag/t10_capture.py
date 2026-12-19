#!/usr/bin/env python3
"""t10_capture.py -- T10 + X14 (local part): how much of the on-chain token movement is captured by the transfer table (`other`)?  (PREREG Part D; RPC sample is t10_rpc_sample.py)
Unit = (signature, mint).  For every curve trade (trade table, deduped by payload_hash) and every PumpSwap swap with a pump-suffix token leg (swap table), is there a transfer row with the same signature and token_address = mint?
Per UTC day and per stratum: all trades; graduated mints; mayhem mints; zero-reserve rows (virtual_sol_reserves = 0); megabuy mints (out/idea15/idea15b_megabuy_pairs.parquet); PumpSwap swaps; PumpSwap swaps on megabuy pools.
Rule: 'inference from absence is valid in a stratum only if capture >= 95%'.  Window = the days in which transfer files exist (2026-08-31 19:57 -> 09-08 15:11 UTC; the SEP `other` table ends there).  Output out/todo/t10_capture.txt / .csv"""
import glob, time
import numpy as np, pandas as pd, duckdb
PROJ = "."; WS = "So11111111111111111111111111111111111111112"
ROOT = glob.glob(f"{PROJ}/hf_cache/datasets--Slinky21--Pumpfun_v2_dataset/snapshots/*/p01_2026-08_to_2026-11")[0]
LOG = open(f"{PROJ}/out/todo/t10_capture.txt", "w")
def P(*a):
    s = " ".join(str(x) for x in a); print(s, flush=True); LOG.write(s + "\n"); LOG.flush()
con = duckdb.connect(); con.execute("SET TimeZone='UTC'; SET memory_limit='4GB'; SET threads=4; SET temp_directory='./duckdb_tmp'; SET preserve_insertion_order=false")
ot = sorted(glob.glob(f"{ROOT}/2026-09_d01-12/other/*.parquet")); tr = sorted(glob.glob(f"{ROOT}/2026-09_d01-12/trade/*.parquet")); sw = sorted(glob.glob(f"{ROOT}/2026-09_d01-12/swap/*.parquet")); gr = sorted(glob.glob(f"{ROOT}/2026-09_d01-12/graduate/*.parquet")); cr = sorted(glob.glob(f"{ROOT}/2026-09_d01-12/create/*.parquet"))
t0_all, t1 = con.execute(f"SELECT min(block_time), max(block_time) FROM read_parquet({ot!r})").fetchone(); t0 = '2026-09-07 16:30:00+00'   # A5.2: pooled capture on the CLEAN overlap only
P(f"# t10_capture {time.strftime('%Y-%m-%d %H:%M:%S UTC', time.gmtime())}: transfer table window {t0_all} -> {t1} ({len(ot)} files); POOLED RULE WINDOW (A5.2, clean overlap with the trade table): {t0} -> {t1}")
con.execute(f"CREATE TABLE xf AS SELECT DISTINCT signature, token_address mint FROM read_parquet({ot!r})")
P(f"distinct (signature, token_address) transfer pairs: {con.execute('SELECT count(*) FROM xf').fetchone()[0]:,}")
con.execute(f"CREATE TABLE g AS SELECT DISTINCT mint FROM read_parquet({gr!r})"); con.execute(f"CREATE TABLE my AS SELECT DISTINCT mint FROM read_parquet({cr!r}) WHERE is_mayhem_mode"); con.execute("CREATE TABLE mb AS SELECT DISTINCT mint FROM 'out/idea15/idea15b_megabuy_pairs.parquet'")
con.execute(f"""CREATE TABLE ct AS SELECT * FROM (SELECT signature, mint, block_time bt, (virtual_sol_reserves = 0) zr, row_number() OVER (PARTITION BY payload_hash ORDER BY block_time) rn FROM read_parquet({tr!r})
    WHERE block_time BETWEEN TIMESTAMPTZ '{t0_all}' AND TIMESTAMPTZ '{t1}') WHERE rn = 1""")
con.execute(f"""CREATE TABLE ps AS SELECT * FROM (SELECT signature, CASE WHEN input_mint = '{WS}' THEN output_mint ELSE input_mint END mint, block_time bt, pool, row_number() OVER (PARTITION BY payload_hash ORDER BY block_time) rn FROM read_parquet({sw!r})
    WHERE dex = 'pumpswap' AND (input_mint = '{WS}' OR output_mint = '{WS}') AND block_time BETWEEN TIMESTAMPTZ '{t0_all}' AND TIMESTAMPTZ '{t1}') WHERE rn = 1""")
rows = []
def add(label, sql_from0, key="signature, mint"):
    sql_from = f"(SELECT * FROM {sql_from0} z WHERE z.bt >= TIMESTAMPTZ '{t0}')"
    r = con.execute(f"""SELECT strftime(date_trunc('day', bt), '%Y-%m-%d') dy, count(*) n, avg((x.mint IS NOT NULL)::INT) cap FROM {sql_from} a LEFT JOIN xf x ON x.signature = a.signature AND x.mint = a.mint GROUP BY 1 ORDER BY 1""").df(); r["stratum"] = label
    tot = con.execute(f"""SELECT count(*) n, avg((x.mint IS NOT NULL)::INT) cap FROM {sql_from} a LEFT JOIN xf x ON x.signature = a.signature AND x.mint = a.mint""").fetchone(); rows.append(r.assign(pooled=False)); rows.append(pd.DataFrame([dict(dy="ALL", n=tot[0], cap=tot[1], stratum=label, pooled=True)]))
    P(f"  {label:48s} n {tot[0]:>10,}  capture {tot[1]:.4f}  -> " + ("VALID absence inference (>= 95%)" if tot[1] >= .95 else "NOT valid (< 95%)"))
P("\ncapture = share of units with a matching transfer row (pooled over the window):")
add("curve trades (all)", "ct")
add("curve trades on graduated mints", "(SELECT * FROM ct WHERE mint IN (SELECT mint FROM g))")
add("curve trades on mayhem mints", "(SELECT * FROM ct WHERE mint IN (SELECT mint FROM my))")
add("curve trades on non-mayhem mints", "(SELECT * FROM ct WHERE mint NOT IN (SELECT mint FROM my))")
add("curve trades, zero-reserve rows", "(SELECT * FROM ct WHERE zr)")
add("curve trades, valid-reserve rows", "(SELECT * FROM ct WHERE NOT zr)")
add("curve trades on megabuy mints", "(SELECT * FROM ct WHERE mint IN (SELECT mint FROM mb))")
add("PumpSwap swaps (all, wSOL leg)", "ps")
add("PumpSwap swaps on megabuy mints", "(SELECT * FROM ps WHERE mint IN (SELECT mint FROM mb))")
R = pd.concat(rows, ignore_index=True); R.to_csv(f"{PROJ}/out/todo/t10_capture.csv", index=False)
pd_ = {}
for lab, tb in (("curve trades (all)", "ct"), ("PumpSwap swaps (all, wSOL leg)", "ps")):
    pd_[lab] = con.execute(f"SELECT strftime(date_trunc('day', bt), '%Y-%m-%d') dy, avg((x.mint IS NOT NULL)::INT) cap, count(*) n FROM {tb} a LEFT JOIN xf x ON x.signature = a.signature AND x.mint = a.mint GROUP BY 1 ORDER BY 1").df().set_index("dy")
P("\nper-day capture over the WHOLE transfer window (days before 09-07 are inside trade-table collection holes: indicative only, NOT used for the 95% rule):"); P(pd.concat({k: v.cap.round(4) for k, v in pd_.items()}, axis=1).to_string()); P("rows per day: " + "; ".join(f"{k}: {v.n.to_dict()}" for k, v in pd_.items()))
# reverse direction: share of transfer pairs (pump-suffix tokens) that have NO trade / swap row (what the transfer table adds)
rv = con.execute("""SELECT count(*) n, avg((EXISTS (SELECT 1 FROM ct c WHERE c.signature = x.signature AND c.mint = x.mint) OR EXISTS (SELECT 1 FROM ps p WHERE p.signature = x.signature AND p.mint = x.mint))::INT) has_trade_or_swap FROM xf x""").fetchone()
P(f"\nreverse: transfer pairs {rv[0]:,}; share with a curve trade or PumpSwap swap row in the same signature and mint: {rv[1]:.4f}  (the rest are plain wallet-to-wallet / pool-account token transfers)")
LOG.close()
