#!/usr/bin/env python3
"""y1_raw_keep.py -- last pass over all 121 raw swap files (extended_validation.txt 20.11): keeps what only the raw files hold. Resumable per file.
pools_all: every pool of every DEX; hourly: rows / wSOL volume / traders per DEX and hour; pf: curve ('pumpfun') swaps compared with the trade table by signature; xfer: transfer rows whose signature is a swap; amt: exact-amount fingerprints."""
import sys, os, time; sys.path.insert(0, "./claims_suite"); import swap_lib as L, glob
O = f"{L.PROJ}/out/swap_extract/all"; [os.makedirs(f"{O}/{d}", exist_ok=True) for d in ("pools_all", "hourly", "pf_hour", "pf_unmatched", "pf_mint", "xfer", "amt")]; WS = L.WS
R = L.ranges("swap"); F = sorted(R, key=lambda f: R[f]); con = L.connect(); P = L.Log(f"{O}/y1.txt"); t00 = time.time()
OT = sorted(glob.glob(f"{L.ROOT}/*/other/*.parquet")); RO = {}
for f in OT: RO[f] = con.execute(f"SELECT min(block_time), max(block_time) FROM read_parquet('{f}')").fetchall()[0]
def put(sql, d, b): o = f"{O}/{d}/{b}.parquet"; con.execute(f"COPY ({sql}) TO '{o}.tmp' (FORMAT PARQUET, COMPRESSION ZSTD)"); os.replace(o + ".tmp", o)
for i, f in enumerate(F):
    b = os.path.basename(f)[:-8]
    if os.path.exists(f"{O}/amt/{b}.parquet"): continue
    t0 = time.time(); a, z = R[f]; S = f"read_parquet('{f}')"
    put(f"""SELECT dex, pool, least(input_mint, output_mint) m1, greatest(input_mint, output_mint) m2, count(*) n, min(block_time) t0, max(block_time) t1, approx_count_distinct(trader) traders,
        sum(CASE WHEN input_mint = '{WS}' THEN input_amount WHEN output_mint = '{WS}' THEN output_amount END::DOUBLE) / 1e9 sol FROM {S} GROUP BY ALL""", "pools_all", b)
    put(f"""SELECT date_trunc('hour', block_time) h, dex, count(*) n, approx_count_distinct(trader) traders, approx_count_distinct(payload_hash) n_uniq,
        sum(CASE WHEN input_mint = '{WS}' THEN input_amount WHEN output_mint = '{WS}' THEN output_amount END::DOUBLE) / 1e9 sol FROM {S} GROUP BY ALL""", "hourly", b)
    con.execute(f"""CREATE OR REPLACE TEMP TABLE pf AS SELECT DISTINCT ON (payload_hash) signature, slot, tx_index, block_time, trader, pool, input_mint, output_mint, input_amount, output_amount, direction,
        CASE WHEN output_mint LIKE '%pump' THEN output_mint WHEN input_mint LIKE '%pump' THEN input_mint WHEN input_mint = '{WS}' THEN output_mint ELSE input_mint END mint FROM {S} WHERE dex = 'pumpfun'""")
    tr = L.files("trade", a, z); con.execute("CREATE OR REPLACE TEMP TABLE tr (signature VARCHAR, mint VARCHAR)")
    if tr: con.execute(f"INSERT INTO tr SELECT DISTINCT signature, mint FROM read_parquet({tr!r}) WHERE block_time BETWEEN TIMESTAMPTZ '{a}' - INTERVAL 1 MINUTE AND TIMESTAMPTZ '{z}' + INTERVAL 1 MINUTE")
    con.execute("CREATE OR REPLACE TEMP TABLE pm AS SELECT pf.*, (t.signature IS NOT NULL) hit FROM pf LEFT JOIN tr t ON t.signature = pf.signature AND t.mint = pf.mint")
    put("SELECT date_trunc('hour', block_time) h, count(*) n, sum(hit::INT) hit FROM pm GROUP BY 1", "pf_hour", b); put("SELECT * EXCLUDE hit FROM pm WHERE NOT hit", "pf_unmatched", b)
    put("SELECT mint, any_value(pool) pool, count(*) n, sum(hit::INT) hit, min(block_time) t0 FROM pm GROUP BY 1", "pf_mint", b)
    ot = [g for g, (x, y) in RO.items() if y >= a and x <= z]
    if ot: put(f"""SELECT x.*, s.dex, s.pool, s.trader, s.input_mint, s.output_mint FROM (SELECT DISTINCT signature, token_address, from_wallet, to_wallet FROM read_parquet({ot!r}) WHERE block_time BETWEEN TIMESTAMPTZ '{a}' AND TIMESTAMPTZ '{z}') x JOIN {S} s USING (signature)""", "xfer", b)
    put(f"SELECT input_amount amt, pool, trader, slot, tx_index, block_time, output_mint FROM {S} WHERE dex = 'pumpswap' AND input_mint = '{WS}' AND input_amount IN (999999999, 987654320, 19752, 9876)", "amt", b)
    r = con.execute("SELECT count(*), sum(hit::INT) FROM pm").fetchall()[0]; P(f"{i + 1}/{len(F)} {b} curve rows {r[0]:,} in trade table {r[1] or 0:,}; transfer files {len(ot)}; {time.time() - t0:.0f}s")
P(f"FINISHED {len(F)} files, {time.time() - t00:.0f}s")
