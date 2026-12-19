#!/usr/bin/env python3
"""mv0_build.py -- data pass for the multiverse (extended_validation.txt 21). One pass over the trade files; NO claim is evaluated here. Resumable per file.
out/mv/launch.parquet (one row per mint, earliest create row), grad.parquet; per trade file: buys50 (first 50 buys per launch, <= 6 h), feat (mergeable per-launch flags), gradsig (trades inside a graduation signature), day (daily facts)."""
import sys, os, glob, time; sys.path.insert(0, "./claims_suite"); import swap_lib as L
O = f"{L.PROJ}/out/mv"; AG = "BwWK17cbHxwWBKZkUYvzxLcNQ1YVyaFezduWbtm2de6s"; con = L.connect(); con.execute("SET memory_limit='5GB'"); P = L.Log(f"{O}/mv0_build.txt"); t00 = time.time()
cf = sorted(glob.glob(f"{L.ROOT}/*/create/*.parquet")); gf = sorted(glob.glob(f"{L.ROOT}/*/graduate/*.parquet"))
if not os.path.exists(f"{O}/launch.parquet"):
    con.execute(f"""COPY (SELECT mint, block_time ct, slot cslot, signature csig, creator, coalesce(is_mayhem_mode, false) may, (token_program LIKE 'Tokenz%') t22, uri, token_name, symbol FROM read_parquet({cf!r}) QUALIFY row_number() OVER (PARTITION BY mint ORDER BY block_time, payload_hash) = 1) TO '{O}/launch.parquet' (FORMAT PARQUET, COMPRESSION ZSTD)""")
    con.execute(f"""COPY (SELECT mint, block_time gt, slot gslot, signature gsig, sol_amount / 1e9 seed, triggered_by trig, pool FROM read_parquet({gf!r}) QUALIFY row_number() OVER (PARTITION BY mint ORDER BY block_time, payload_hash) = 1) TO '{O}/grad.parquet' (FORMAT PARQUET, COMPRESSION ZSTD)""")
con.execute(f"CREATE TABLE l AS SELECT mint, ct, cslot, csig, creator FROM '{O}/launch.parquet'"); con.execute(f"CREATE TABLE g AS SELECT DISTINCT signature gsig FROM read_parquet({gf!r})")
P("launches", con.execute("SELECT count(*), min(ct), max(ct) FROM l").fetchall(), "graduation signatures", con.execute("SELECT count(*) FROM g").fetchall())
F = sorted(glob.glob(f"{L.ROOT}/*/trade/*.parquet"), key=os.path.basename)
def put(q, d, b): o = f"{O}/{d}/{b}.parquet"; con.execute(f"COPY ({q}) TO '{o}.tmp' (FORMAT PARQUET, COMPRESSION ZSTD)"); os.replace(o + ".tmp", o)
for i, f in enumerate(F):
    b = os.path.basename(f)[:-8]
    if os.path.exists(f"{O}/day/{b}.parquet"): continue
    t0 = time.time()
    con.execute(f"""CREATE OR REPLACE TEMP TABLE t AS SELECT t.mint, t.slot, coalesce(t.tx_index, 0) txi, hash(t.payload_hash) ph, t.trade_user u, (t.ix_name LIKE 'buy%') buy, t.ix_name ix, t.sol_amount::DOUBLE sol, t.virtual_sol_reserves vs, epoch(t.block_time) - epoch(l.ct) age, t.signature = l.csig insig, t.trade_user = l.creator iscr, l.cslot
        FROM read_parquet('{f}') t JOIN l USING (mint) WHERE t.block_time >= l.ct AND t.block_time <= l.ct + INTERVAL 6 HOUR""")
    put(f"SELECT * FROM (SELECT mint, slot, txi, ph, hash(any_value(u)) u, any_value(sol) sol, any_value(age)::FLOAT age, any_value(u = '{AG}') ag, any_value(coalesce(iscr, false)) cr, count(*)::UTINYINT copies FROM t WHERE buy AND sol > 0 GROUP BY mint, slot, txi, ph) QUALIFY row_number() OVER (PARTITION BY mint ORDER BY slot, txi, ph) <= 50", "buys50", b)
    put(f"""SELECT mint, bool_and(vs = 0) FILTER (age <= 60) z60, bool_and(vs = 0) FILTER (age <= 5) z5, bool_and(vs = 0) FILTER (age <= 300) z300, bool_or(vs = 0) FILTER (age <= 60) az60, bool_or(u = '{AG}') FILTER (age <= 60) ag60,
        min(slot - cslot) FILTER (iscr) so_any, min(slot - cslot) FILTER (iscr AND buy) so_buy, min(slot - cslot) FILTER (iscr AND age <= 3600) so_any1h, bool_or(insig AND iscr) same, bool_or(insig) anyin, count(*) n6h, count(DISTINCT u) u6h FROM t GROUP BY 1""", "feat", b)
    put(f"SELECT signature, mint, trade_user, ix_name, sol_amount, block_time, slot FROM read_parquet('{f}') WHERE signature IN (SELECT gsig FROM g)", "gradsig", b)
    put(f"""SELECT block_time::DATE d, count(*) n, approx_count_distinct(trade_user) users, sum((trade_user = '{AG}')::INT) ag, sum((virtual_sol_reserves = 0)::INT) zr, sum(sol_amount::DOUBLE) / 1e9 sol, sum((fee_basis_points = 0)::INT) fee0, sum((creator_fee_basis_points NOT IN (0, 30))::INT) custom FROM read_parquet('{f}') GROUP BY 1""", "day", b)
    P(f"{i + 1}/{len(F)} {b} {time.time() - t0:.0f}s")
P(f"FINISHED {len(F)} files {time.time() - t00:.0f}s")
