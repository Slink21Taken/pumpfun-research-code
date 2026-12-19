#!/usr/bin/env python3
"""x1_extract.py -- builds the compact swap extract (extended_validation.txt 20.1).  Resumable per file; verification in out/swap_extract/verify.csv."""
import sys, os, time, json; sys.path.insert(0, "./claims_suite"); import swap_lib as L, pandas as pd
X = f"{L.PROJ}/out/swap_extract"; [os.makedirs(f"{X}/{d}", exist_ok=True) for d in ("rows", "otherdex", "whour", "wtmp")]; P = L.Log(f"{X}/x1_extract.txt"); WS = L.WS
R = L.ranges("swap"); F = sorted(R, key=lambda f: (R[f][0], R[f][1])); base = lambda f: os.path.basename(f)[:-8]; t00 = time.time()
con = L.connect(); con.execute("SET memory_limit='4GB'")
if not os.path.exists(f"{X}/wallets.parquet"):
    for f in F:
        o = f"{X}/wtmp/{base(f)}.parquet"
        if not os.path.exists(o): con.execute(f"COPY (SELECT DISTINCT trader FROM read_parquet('{f}') WHERE trader IS NOT NULL) TO '{o}.tmp' (FORMAT PARQUET)"); os.replace(o + ".tmp", o)
    con.execute(f"COPY (SELECT (row_number() OVER ())::INTEGER wid, trader wallet FROM (SELECT DISTINCT trader FROM read_parquet('{X}/wtmp/*.parquet'))) TO '{X}/w.tmp' (FORMAT PARQUET, COMPRESSION ZSTD)"); os.replace(f"{X}/w.tmp", f"{X}/wallets.parquet")
P(f"wallets {con.execute(f'''SELECT count(*), count(DISTINCT wallet) FROM '{X}/wallets.parquet' ''').fetchall()}  {time.time() - t00:.0f}s")
if not os.path.exists(f"{X}/pools0.parquet"):
    gr = L.files("graduate", "2026-08-01", "2026-12-01"); cr = L.files("create", "2026-08-01", "2026-12-01")
    con.execute(f"""COPY (WITH g AS (SELECT mint, arg_min(pool, block_time) pool, min(slot) gslot, min(block_time) gt, arg_min(sol_amount, block_time) gsol, arg_min(mint_amount, block_time) gtok, arg_min(triggered_by, block_time) trig FROM read_parquet({gr!r}) GROUP BY mint),
      c AS (SELECT mint, arg_min(creator, block_time) creator, min(block_time) ct, min(slot) cslot, bool_or(is_mayhem_mode) is_may FROM read_parquet({cr!r}) GROUP BY mint)
      SELECT (row_number() OVER (ORDER BY gt, g.mint))::INTEGER pid, g.*, c.creator, c.ct, c.cslot, c.is_may FROM g LEFT JOIN c USING (mint)) TO '{X}/pools0.parquet' (FORMAT PARQUET)""")
P("pools", con.execute(f"SELECT count(*), count(DISTINCT pool), min(gt), max(gt) FROM '{X}/pools0.parquet'").fetchall())
con.execute(f"CREATE TABLE p AS SELECT pid, mint, pool FROM '{X}/pools0.parquet'"); V = []
if os.path.exists(f"{X}/verify.csv"): V = pd.read_csv(f"{X}/verify.csv").to_dict("records")
done = {v["file"] for v in V}
for i, f in enumerate(F):
    b = base(f)
    if b in done: continue
    t0 = time.time(); a, z = R[f]; con.execute("DROP TABLE IF EXISTS dup"); ov = [e for e in F[:i] if R[e][1] >= a]
    if ov: con.execute(f"CREATE TABLE dup AS SELECT DISTINCT payload_hash FROM read_parquet({ov!r}) WHERE block_time >= TIMESTAMPTZ '{a}' AND block_time <= TIMESTAMPTZ '{z}'")
    src = f"(SELECT s.* FROM read_parquet('{f}') s" + (" ANTI JOIN dup USING (payload_hash))" if ov else ")")
    con.execute(f"""CREATE OR REPLACE TEMP TABLE k AS SELECT p.pid, s.slot::INTEGER slot, s.tx_index, epoch_ms(s.block_time) t, s.trader, (s.output_mint = p.mint) buy, CASE WHEN s.output_mint = p.mint THEN s.input_amount ELSE s.output_amount END qa,
        CASE WHEN s.output_mint = p.mint THEN s.output_amount ELSE s.input_amount END ta, s.net_sol::FLOAT net_sol, s.is_atomic, CASE WHEN s.output_mint = p.mint THEN s.input_mint ELSE s.output_mint END qm FROM {src} s JOIN p USING (pool) WHERE s.dex = 'pumpswap'""")
    o = f"{X}/rows/{b}.parquet"
    con.execute(f"COPY (SELECT pid, slot, tx_index, t, wid, buy, qa, ta, net_sol, is_atomic FROM k JOIN '{X}/wallets.parquet' w ON w.wallet = k.trader ORDER BY pid, slot, tx_index) TO '{o}.tmp' (FORMAT PARQUET, COMPRESSION ZSTD)"); os.replace(o + ".tmp", o)
    con.execute(f"COPY (SELECT pid, qm, count(*) n FROM k GROUP BY 1, 2) TO '{X}/wtmp/q_{b}.parquet' (FORMAT PARQUET)")
    con.execute(f"""COPY (SELECT s.dex, s.pool, coalesce(a.pid, c.pid) pid, (a.pid IS NULL) buy, s.slot::INTEGER slot, s.tx_index, epoch_ms(s.block_time) t, s.trader, CASE WHEN a.pid IS NULL THEN s.input_mint ELSE s.output_mint END qm, CASE WHEN a.pid IS NULL THEN s.input_amount ELSE s.output_amount END qa, CASE WHEN a.pid IS NULL THEN s.output_amount ELSE s.input_amount END ta
        FROM {src} s LEFT JOIN p a ON a.mint = s.input_mint LEFT JOIN p c ON c.mint = s.output_mint WHERE s.dex <> 'pumpfun' AND (a.pid IS NOT NULL OR c.pid IS NOT NULL) AND s.pool NOT IN (SELECT pool FROM p)) TO '{X}/otherdex/{b}.parquet' (FORMAT PARQUET, COMPRESSION ZSTD)""")
    con.execute(f"COPY (SELECT w.wid, h, n, n_ps FROM (SELECT trader, (epoch(block_time) // 3600)::INTEGER h, count(*)::INTEGER n, sum((dex = 'pumpswap')::INT)::INTEGER n_ps FROM {src} GROUP BY 1, 2) s JOIN '{X}/wallets.parquet' w ON w.wallet = s.trader ORDER BY 1, 2) TO '{X}/whour/{b}.parquet' (FORMAT PARQUET, COMPRESSION ZSTD)")
    r = con.execute("SELECT count(*), sum(qa::HUGEINT)::VARCHAR, sum(ta::HUGEINT)::VARCHAR FROM k").fetchall()[0]; e = con.execute(f"SELECT count(*), sum(qa::HUGEINT)::VARCHAR, sum(ta::HUGEINT)::VARCHAR FROM '{o}'").fetchall()[0]
    V.append({"file": b, "overlap_files": len(ov), "rows": e[0], "equal": r == e, "gb": os.path.getsize(o) / 1e9, "s": round(time.time() - t0)}); pd.DataFrame(V).to_csv(f"{X}/verify.csv", index=False); P(f"{i + 1}/{len(F)} {V[-1]}")
con.execute(f"CREATE TABLE q AS SELECT pid, qm, sum(n) n FROM read_parquet('{X}/wtmp/q_*.parquet') GROUP BY 1, 2")
con.execute(f"COPY (SELECT p.*, q.qm quote_mint, q.n n_swaps, q.k n_quotes FROM '{X}/pools0.parquet' p LEFT JOIN (SELECT pid, arg_max(qm, n) qm, sum(n) n, count(*) k FROM q GROUP BY 1) q USING (pid)) TO '{X}/pools.parquet' (FORMAT PARQUET)")
v = pd.DataFrame(V); P(f"FINISHED files {len(v)}, rows {v.rows.sum():,}, GB {v.gb.sum():.2f}, all equal {bool(v['equal'].all())}, {time.time() - t00:.0f}s")
