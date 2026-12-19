#!/usr/bin/env python3
"""b0_base.py -- base tables of the new-ideas run. out/newideas/base/:
 w.parquet   wid -> hash(wallet), wallet ids of the swap extract + curve wallets missing there
 la.parquet  launches (mid ordered by creation time, mint, cwid creator, ct ms, cslot, may, t22, host, gt, gslot, pid, trig wid, qsol pool quote = wSOL, lb launch block)
 tr_<block>.parquet  every curve trade of the launches created in that block (any later time), deduplicated by payload_hash, ordered mid, slot, tx_index, payload hash; seq = order inside the mint
Resumable. No outcome is evaluated here."""
from nlib import *
P = Log("b0_base"); c = con("6GB"); TMP = f"{BASE}/tmp"; os.makedirs(TMP, exist_ok=True)
F = sorted(glob.glob(f"{L.ROOT}/*/trade/*.parquet"), key=os.path.basename); P("trade files", len(F))
if not os.path.exists(f"{BASE}/w.parquet"):
    c.execute(f"CREATE TABLE w0 AS SELECT hash(wallet) h, wid FROM '{X}/wallets.parquet'"); P("wallets in the extract", c.execute("SELECT count(*), count(DISTINCT h), max(wid) FROM w0").fetchall())
    c.execute("CREATE TABLE nw (h UBIGINT, wallet VARCHAR)")
    for f in F: c.execute(f"INSERT INTO nw SELECT hash(trade_user), any_value(trade_user) FROM read_parquet('{f}') t WHERE NOT EXISTS (SELECT 1 FROM w0 WHERE w0.h = hash(t.trade_user)) GROUP BY 1")
    c.execute(f"INSERT INTO nw SELECT hash(creator), any_value(creator) FROM '{MV}/launch.parquet' t WHERE creator IS NOT NULL AND NOT EXISTS (SELECT 1 FROM w0 WHERE w0.h = hash(t.creator)) GROUP BY 1")
    c.execute(f"INSERT INTO nw SELECT hash(trig), any_value(trig) FROM '{MV}/grad.parquet' t WHERE trig IS NOT NULL AND NOT EXISTS (SELECT 1 FROM w0 WHERE w0.h = hash(t.trig)) GROUP BY 1")
    c.execute("CREATE TABLE nw2 AS SELECT h, any_value(wallet) wallet, ((SELECT max(wid) FROM w0) + row_number() OVER (ORDER BY h))::INTEGER wid FROM nw GROUP BY h")
    put(c, "SELECT wallet, wid FROM nw2", f"{BASE}/w_extra.parquet"); put(c, "SELECT h, wid FROM w0 UNION ALL SELECT h, wid FROM nw2", f"{BASE}/w.parquet"); P("curve wallets added", c.execute("SELECT count(*) FROM nw2").fetchall()); c.execute("DROP TABLE w0; DROP TABLE nw; DROP TABLE nw2")
c.execute(f"CREATE TABLE w AS SELECT h, wid FROM '{BASE}/w.parquet'")
if not os.path.exists(f"{BASE}/la.parquet"):
    case = " ".join(f"WHEN ct >= {bw(b)[0]} AND ct < {bw(b)[1]} THEN '{b}'" for b in BL)
    put(c, f"""SELECT *, CASE {case} ELSE 'B00' END lb FROM (SELECT (row_number() OVER (ORDER BY l.ct, l.mint))::INTEGER mid, l.mint, l.csig, w.wid cwid, epoch_ms(l.ct) ct, l.cslot, l.may, l.t22, lower(regexp_extract(l.uri, '^[a-zA-Z]+://([^/:?#]+)', 1)) host, l.token_name, l.symbol, l.uri, epoch_ms(g.gt) gt, g.gslot, g.seed, wt.wid trigw, p.pid, p.gsol, p.gtok, (p.quote_mint = '{WS}') qsol
        FROM '{MV}/launch.parquet' l LEFT JOIN w ON w.h = hash(l.creator) LEFT JOIN '{MV}/grad.parquet' g ON g.mint = l.mint LEFT JOIN w wt ON wt.h = hash(g.trig) LEFT JOIN '{X}/pools.parquet' p ON p.mint = l.mint)""", f"{BASE}/la.parquet", "mid")
P(c.execute(f"SELECT lb, count(*) n, sum(may::INT) may, sum((gt IS NOT NULL)::INT) grads, count(DISTINCT cwid) creators, to_timestamp(min(ct) / 1000) a, to_timestamp(max(ct) / 1000) z FROM '{BASE}/la.parquet' GROUP BY 1 ORDER BY 1").df().to_string(index=False))
c.execute(f"CREATE TABLE l AS SELECT mint, mid, csig, lb FROM '{BASE}/la.parquet'")
for i, f in enumerate(F):
    b = os.path.basename(f)[:-8]; d = f"{TMP}/{b}"
    if os.path.exists(f"{d}.ok"): continue
    t0 = time.time(); os.system(f"rm -rf {d}")
    c.execute(f"""COPY (SELECT l.lb, l.mid, w.wid, epoch_ms(t.block_time) t, t.slot::INTEGER slot, coalesce(t.tx_index, 0)::INTEGER txi, hash(t.payload_hash) ph, (t.ix_name LIKE 'buy%') b, t.ix_name ix, t.sol_amount sol, t.token_amount tok, t.virtual_sol_reserves vs, t.virtual_token_reserves vt, coalesce(t.fee, 0) fee, coalesce(t.creator_fee, 0) cfee,
        coalesce(t.fee_basis_points, 0)::SMALLINT fb, coalesce(t.creator_fee_basis_points, 0)::SMALLINT cfb, (t.virtual_sol_reserves > 0 AND t.virtual_token_reserves > 0) ok, (t.signature = l.csig) insig
        FROM read_parquet('{f}') t JOIN l USING (mint) LEFT JOIN w ON w.h = hash(t.trade_user) WHERE t.ix_name LIKE 'buy%' OR t.ix_name = 'sell') TO '{d}' (FORMAT PARQUET, COMPRESSION ZSTD, PARTITION_BY (lb))"""); open(f"{d}.ok", "w").close(); P(f"{i + 1}/{len(F)} {b} {time.time() - t0:.0f}s")
c.execute("DROP TABLE w"); gc.collect()
for b in ["B00"] + BL:
    o = f"{BASE}/tr_{b}.parquet"; g = glob.glob(f"{TMP}/*/lb={b}/*.parquet")
    if os.path.exists(o) or not g: continue
    t0 = time.time(); n0 = c.execute(f"SELECT count(*) FROM read_parquet({g!r})").fetchall()[0][0]
    # sort in mid ranges to keep memory low
    c.execute(f"CREATE OR REPLACE TEMP TABLE d AS SELECT DISTINCT ON (ph) * EXCLUDE (lb) FROM read_parquet({g!r}, hive_partitioning = true)")
    put(c, "SELECT mid, (row_number() OVER (PARTITION BY mid ORDER BY slot, txi, ph))::INTEGER seq, wid, t, slot, txi, b, ix, sol, tok, vs, vt, fee, cfee, fb, cfb, ok, insig FROM d", o, "mid, seq"); n1 = c.execute("SELECT count(*), count(DISTINCT mid), sum((wid IS NULL)::INT) FROM d").fetchall()[0]
    P(f"{b}: rows {n0:,} -> {n1[0]:,} after dedup; mints {n1[1]:,}; rows without wallet id {n1[2]}; {time.time() - t0:.0f}s, {os.path.getsize(o) / 1e9:.2f} GB"); c.execute("DROP TABLE d")
P("corpus end", c.execute(f"SELECT max(t) FROM '{BASE}/tr_B12.parquet'").fetchall()); P.done()
