#!/usr/bin/env python3
"""f1_ledger.py -- F1 (new_ideas.md), version 0: one row per (wallet, mint) with the curve legs and, when the token graduated, the PumpSwap legs.
CURVE (trade table, dedup by payload_hash): buys = ix_name buy%, sells = ix_name sell; cost = sol_amount + fee + creator_fee, proceeds = sol_amount - fee - creator_fee (fees on top: 13.2(b) A-02); rows with non-positive reserves are counted apart (nz) and not priced.
POOL (compact extract): quote legs of wSOL pools only; non-SOL pools are flagged by quote mint in pools.parquet.  Per day of the mint's first trade, resumable; outputs out/swap_extract/ledger/curve_<day>.parquet and pool_<k>.parquet."""
import sys, os, time; sys.path.insert(0, "./claims_suite"); import swap_lib as L, pandas as pd
X = f"{L.PROJ}/out/swap_extract"; O = f"{X}/ledger"; os.makedirs(O, exist_ok=True); P = L.Log(f"{O}/f1_ledger_{sys.argv[1]}.txt"); con = L.connect()
if sys.argv[1] == "curve":   # per calendar day of TRADES; positions are summed over days later
    for d in pd.date_range("2026-08-08", "2026-10-08"):
        o = f"{O}/curve_{d.date()}.parquet"; a, z = d.strftime(L.F), (d + pd.Timedelta(days=1)).strftime(L.F)
        if os.path.exists(o): continue
        fs = L.files("trade", a, z)
        if not fs: continue
        t0 = time.time(); ov = any(L._R["trade"][f][1] > L._R["trade"][g][0] for f, g in zip(fs, fs[1:]))
        src = f"(SELECT DISTINCT ON (payload_hash) * FROM read_parquet({fs!r}) WHERE block_time >= TIMESTAMPTZ '{a}' AND block_time < TIMESTAMPTZ '{z}')" if ov else f"(SELECT * FROM read_parquet({fs!r}) WHERE block_time >= TIMESTAMPTZ '{a}' AND block_time < TIMESTAMPTZ '{z}')"
        con.execute(f"""COPY (SELECT mint, trade_user u, min(epoch_ms(block_time)) t0, max(epoch_ms(block_time)) t1, min(slot) s0, min(epoch_ms(block_time)) FILTER (WHERE b) tb0, max(epoch_ms(block_time)) FILTER (WHERE NOT b) ts1,
            count(*) FILTER (WHERE b AND ok)::INTEGER nb, count(*) FILTER (WHERE NOT b AND ok)::INTEGER ns, count(*) FILTER (WHERE NOT ok)::INTEGER nz,
            coalesce(sum(sol_amount + coalesce(fee, 0) + coalesce(creator_fee, 0)) FILTER (WHERE b AND ok), 0)::DOUBLE cost, coalesce(sum(token_amount) FILTER (WHERE b AND ok), 0)::DOUBLE tb,
            coalesce(sum(sol_amount - coalesce(fee, 0) - coalesce(creator_fee, 0)) FILTER (WHERE NOT b AND ok), 0)::DOUBLE proc, coalesce(sum(token_amount) FILTER (WHERE NOT b AND ok), 0)::DOUBLE ts,
            coalesce(sum(fee) FILTER (WHERE ok), 0)::DOUBLE fee, coalesce(sum(creator_fee) FILTER (WHERE ok), 0)::DOUBLE cfee
          FROM (SELECT *, ix_name LIKE 'buy%' b, (virtual_sol_reserves > 0 AND virtual_token_reserves > 0) ok FROM {src} WHERE ix_name LIKE 'buy%' OR ix_name = 'sell') GROUP BY 1, 2) TO '{o}.tmp' (FORMAT PARQUET, COMPRESSION ZSTD)"""); os.replace(o + ".tmp", o)
        P(f"{d.date()} files {len(fs)} overlap {ov} positions {con.execute(f'''SELECT count(*) FROM '{o}' ''').fetchall()[0][0]:,} {time.time() - t0:.0f}s")
else:
    WS = L.WS; n = con.execute(f"SELECT max(pid) FROM '{X}/pools.parquet'").fetchall()[0][0]; step = 6000
    for k in range(0, n + 1, step):
        o = f"{O}/pool_{k:06d}.parquet"; t0 = time.time()
        if os.path.exists(o): continue
        con.execute(f"""COPY (SELECT r.pid, r.wid, min(t) t0, max(t) t1, min(t) FILTER (WHERE buy) tb0, count(*) FILTER (WHERE buy)::INTEGER nb, count(*) FILTER (WHERE NOT buy)::INTEGER ns, coalesce(sum(qa) FILTER (WHERE buy), 0)::DOUBLE cost, coalesce(sum(ta) FILTER (WHERE buy), 0)::DOUBLE tb,
            coalesce(sum(qa) FILTER (WHERE NOT buy), 0)::DOUBLE proc, coalesce(sum(ta) FILTER (WHERE NOT buy), 0)::DOUBLE ts FROM read_parquet('{X}/rows/*.parquet') r WHERE r.pid BETWEEN {k} AND {k + step - 1} GROUP BY 1, 2) TO '{o}.tmp' (FORMAT PARQUET, COMPRESSION ZSTD)"""); os.replace(o + ".tmp", o)
        P(f"pid {k}.. positions {con.execute(f'''SELECT count(*) FROM '{o}' ''').fetchall()[0][0]:,} {time.time() - t0:.0f}s")
P("FINISHED")
