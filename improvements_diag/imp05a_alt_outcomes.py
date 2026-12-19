#!/usr/bin/env python3
"""
imp05a_alt_outcomes.py -- build market-response outcome variants per launch (improvements C7, X8, X16, X17, X18) over ALL 7 local date_dirs.
RESOURCE-LIGHT: launches are processed in 2-day creation chunks; each chunk scans only the trade rows inside [chunk start, chunk end + 6 h] (parquet row-group pruning),
3 GB memory / 3 threads, one chunk at a time, partial results appended to a parquet.
Per launch in out/idea30/launch_panel.parquet, over its fixed 6 h window [t, t+6h]:
  n_nc_buyers   distinct buyer wallets other than the creator wallet (ix_name LIKE 'buy%')
  n_ind_buyers  ... excluding buys in the creation slot (the create tx / same-slot bundle)
  n_buys, n_buys_nc, n_buys_ind
  first_nc_buy_s seconds from creation to the first non-creator buy
  share_zero    share of window rows with virtual_sol_reserves = 0 (non-SOL custom-curve marker, C4)
  max_cbp       max creator_fee_basis_points in window
  agent_rows    rows traded by the mayhem agent
Output: out/improvements/launch_outcomes_alt.parquet
"""
import sys, time, os
sys.path.insert(0, "."); sys.path.insert(0, "./improvements_diag")
import pandas as pd
import imp_common as C
AGENT = "BwWK17cbHxwWBKZkUYvzxLcNQ1YVyaFezduWbtm2de6s"
con = C.connect(mem="3GB", threads=3)
trf = C.files("trade", "ALL"); print("trade files", len(trf), flush=True)
panel = f"{C.PROJECT}/out/idea30/launch_panel.parquet"
tmin, tmax = con.execute(f"SELECT min(t), max(t) FROM read_parquet('{panel}')").fetchone()
print("panel", tmin, tmax, flush=True)
tmin, tmax = pd.Timestamp(tmin), pd.Timestamp(tmax)
chunks = pd.date_range(tmin.floor("D"), tmax.ceil("D") + pd.Timedelta(days=2), freq="2D")
parts = []; t0 = time.time(); total = 0
for a, b in zip(chunks[:-1], chunks[1:]):
    con.execute("DROP TABLE IF EXISTS P")
    con.execute(f"""CREATE TABLE P AS SELECT mint, creator, t, slot cslot, t + INTERVAL 6 HOUR t6 FROM read_parquet('{panel}') WHERE t >= TIMESTAMPTZ '{a}' AND t < TIMESTAMPTZ '{b}'""")
    n = con.execute("SELECT count(*) FROM P").fetchone()[0]
    if n == 0: continue
    lo, hi = a, b + pd.Timedelta(hours=6)
    d = con.execute(f"""SELECT p.mint,
        count(DISTINCT CASE WHEN tr.ix_name LIKE 'buy%' AND tr.trade_user != p.creator THEN tr.trade_user END) n_nc_buyers,
        count(DISTINCT CASE WHEN tr.ix_name LIKE 'buy%' AND tr.trade_user != p.creator AND tr.slot != p.cslot THEN tr.trade_user END) n_ind_buyers,
        sum(CASE WHEN tr.ix_name LIKE 'buy%' THEN 1 ELSE 0 END) n_buys,
        sum(CASE WHEN tr.ix_name LIKE 'buy%' AND tr.trade_user != p.creator THEN 1 ELSE 0 END) n_buys_nc,
        sum(CASE WHEN tr.ix_name LIKE 'buy%' AND tr.trade_user != p.creator AND tr.slot != p.cslot THEN 1 ELSE 0 END) n_buys_ind,
        min(CASE WHEN tr.ix_name LIKE 'buy%' AND tr.trade_user != p.creator THEN epoch(tr.block_time) - epoch(p.t) END) first_nc_buy_s,
        avg(CASE WHEN tr.virtual_sol_reserves = 0 THEN 1.0 ELSE 0.0 END) share_zero,
        max(tr.creator_fee_basis_points) max_cbp,
        sum(CASE WHEN tr.trade_user = '{AGENT}' THEN 1 ELSE 0 END) agent_rows, count(*) n_rows
        FROM (SELECT mint, trade_user, ix_name, slot, block_time, virtual_sol_reserves, creator_fee_basis_points FROM read_parquet({trf!r})
              WHERE block_time >= TIMESTAMPTZ '{lo}' AND block_time <= TIMESTAMPTZ '{hi}') tr
        JOIN P p ON tr.mint = p.mint WHERE tr.block_time >= p.t AND tr.block_time <= p.t6 GROUP BY p.mint""").fetchdf()
    parts.append(d); total += len(d)
    print(f"chunk {a.date()}..{b.date()}: launches {n:,} with trades {len(d):,}  cum {total:,}  {time.time() - t0:.0f}s", flush=True)
res = pd.concat(parts, ignore_index=True)
res.to_parquet(f"{C.OUT}/launch_outcomes_alt.parquet")
print("written", len(res), f"{time.time() - t0:.0f}s", flush=True)
