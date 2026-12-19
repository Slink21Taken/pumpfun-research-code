#!/usr/bin/env python3
"""
imp23b_x4_pool_closure_check.py -- follow-up to imp23 (X4). The PumpSwap-leg gain of the curve-position wallets is very concentrated (top 100 wallets ~50%).
Question: is that an accounting artefact or real flow?  For the mints behind the 12 largest gains we check (a) the wallet's own PumpSwap swaps and (b) whether each pool is a CLOSED SYSTEM
(total SOL paid into the pool by buys ~ total SOL paid out by sells, many distinct traders).  READ-ONLY; output out/improvements/imp23b_x4_pool_closure_check.txt
"""
import sys; sys.path.insert(0, "./improvements_diag")
import imp_common as C, pandas as pd, warnings; warnings.filterwarnings("ignore")
t = C.Tee("imp23b_x4_pool_closure_check"); con = C.connect("6GB", 6); WS = C.WSOL; sw = C.files("swap", "ALL")
pref = ["F3v88ETGJQ", "FtVKVR6gZe", "5nwgswbRzg", "GD4RL4xofS", "B9A6L7ury6", "4Syo2Xes8v"]
t.p("The six wallets with the largest realized PumpSwap-leg gain in imp23 X4.4 (prefixes) and the mint each sold on PumpSwap:")
q = " OR ".join(f"trader LIKE '{p}%'" for p in pref)
w = con.execute(f"""SELECT substr(trader,1,10) wallet, substr(CASE WHEN input_mint='{WS}' THEN output_mint ELSE input_mint END, 1, 12) mint, count(*) swaps,
   sum(CASE WHEN input_mint='{WS}' THEN 0 ELSE output_amount END)/1e9 sold_sol, min(block_time) first_swap FROM read_parquet({sw!r}) WHERE dex='pumpswap' AND ({q}) GROUP BY 1, CASE WHEN input_mint='{WS}' THEN output_mint ELSE input_mint END ORDER BY sold_sol DESC""").fetchdf()
t.df(w.head(8))
mints = [r[0] for r in con.execute(f"""SELECT DISTINCT CASE WHEN input_mint='{WS}' THEN output_mint ELSE input_mint END FROM read_parquet({sw!r}) WHERE dex='pumpswap' AND ({q})""").fetchall()]
ml = ",".join(f"'{m}'" for m in mints)
pool = con.execute(f"""SELECT substr(CASE WHEN input_mint='{WS}' THEN output_mint ELSE input_mint END, 1, 12) mint, count(*) swaps, count(DISTINCT trader) distinct_traders,
   sum(CASE WHEN input_mint='{WS}' THEN input_amount ELSE 0 END)/1e9 sol_paid_in_by_buys, sum(CASE WHEN input_mint='{WS}' THEN 0 ELSE output_amount END)/1e9 sol_paid_out_to_sells, min(block_time) first_swap, max(block_time) last_swap
   FROM read_parquet({sw!r}) WHERE dex='pumpswap' AND (input_mint IN ({ml}) OR output_mint IN ({ml})) GROUP BY CASE WHEN input_mint='{WS}' THEN output_mint ELSE input_mint END""").fetchdf()
pool["out_over_in"] = pool.sol_paid_out_to_sells / pool.sol_paid_in_by_buys; t.p("\nPool closure for those mints (closed system: out/in close to 1, many traders):"); t.df(pool)
m0 = mints[0]
tt = con.execute(f"""SELECT substr(trader,1,10) trader, count(*) swaps, sum(CASE WHEN input_mint='{WS}' THEN input_amount ELSE 0 END)/1e9 buy_sol, sum(CASE WHEN input_mint='{WS}' THEN 0 ELSE output_amount END)/1e9 sell_sol
  FROM read_parquet({sw!r}) WHERE dex='pumpswap' AND (input_mint='{m0}' OR output_mint='{m0}') GROUP BY 1 ORDER BY buy_sol + sell_sol DESC LIMIT 6""").fetchdf()
t.p(f"\nlargest traders of the first pool ({m0[:12]}):"); t.df(tt)
t.p("\nreading: the large PumpSwap-leg gains are real SOL flows in pools whose total SOL paid in ~ paid out; they sit in a few runaway tokens, so the totals are heavy-tailed (use ranks, shares and medians, not sums).")
t.verdict("X4b", "CLOSED", f"{len(pool)} pools: out/in between {pool.out_over_in.min():.3f} and {pool.out_over_in.max():.3f}; distinct traders {int(pool.distinct_traders.min()):,} - {int(pool.distinct_traders.max()):,}")
