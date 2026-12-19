#!/usr/bin/env python3
"""
imp23_x4_pnl_pumpswap_exits.py -- improvements.md X4 (PnL v1 cannot see post-graduation exits), full re-run.
imp15 used one 12 h launch cohort and curve data only.  This run:
  * launches created 2026-09-08 03:30 -> 09-11 03:30 UTC, in three 24 h cohorts; positions followed to the end of the data (09-12 15:14), i.e. every cohort has >= 36 h of life;
  * (wallet, mint) positions from CURVE trades (buy% / sell, mayhem agent excluded), exactly as pnl.py's curve-only construction; then the SAME wallets' PumpSwap swaps on those mints (swap table) are joined,
    so graduated-mint exits become visible: share of curve-open positions that exit on PumpSwap, realized return curve-only vs with PumpSwap, positions still open AT graduation, and the effect on a realized-PnL leaderboard.
Average-cost realized PnL: sells - buys x min(1, sold/bought tokens).  Open = net tokens > 1% of bought tokens.  Curve and swap token units are both raw token units; SOL legs are lamports.
Caveats printed in the output: PumpSwap exits after 09-12 15:14 are unseen; a PumpSwap-only buyer (no curve buy) is not a position here; transfers of tokens to other wallets are not tracked.
Output: out/improvements/imp23_x4_pnl_pumpswap_exits.txt
"""
import sys
sys.path.insert(0, "."); sys.path.insert(0, "./improvements_diag")
import numpy as np, pandas as pd
from scipy import stats
import imp_common as C

t = C.Tee("imp23_x4_pnl_pumpswap_exits")
AGENT = "BwWK17cbHxwWBKZkUYvzxLcNQ1YVyaFezduWbtm2de6s"; WS = C.WSOL
C0, C1, END = "2026-09-08 03:30:00+00", "2026-09-11 03:30:00+00", "2026-09-12 15:14:00+00"
con = C.connect(mem="8GB", threads=8)
trf = []
for f in C.files("trade"):
    r = con.execute(f"SELECT min(block_time), max(block_time) FROM read_parquet('{f}')").fetchone()
    if r[1] >= pd.Timestamp(C0): trf.append(f)
sw = C.files("swap", "ALL"); t.p(f"trade files {len(trf)}; launch cohorts created {C0} -> {C1}; follow-up to {END}")
con.execute(f"""CREATE TABLE cre AS SELECT mint, min(block_time) ct, bool_or(is_mayhem_mode) is_may FROM read_parquet({C.files('create', 'ALL')!r}) GROUP BY mint
    HAVING min(block_time) >= TIMESTAMPTZ '{C0}' AND min(block_time) < TIMESTAMPTZ '{C1}'""")
con.execute(f"CREATE TABLE gr AS SELECT mint, min(block_time) gt FROM read_parquet({C.files('graduate', 'ALL')!r}) WHERE mint IN (SELECT mint FROM cre) GROUP BY 1")
n = con.execute("SELECT count(*), sum(is_may::int), (SELECT count(*) FROM gr) FROM cre").fetchone(); t.p(f"launches {n[0]:,} (mayhem {n[1]:,}); graduated by the end of the data {n[2]:,} ({n[2] / n[0]:.1%})")
con.execute(f"""CREATE TABLE tr AS SELECT t.mint, t.trade_user u, t.block_time bt, CASE WHEN t.ix_name LIKE 'buy%' THEN 'buy' ELSE 'sell' END d, CAST(t.sol_amount AS DOUBLE) sol, CAST(t.token_amount AS DOUBLE) tok
    FROM read_parquet({trf!r}) t WHERE t.mint IN (SELECT mint FROM cre) AND t.trade_user <> '{AGENT}' AND (t.ix_name LIKE 'buy%' OR t.ix_name = 'sell')""")
con.execute("""CREATE TABLE pos AS SELECT tr.mint, tr.u, c.is_may, date_trunc('day', c.ct) cohort, g.gt, (g.gt IS NOT NULL) grad,
      sum(CASE WHEN d = 'buy' THEN sol END) buy_sol, sum(CASE WHEN d = 'buy' THEN tok END) buy_tok, coalesce(sum(CASE WHEN d = 'sell' THEN sol END), 0) sell_sol, coalesce(sum(CASE WHEN d = 'sell' THEN tok END), 0) sell_tok,
      coalesce(sum(CASE WHEN d = 'buy' AND g.gt IS NOT NULL AND bt <= g.gt THEN tok END), 0) buy_tok_pre, coalesce(sum(CASE WHEN d = 'sell' AND g.gt IS NOT NULL AND bt <= g.gt THEN tok END), 0) sell_tok_pre,
      min(CASE WHEN d = 'buy' THEN bt END) first_buy
    FROM tr JOIN cre c USING (mint) LEFT JOIN gr g USING (mint) GROUP BY ALL HAVING sum(CASE WHEN d = 'buy' THEN tok END) > 0""")
n = con.execute("SELECT count(*) FROM pos").fetchone()[0]; t.p(f"(wallet, mint) curve positions {n:,}")
con.execute(f"""CREATE TABLE ps AS SELECT mint, u, sum(CASE WHEN b THEN sol END) ps_buy_sol, sum(CASE WHEN b THEN tok END) ps_buy_tok, sum(CASE WHEN NOT b THEN sol END) ps_sell_sol, sum(CASE WHEN NOT b THEN tok END) ps_sell_tok, count(*) ps_n FROM (
   SELECT CASE WHEN input_mint = '{WS}' THEN output_mint ELSE input_mint END mint, trader u, (input_mint = '{WS}') b,
          CASE WHEN input_mint = '{WS}' THEN input_amount ELSE output_amount END::DOUBLE sol, CASE WHEN input_mint = '{WS}' THEN output_amount ELSE input_amount END::DOUBLE tok,
          row_number() OVER (PARTITION BY payload_hash ORDER BY block_time) dd
   FROM read_parquet({sw!r}) WHERE dex = 'pumpswap' AND block_time >= TIMESTAMPTZ '{C0}' AND ((input_mint = '{WS}' AND output_mint IN (SELECT mint FROM gr)) OR (output_mint = '{WS}' AND input_mint IN (SELECT mint FROM gr)))) WHERE dd = 1
   AND (mint, u) IN (SELECT mint, u FROM pos) GROUP BY 1, 2""")
n = con.execute("SELECT count(*), count(DISTINCT mint) FROM ps").fetchone(); t.p(f"(wallet, mint) pairs of the curve positions with PumpSwap swaps: {n[0]:,} on {n[1]:,} graduated mints")
con.execute("""CREATE TABLE fp0 AS SELECT p.*, coalesce(s.ps_buy_sol, 0) ps_buy_sol, coalesce(s.ps_buy_tok, 0) ps_buy_tok, coalesce(s.ps_sell_sol, 0) ps_sell_sol_raw, coalesce(s.ps_sell_tok, 0) ps_sell_tok_raw, coalesce(s.ps_n, 0) ps_n
  FROM pos p LEFT JOIN ps s USING (mint, u)""")
# SOURCED sells: a PumpSwap sell can only be of tokens the wallet could hold = PumpSwap buys + curve tokens still held. Sells beyond that (tokens received by transfer, bots, other routes) have no cost basis here
# and are NOT booked as profit (first pass of this script booked them; see X4.4).
con.execute("""CREATE TABLE fp1 AS SELECT *, least(ps_sell_tok_raw, ps_buy_tok + greatest(buy_tok - sell_tok, 0)) ps_sell_tok FROM fp0""")
con.execute("""CREATE TABLE fp AS SELECT *, CASE WHEN ps_sell_tok_raw > 0 THEN ps_sell_sol_raw * ps_sell_tok / ps_sell_tok_raw ELSE 0 END ps_sell_sol,
    (buy_tok - sell_tok > 0.01 * buy_tok) open_curve,
    ((buy_tok + ps_buy_tok) - (sell_tok + ps_sell_tok) > 0.01 * (buy_tok + ps_buy_tok)) open_full,
    ((buy_tok + ps_buy_tok) - (sell_tok + ps_sell_tok_raw) > 0.01 * (buy_tok + ps_buy_tok)) open_full_raw,
    least(1.0, sell_tok / buy_tok) f_c, least(1.0, (sell_tok + ps_sell_tok) / (buy_tok + ps_buy_tok)) f_f, least(1.0, (sell_tok + ps_sell_tok_raw) / (buy_tok + ps_buy_tok)) f_f_raw,
    (ps_sell_tok_raw > 1.01 * (ps_buy_tok + greatest(buy_tok - sell_tok, 0))) unsourced
  FROM fp1""")
con.execute("""CREATE TABLE fp2 AS SELECT *, (sell_sol - buy_sol * f_c) real_c, ((sell_sol + ps_sell_sol) - (buy_sol + ps_buy_sol) * f_f) real_f, ((sell_sol + ps_sell_sol_raw) - (buy_sol + ps_buy_sol) * f_f_raw) real_f_raw, (sell_sol - buy_sol * f_c) / buy_sol ret_c,
    ((sell_sol + ps_sell_sol) - (buy_sol + ps_buy_sol) * f_f) / (buy_sol + ps_buy_sol) ret_f, (buy_tok_pre - sell_tok_pre > 0.01 * buy_tok_pre AND buy_tok_pre > 0) open_at_grad FROM fp""")
gend = con.execute(f"SELECT median(date_diff('hour', gt, TIMESTAMPTZ '{END}')) FROM gr").fetchone()[0]; t.p(f"median observed hours between graduation and the end of the data: {gend:.0f}")

t.p("\n" + "=" * 100 + "\nX4.1 open positions and where they sit (cohorts pooled, then per cohort)\n" + "=" * 100)
def tab(where, label):
    return con.execute(f"""SELECT '{label}' stratum, count(*) positions, avg(open_curve::int) share_open_curve, avg(open_full::int) share_open_after_pumpswap, avg(grad::int) share_positions_in_graduated,
      avg(grad::int) FILTER (WHERE open_curve) share_OPEN_curve_positions_in_graduated,
      sum(buy_sol) FILTER (WHERE open_curve AND grad) / sum(buy_sol) cost_share_open_in_graduated,
      avg((ps_n > 0)::int) FILTER (WHERE open_curve AND grad) share_open_graduated_with_pumpswap_activity,
      avg((NOT open_full)::int) FILTER (WHERE open_curve AND grad) share_open_graduated_closed_on_pumpswap,
      avg((NOT open_full_raw)::int) FILTER (WHERE open_curve AND grad) closed_if_unsourced_sells_counted,
      avg(unsourced::int) FILTER (WHERE grad AND ps_n > 0) share_graduated_pumpswap_positions_with_unsourced_sells
      FROM fp2 WHERE {where}""").fetchdf()
T = pd.concat([tab("NOT is_may", "non-mayhem pooled"), tab("is_may", "mayhem pooled")] + [tab(f"NOT is_may AND cohort = TIMESTAMPTZ '{d}'", f"non-mayhem cohort {d[:10]}") for d in ("2026-09-08", "2026-09-09", "2026-09-10")], ignore_index=True); t.df(T)
t.p("\nrealized return (average-cost) of positions in graduated mints: curve-only vs with PumpSwap legs (non-mayhem):")
r = con.execute("""SELECT grad, count(*) n, median(ret_c) median_ret_curve, median(ret_f) median_ret_with_pumpswap, avg((ret_c > 0)::int) share_gt0_curve, avg((ret_f > 0)::int) share_gt0_with_pumpswap,
    sum(real_c) total_realized_curve_SOL, sum(real_f) total_realized_with_pumpswap_SOL, sum(real_f_raw) total_if_unsourced_sells_booked_SOL FROM fp2 WHERE NOT is_may GROUP BY 1 ORDER BY 1""").fetchdf()
for c_ in ("total_realized_curve_SOL", "total_realized_with_pumpswap_SOL", "total_if_unsourced_sells_booked_SOL"): r[c_] /= 1e9
t.df(r)

t.p("\n" + "=" * 100 + "\nX4.2 positions still open AT graduation (the improvement's requested statistic), non-mayhem graduates\n" + "=" * 100)
con.execute("""CREATE TABLE gg AS SELECT mint, any_value(gt) gt, any_value(date_diff('millisecond', first_buy, gt)) x FROM fp2 WHERE NOT is_may AND grad GROUP BY 1""")
op = con.execute("""SELECT CASE WHEN date_diff('millisecond', c.ct, p.gt) <= 1000 THEN 'instant (<= 1 s)' WHEN date_diff('second', c.ct, p.gt) <= 60 THEN 'fast (1-60 s)' ELSE 'later (> 60 s)' END cls,
    count(*) positions, avg(open_at_grad::int) share_open_at_graduation, sum(buy_sol) FILTER (WHERE open_at_grad) / sum(buy_sol) cost_share_open_at_graduation
    FROM fp2 p JOIN cre c USING (mint) WHERE NOT p.is_may AND p.grad AND buy_tok_pre > 0 GROUP BY 1 ORDER BY 1""").fetchdf(); t.df(op)
tot = con.execute("SELECT avg(open_at_grad::int), count(*) FROM fp2 WHERE NOT is_may AND grad AND buy_tok_pre > 0").fetchone(); t.p(f"all non-mayhem graduated-mint positions bought before graduation: {tot[1]:,}; share still holding at graduation {tot[0]:.1%}")

t.p("\n" + "=" * 100 + "\nX4.3 leaderboard effect (non-mayhem wallets with >= 5 positions)\n" + "=" * 100)
W = con.execute("""SELECT u, count(*) n, sum(real_c) pnl_c, sum(real_f) pnl_f, sum(real_f_raw) pnl_f_raw, sum(CASE WHEN NOT grad THEN real_c ELSE 0 END) pnl_nograd, sum(buy_sol) FILTER (WHERE grad) / sum(buy_sol) grad_cost_share
   FROM fp2 WHERE NOT is_may GROUP BY 1 HAVING count(*) >= 5""").fetchdf()
t.p(f"wallets {len(W):,}")
for a, b, lab in (("pnl_c", "pnl_f", "curve-only vs with SOURCED PumpSwap legs"), ("pnl_c", "pnl_f_raw", "curve-only vs with PumpSwap legs incl. UNSOURCED sells (first pass)"), ("pnl_c", "pnl_nograd", "curve-only vs never-graduated mints only")):
    top_a = set(W.nlargest(100, a).u); top_b = set(W.nlargest(100, b).u); top_a1 = set(W.nlargest(1000, a).u); top_b1 = set(W.nlargest(1000, b).u)
    t.p(f"  Spearman({a}, {b}) = {stats.spearmanr(W[a], W[b])[0]:.3f}; top-100 overlap {len(top_a & top_b)}; top-1000 overlap {len(top_a1 & top_b1)}   [{lab}]")
tc = W.nlargest(100, "pnl_c"); t.p(f"  top-100 curve-only wallets: curve PnL {tc.pnl_c.sum() / 1e9:,.1f} SOL -> {tc.pnl_f.sum() / 1e9:,.1f} SOL with PumpSwap legs; mean share of buy cost in graduated mints {tc.grad_cost_share.mean():.1%}; all wallets {W.grad_cost_share.mean():.1%}")
tf = W.nlargest(100, "pnl_f"); t.p(f"  top-100 with-PumpSwap wallets: PnL {tf.pnl_f.sum() / 1e9:,.1f} SOL; of them {len(set(tf.u) & set(tc.u))} also in the curve-only top 100")
t.p(f"  wallets whose realized PnL changes sign when PumpSwap legs are added: {np.mean(np.sign(W.pnl_c) != np.sign(W.pnl_f)):.1%}; mean absolute change {np.mean(np.abs(W.pnl_f - W.pnl_c)) / 1e9:.3f} SOL")
t.p("\n" + "=" * 100 + "\nX4.4 sanity: where does the PumpSwap-leg gain come from? (closed-system and concentration checks)\n" + "=" * 100)
tt = con.execute("SELECT sum(ps_buy_sol) / 1e9, sum(ps_sell_sol) / 1e9, sum(ps_buy_tok), sum(ps_sell_tok) FROM ps").fetchone()
t.p(f"PumpSwap legs of the curve-position wallets on graduated mints: SOL bought {tt[0]:,.0f}, SOL received on sells {tt[1]:,.0f}; tokens bought {tt[2]:.3e}, tokens sold {tt[3]:.3e}")
big = con.execute("""SELECT u, count(*) positions, sum(real_f - real_c) / 1e9 gain_sourced_SOL, sum(real_f_raw - real_c) / 1e9 gain_unsourced_booked_SOL, sum(ps_buy_sol) / 1e9 ps_bought_SOL, sum(ps_sell_sol_raw) / 1e9 ps_sold_SOL_raw, sum(ps_sell_sol) / 1e9 ps_sold_SOL_sourced, sum(buy_sol) / 1e9 curve_bought_SOL
   FROM fp2 WHERE NOT is_may AND grad GROUP BY 1 ORDER BY gain_unsourced_booked_SOL DESC LIMIT 12""").fetchdf(); big["u"] = big.u.str[:10]; t.p("12 wallets with the largest realized gain added by PumpSwap legs when UNSOURCED sells are booked (first-pass accounting); the sourced column is the corrected one:"); t.df(big)
us = con.execute("""SELECT sum(ps_sell_sol_raw) / 1e9 sold_raw, sum(ps_sell_sol) / 1e9 sold_sourced, sum(ps_sell_tok_raw) tok_raw, sum(ps_sell_tok) tok_sourced, avg(unsourced::int) FILTER (WHERE ps_sell_tok_raw > 0) share_positions_with_unsourced
   FROM fp2 WHERE NOT is_may AND grad""").fetchall()[0]
t.p(f"PumpSwap sells by curve-position wallets: SOL received {us[0]:,.0f} -> {us[1]:,.0f} when limited to tokens the wallet could hold (PumpSwap buys + curve tokens still held): {1 - us[1] / us[0]:.1%} of the proceeds are UNSOURCED (tokens with no purchase in this ledger); tokens {us[2]:.3e} -> {us[3]:.3e}; positions with unsourced sells {us[4]:.1%} of positions that sell on PumpSwap")
gall = con.execute("SELECT u, sum(real_f - real_c) / 1e9 g FROM fp2 WHERE NOT is_may AND grad GROUP BY 1").fetchdf().sort_values("g", ascending=False)
tot_g = gall.g.sum(); t.p(f"total gain added by SOURCED PumpSwap legs (non-mayhem graduated-mint positions): {tot_g:,.0f} SOL over {len(gall):,} wallets; top 10 wallets {gall.g.head(10).sum():,.0f} ({gall.g.head(10).sum() / tot_g:.1%}); top 100 {gall.g.head(100).sum():,.0f} ({gall.g.head(100).sum() / tot_g:.1%}); all other wallets {gall.g.iloc[100:].sum():,.0f}; median wallet {gall.g.median():+.4f}")
pn = con.execute("""SELECT median(ret_c) median_ret_curve, median(ret_f) median_ret_with_pumpswap, avg((ret_f > 0)::int) share_gt0, count(*) n FROM fp2 WHERE NOT is_may AND grad AND ps_n > 0""").fetchdf(); t.p("positions with any PumpSwap activity (the part the curve-only PnL cannot see):"); t.df(pn)
t.verdict("X4", "SEE TABLES", f"positions open on the curve that sit in graduated mints {T.iloc[0].share_OPEN_curve_positions_in_graduated:.1%}; {T.iloc[0].share_open_graduated_closed_on_pumpswap:.1%} of those close on PumpSwap by the end of the data; "
          f"leaderboard Spearman curve vs with sourced PumpSwap legs {stats.spearmanr(W.pnl_c, W.pnl_f)[0]:.3f} (with unsourced sells booked: {stats.spearmanr(W.pnl_c, W.pnl_f_raw)[0]:.3f})")
t.close()
