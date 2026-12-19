#!/usr/bin/env python3
"""
imp20_x5_censoring_multiwindow.py -- improvements.md X5 (ELO forward window censored where the action is), full re-run.
The first pass (imp08) used ONE 12 h file and reported the unresolved share by direction only.  This run:
  * uses the whole clean window (2026-09-07 16:30 -> 09-12 15:04 UTC; ~4.9 days, no trade hole), scored per UTC day so the stability across windows is visible;
  * reports the unresolved share BY TOKEN OUTCOME (graduated before the 5-min horizon / graduated later / never graduated / end of data), by direction and mayhem;
  * resolves curve-unresolved trades with the first PUMPSWAP swap at >= t+300 s (swap table, 08-31 -> 09-12) and re-scores the de-trended win rates with and without them;
  * both entry conventions (post-trade price = the log's, pre-trade price = the corrected one).
Convention as detrend.py: price = virtual_sol_reserves/virtual_token_reserves (raw lamports per raw token); resolve = first trade >= t+300 s in the same mint; excess = forward return - mint median;
win iff buy & excess>0 or sell & excess<0; exact pushes excluded from the denominator.
Resources: DuckDB 8 GB / 8 threads, strings stay in DuckDB (no 20 M-row pandas frame).
Output: out/improvements/imp20_x5_censoring_multiwindow.txt
"""
import sys, os
sys.path.insert(0, "."); sys.path.insert(0, "./improvements_diag")
import numpy as np, pandas as pd
import imp_common as C

t = C.Tee("imp20_x5_censoring_multiwindow")
H = 300
W0, W1 = "2026-09-07 16:30:00+00", "2026-09-12 15:04:00+00"
con = C.connect(mem="8GB", threads=8)
trf = C.files("trade"); gr = C.files("graduate", "ALL"); sw = C.files("swap", "ALL"); cr = C.files("create", "ALL")
keep = []
for f in trf:
    r = con.execute(f"SELECT min(block_time), max(block_time) FROM read_parquet('{f}')").fetchone()
    if r[1] >= pd.Timestamp(W0): keep.append(f)
t.p(f"trade files overlapping the window: {len(keep)} ({keep[0].split('/')[-1]} ... {keep[-1].split('/')[-1]}); scored window {W0} -> {W1}; horizon {H} s")
con.execute(f"""CREATE TABLE may AS SELECT DISTINCT mint FROM read_parquet({cr!r}) WHERE is_mayhem_mode""")
con.execute(f"""CREATE TABLE grad AS SELECT mint, min(block_time) gt FROM read_parquet({gr!r}) GROUP BY 1""")
n_raw, n_dup = con.execute(f"""SELECT count(*), count(*) - count(DISTINCT payload_hash) FROM read_parquet({keep!r}) WHERE block_time >= TIMESTAMPTZ '{W0}'""").fetchone()
t.p(f"trade rows in the window {n_raw:,}; duplicate payload_hash rows {n_dup:,} ({n_dup / n_raw:.3%}) -> removed")
con.execute(f"""CREATE TABLE tr AS SELECT mint, trade_user, block_time, slot, txi, dir, price, is_may, gt FROM (
    SELECT t.mint, t.trade_user, t.block_time, t.slot, coalesce(t.tx_index, 0) txi,
           CASE WHEN t.ix_name LIKE 'buy%' THEN 'buy' WHEN t.ix_name = 'sell' THEN 'sell' END dir,
           CAST(t.virtual_sol_reserves AS DOUBLE) / CAST(t.virtual_token_reserves AS DOUBLE) price, (m.mint IS NOT NULL) is_may, g.gt,
           row_number() OVER (PARTITION BY t.payload_hash ORDER BY t.block_time) rn
    FROM read_parquet({keep!r}) t LEFT JOIN may m ON m.mint = t.mint LEFT JOIN grad g ON g.mint = t.mint
    WHERE t.block_time >= TIMESTAMPTZ '{W0}' AND t.virtual_token_reserves > 0 AND t.virtual_sol_reserves IS NOT NULL AND (t.ix_name LIKE 'buy%' OR t.ix_name = 'sell')) WHERE rn = 1""")
n = con.execute("SELECT count(*), count(DISTINCT mint), avg(is_may::int), avg((gt IS NOT NULL)::int) FROM tr").fetchone()
t.p(f"direction-classified rows with reserves {n[0]:,}; mints {n[1]:,}; share on mayhem mints {n[2]:.1%}; share on mints that graduate (anywhere in the corpus) {n[3]:.1%}")
con.execute("""CREATE TABLE tr2 AS SELECT *, lag(price) OVER (PARTITION BY mint ORDER BY block_time, slot, txi) pre_price FROM tr""")
# PumpSwap price series (lamports per raw token), one row per swap
WS = C.WSOL
con.execute("""CREATE TABLE gmints AS SELECT DISTINCT mint FROM tr WHERE gt IS NOT NULL""")
con.execute(f"""CREATE TABLE ps_raw AS SELECT CASE WHEN input_mint = '{WS}' THEN output_mint ELSE input_mint END mint, block_time, payload_hash,
          CASE WHEN input_mint = '{WS}' THEN input_amount::DOUBLE / nullif(output_amount, 0) ELSE output_amount::DOUBLE / nullif(input_amount, 0) END price
   FROM read_parquet({sw!r}) WHERE dex = 'pumpswap' AND block_time >= TIMESTAMPTZ '{W0}' AND ((input_mint = '{WS}' AND output_mint IN (SELECT mint FROM gmints)) OR (output_mint = '{WS}' AND input_mint IN (SELECT mint FROM gmints)))""")
con.execute("""CREATE TABLE ps AS SELECT mint, block_time, price FROM (SELECT *, row_number() OVER (PARTITION BY payload_hash ORDER BY block_time) rn FROM ps_raw) WHERE rn = 1 AND price IS NOT NULL AND price > 0""")
n = con.execute("SELECT count(*), count(DISTINCT mint), min(block_time), max(block_time) FROM ps").fetchone(); t.p(f"PumpSwap swaps with a wSOL leg {n[0]:,} on {n[1]:,} mints ({n[2]} -> {n[3]})")
# sanity: first PumpSwap price vs last curve price for graduated mints
s = con.execute("""WITH lc AS (SELECT mint, arg_max(price, (block_time, slot, txi)) lastp, max(block_time) lt FROM tr GROUP BY 1),
   fp AS (SELECT mint, arg_min(price, block_time) firstp, min(block_time) ft FROM ps GROUP BY 1)
   SELECT count(*) n, median(fp.firstp / lc.lastp) med_ratio, quantile_cont(fp.firstp / lc.lastp, 0.1) p10, quantile_cont(fp.firstp / lc.lastp, 0.9) p90, median(date_diff('second', lc.lt, fp.ft)) med_gap_s
   FROM lc JOIN fp USING (mint) JOIN grad g USING (mint) WHERE fp.ft >= lc.lt""").fetchdf()
t.p("sanity (graduated mints in the window with swaps): first PumpSwap price / last curve price:"); t.df(s)

# ---------------- resolution
con.execute(f"""CREATE TABLE sc AS SELECT a.mint, a.trade_user, a.block_time bt, a.dir, a.price, a.pre_price, a.is_may, a.gt, r.price rprice, r.block_time rtime
   FROM tr2 a ASOF LEFT JOIN (SELECT mint, block_time, price FROM tr2) r ON a.mint = r.mint AND a.block_time + INTERVAL {H} SECOND <= r.block_time
   WHERE a.block_time <= TIMESTAMPTZ '{W1}'""")
con.execute(f"""CREATE TABLE sc2 AS SELECT a.*, p.price pprice, p.block_time ptime FROM sc a ASOF LEFT JOIN ps p ON a.mint = p.mint AND a.bt + INTERVAL {H} SECOND <= p.block_time""")
con.execute(f"""CREATE TABLE cls AS SELECT *, CASE WHEN rprice IS NOT NULL THEN 'resolved on curve'
        WHEN gt IS NOT NULL AND gt <= bt + INTERVAL {H} SECOND THEN 'graduated within the horizon'
        WHEN gt IS NOT NULL THEN 'graduated later (no curve trade after t+300 s)'
        WHEN bt > TIMESTAMPTZ '{W1}' - INTERVAL 10 MINUTE THEN 'end of data' ELSE 'never graduated (no later trade)' END cls FROM sc2""")
t.p("\n" + "=" * 100 + "\nX5.1 unresolved share by token outcome (all scored candidate trades in the window)\n" + "=" * 100)
a = con.execute("""SELECT dir, count(*) n, avg((rprice IS NULL)::int) unresolved_curve, avg((rprice IS NULL AND pprice IS NOT NULL)::int) resolved_by_pumpswap_only, avg((rprice IS NULL AND pprice IS NULL)::int) unresolved_after_pumpswap FROM cls GROUP BY 1 ORDER BY 1""").fetchdf(); t.df(a)
b = con.execute("""SELECT cls, dir, count(*) n, count(*) * 1.0 / sum(count(*)) OVER (PARTITION BY dir) share_of_dir, avg((pprice IS NOT NULL)::int) share_with_pumpswap_price FROM cls GROUP BY 1, 2 ORDER BY 2, 1""").fetchdf(); t.df(b)
c = con.execute("""SELECT is_may, dir, count(*) n, avg((rprice IS NULL)::int) unresolved_curve, avg((rprice IS NULL AND gt IS NOT NULL)::int) unresolved_and_graduates FROM cls GROUP BY 1, 2 ORDER BY 1, 2""").fetchdf(); t.p("by mayhem:"); t.df(c)
dd = con.execute("""SELECT date_trunc('day', bt) dy, dir, count(*) n, avg((rprice IS NULL)::int) unresolved FROM cls GROUP BY 1, 2 ORDER BY 1, 2""").fetchdf(); t.p("by UTC day (stability across windows):"); t.df(dd)
dl = con.execute("""SELECT quantile_cont(date_diff('second', bt, ptime), [0.1, 0.5, 0.9]) q FROM cls WHERE rprice IS NULL AND pprice IS NOT NULL""").fetchone()[0]
t.p(f"PumpSwap-resolved rows: forward-quote delay after t (s) p10/p50/p90 = {dl[0]:.0f}/{dl[1]:.0f}/{dl[2]:.0f} (a mint that graduates inside the horizon is quoted at its first pool swap after t+300 s)")

# ---------------- scoring
def score_sql(entry, use_pumpswap, label):
    """returns a DataFrame of wins/losses/pushes by day x dir for this scenario."""
    fwd = "coalesce(rprice, pprice)" if use_pumpswap else "rprice"
    con.execute(f"""CREATE OR REPLACE TABLE e AS SELECT mint, dir, bt, trade_user, (CAST({fwd} AS DOUBLE) - {entry}) / {entry} fr, (rprice IS NULL) via_ps FROM cls WHERE {fwd} IS NOT NULL AND {entry} IS NOT NULL""")
    con.execute("CREATE OR REPLACE TABLE em AS SELECT mint, median(fr) med FROM e GROUP BY 1")
    con.execute("""CREATE OR REPLACE TABLE ex AS SELECT e.*, e.fr - em.med x FROM e JOIN em USING (mint)""")
    r = con.execute("""SELECT date_trunc('day', bt) dy, dir, count(*) n,
        sum(CASE WHEN abs(x) < 1e-12 THEN 0 WHEN (dir = 'buy' AND x > 0) OR (dir = 'sell' AND x < 0) THEN 1 ELSE 0 END) wins,
        sum(CASE WHEN abs(x) < 1e-12 THEN 0 WHEN (dir = 'buy' AND x > 0) OR (dir = 'sell' AND x < 0) THEN 0 ELSE 1 END) losses,
        sum((abs(x) < 1e-12)::int) pushes, sum(via_ps::int) n_via_ps FROM ex GROUP BY 1, 2""").fetchdf(); r["scenario"] = label; return r
scen = [("post-trade entry (log convention), curve-resolved only [the log's sample]", "price", False), ("post-trade entry, curve + PumpSwap-resolved", "price", True),
        ("PRE-trade entry, curve-resolved only", "pre_price", False), ("PRE-trade entry, curve + PumpSwap-resolved", "pre_price", True)]
R = pd.concat([score_sql(e, u, l) for l, e, u in scen], ignore_index=True)
t.p("\n" + "=" * 100 + "\nX5.2 de-trended win rates (pushes excluded from the denominator) -- pooled and per UTC day\n" + "=" * 100)
def wr(g):
    out = {}
    for d_ in ("buy", "sell"):
        x = g[g.dir == d_]; w, l = x.wins.sum(), x.losses.sum(); out[d_] = (w / max(w + l, 1), int(x.n.sum()), int(x.n_via_ps.sum()))
    return out
rows = []
for sc, g in R.groupby("scenario", sort=False):
    o = wr(g); rows.append(dict(scenario=sc, window="pooled", n_buy=o["buy"][1], n_sell=o["sell"][1], buy_win=o["buy"][0], sell_win=o["sell"][0], sum=o["buy"][0] + o["sell"][0], rows_via_pumpswap=o["buy"][2] + o["sell"][2]))
    for dyv, gg in g.groupby("dy"):
        o = wr(gg); rows.append(dict(scenario=sc, window=str(dyv)[:10], n_buy=o["buy"][1], n_sell=o["sell"][1], buy_win=o["buy"][0], sell_win=o["sell"][0], sum=o["buy"][0] + o["sell"][0], rows_via_pumpswap=o["buy"][2] + o["sell"][2]))
S = pd.DataFrame(rows); t.df(S, 80)
# win rate of the rows that only the PumpSwap price resolves (what the log's sample could not see)
r = con.execute("""SELECT e.dir, count(*) n, sum(CASE WHEN abs(x) < 1e-12 THEN 0 WHEN (dir = 'buy' AND x > 0) OR (dir = 'sell' AND x < 0) THEN 1 ELSE 0 END)::DOUBLE / nullif(sum((abs(x) >= 1e-12)::int), 0) win_rate, avg(fr) mean_fwd_return, median(fr) median_fwd_return
    FROM ex e WHERE via_ps GROUP BY 1 ORDER BY 1""").fetchdf()
t.p("\nrows resolved ONLY by the PumpSwap price (last scenario, pre-trade entry): win rate / forward return by direction:"); t.df(r)
p = S[S.window == "pooled"].set_index("scenario")
nomod = p.loc[scen[2][0], "sum"]; mod = p.loc[scen[3][0], "sum"]; logc = p.loc[scen[0][0], "sum"]; logm = p.loc[scen[1][0], "sum"]
t.p(f"\nbuy+sell win-rate sum: log convention {logc:.4f} -> with PumpSwap-resolved rows {logm:.4f}; pre-trade entry {nomod:.4f} -> with PumpSwap-resolved rows {mod:.4f}")
un = con.execute("SELECT avg((rprice IS NULL)::int), avg((rprice IS NULL AND gt IS NOT NULL)::int) FROM cls").fetchone()
t.verdict("X5", "SEE TABLES", f"unresolved on the curve {un[0]:.1%} of candidate trades, of which {un[1] / un[0]:.0%} are on mints that graduate; win-rate sum log {logc:.4f} -> {logm:.4f} with PumpSwap-resolved rows (pre-trade entry {nomod:.4f} -> {mod:.4f})")
t.close()
