#!/usr/bin/env python3
"""
val03b_persistent_wallets_profile.py -- what are the persistent wallets of val03, and is their edge worth anything after fees?
Group = the 500 AUG wallets with the best MID-entry de-trended win rate (>= 100 scored trades), looked at in the SEP window (agent excluded).
(1) Gap to all other wallets at horizons 2 s / 30 s / 300 s, MID entry (geometric mean of pre/post price), de-trended by the mint median.  NOTE: an earlier version of this script compared the group's ABSOLUTE
    win rate at 300 s with 2 s and called the edge 'not growing'; that rule was ill-posed (everybody's 2 s win rate is inflated: 0.66 for all other wallets), the correct comparison is the gap to others.
(2) Size of the edge: mean/median SIGNED excess return per trade (buy: +excess, sell: -excess) at 300 s in basis points, against the pump.fun fee per side (fee 95 bps + creator fee 30 bps = 125 bps; a round trip pays it twice).
(3) Activity profile: trades per wallet, buy share, same-slot-same-mint share, share of sells within 60 s of the wallet's own buy in the same mint, median trade impact.
Output: out/validation/val03b_persistent_wallets_profile.txt
"""
import sys; sys.path.insert(0, "./validation_diag")
import val_common as V, pandas as pd, numpy as np
CACHE = "./out/cache/val_cache"
t = V.Tee("val03b_persistent_wallets_profile"); con = V.connect("8GB", 8)
con.execute(f"""CREATE TABLE top AS SELECT trade_user u FROM (SELECT trade_user, avg(win_mid) wr, count(win_mid) n FROM read_parquet('{CACHE}/scored_AUG.parquet') WHERE trade_user <> '{V.AGENT}' GROUP BY 1 HAVING count(win_mid) >= 100) ORDER BY wr DESC LIMIT 500""")
lab = "SEP"; W0, W1 = V.WINDOWS[lab]; trf = V.win_files(con, "trade", lab)
con.execute(f"""CREATE TABLE tr AS SELECT mint, trade_user, block_time, slot, txi, dir, price, cnt_slot FROM (
    SELECT t.mint, t.trade_user, t.block_time, t.slot, coalesce(t.tx_index, 0) txi, CASE WHEN t.ix_name LIKE 'buy%' THEN 'buy' ELSE 'sell' END dir, CAST(t.virtual_sol_reserves AS DOUBLE) / CAST(t.virtual_token_reserves AS DOUBLE) price,
           count(*) OVER (PARTITION BY t.mint, t.slot) cnt_slot, row_number() OVER (PARTITION BY t.payload_hash ORDER BY t.block_time) rn
    FROM read_parquet({trf!r}) t WHERE t.block_time >= TIMESTAMPTZ '{W0}' AND t.virtual_token_reserves > 0 AND t.virtual_sol_reserves > 0 AND (t.ix_name LIKE 'buy%' OR t.ix_name = 'sell') AND t.trade_user <> '{V.AGENT}') WHERE rn = 1""")
con.execute("CREATE TABLE tr2 AS SELECT *, lag(price) OVER (PARTITION BY mint ORDER BY block_time, slot, txi) pre_price, (trade_user IN (SELECT u FROM top)) is_top FROM tr")
n_top = con.execute("SELECT count(*), count(DISTINCT trade_user) FROM tr2 WHERE is_top").fetchall()[0]; t.p(f"SEP rows (agent excluded) {con.execute('SELECT count(*) FROM tr2').fetchall()[0][0]:,}; rows by the AUG-top-500 wallets {n_top[0]:,} from {n_top[1]} wallets")
rows = []
for H in (2, 30, 300):
    for tb in ("sc", "med"): con.execute(f"DROP TABLE IF EXISTS {tb}")
    con.execute(f"""CREATE TABLE sc AS SELECT a.mint, a.dir, a.is_top, a.price, a.pre_price, r.price rprice FROM tr2 a ASOF LEFT JOIN (SELECT mint, block_time, price FROM tr2) r
        ON a.mint = r.mint AND a.block_time + INTERVAL {H} SECOND <= r.block_time WHERE a.pre_price IS NOT NULL""")
    con.execute("CREATE TABLE med AS SELECT mint, median(rprice / sqrt(price * pre_price) - 1) m FROM sc WHERE rprice IS NOT NULL GROUP BY 1")
    d = con.execute("""SELECT is_top, dir, count(*) n, avg(CASE WHEN ex = 0 THEN NULL WHEN dir = 'buy' THEN (ex > 0)::INT ELSE (ex < 0)::INT END) wr, avg(CASE WHEN dir = 'buy' THEN ex ELSE -ex END) * 1e4 mean_signed_excess_bps,
        median(CASE WHEN dir = 'buy' THEN ex ELSE -ex END) * 1e4 median_signed_excess_bps FROM (SELECT s.is_top, s.dir, (s.rprice / sqrt(s.price * s.pre_price) - 1) - m.m ex FROM sc s JOIN med m USING (mint) WHERE s.rprice IS NOT NULL) GROUP BY 1, 2""").fetchdf()
    for g in (True, False):
        x = d[d.is_top == g].set_index("dir"); nn = x.n.sum(); rows.append(dict(horizon_s=H, group="AUG top-500" if g else "all others", n=int(nn), win_rate=(x.wr * x.n).sum() / nn, mean_signed_excess_bps=(x.mean_signed_excess_bps * x.n).sum() / nn, median_signed_excess_bps=x.median_signed_excess_bps.mean()))
T = pd.DataFrame(rows); t.p("\nMID-entry de-trended win rate and signed excess return by horizon:"); t.df(T)
g = T.pivot(index="horizon_s", columns="group", values="win_rate"); g["gap"] = g["AUG top-500"] - g["all others"]; t.p("\ngap in win rate (top-500 minus all others):"); t.df(g.reset_index())
P = con.execute("""SELECT is_top, count(DISTINCT trade_user) wallets, count(*) / count(DISTINCT trade_user) trades_per_wallet, avg((dir = 'buy')::int) buy_share, avg((cnt_slot > 1)::int) same_slot_same_mint_share, median(abs(ln(price / pre_price))) median_impact FROM tr2 WHERE pre_price IS NOT NULL GROUP BY 1""").fetchdf()
t.p("\nactivity profile in SEP:"); t.df(P)
r2 = con.execute("""WITH b AS (SELECT mint, trade_user, block_time FROM tr2 WHERE dir = 'buy' AND is_top), s AS (SELECT mint, trade_user, block_time FROM tr2 WHERE dir = 'sell' AND is_top)
   SELECT count(*) sells, avg((EXISTS (SELECT 1 FROM b WHERE b.mint = s.mint AND b.trade_user = s.trade_user AND b.block_time <= s.block_time AND b.block_time >= s.block_time - INTERVAL 60 SECOND))::int) sells_within_60s_of_own_buy FROM s""").fetchdf()
t.p("round trips among the top-500's sells:"); t.df(r2)
top300 = T[(T.group == "AUG top-500") & (T.horizon_s == 300)].iloc[0]; oth300 = T[(T.group == "all others") & (T.horizon_s == 300)].iloc[0]
t.p(f"\nfee comparison: the top-500's mean signed excess at 300 s is {top300.mean_signed_excess_bps:.0f} bps per trade (others {oth300.mean_signed_excess_bps:.0f}); pump.fun charges 125 bps per side (250 bps per round trip) -> excess is a relative-to-mint-median measure, NOT a realized return.")
t.verdict("val03b", "gap to others " + ("GROWS" if g.gap.iloc[-1] > g.gap.iloc[0] + 0.02 else "does not grow") + " with the horizon", f"win-rate gap at 2/30/300 s = {g.gap.iloc[0]:+.3f}/{g.gap.iloc[1]:+.3f}/{g.gap.iloc[2]:+.3f}; mean signed excess at 300 s {top300.mean_signed_excess_bps:.0f} bps vs others {oth300.mean_signed_excess_bps:.0f} bps; fee 125 bps per side")
t.close()
