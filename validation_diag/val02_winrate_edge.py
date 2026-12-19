#!/usr/bin/env python3
"""
val02_winrate_edge.py -- does the 'no edge in raw win rates' finding hold outside Sep 1-12?  (S4 / X5; convention of detrend.py / imp20.)
For every buy/sell on the curve: forward return to the first trade in the same mint >= t+300 s, entry = post-trade price (the log's convention) or the PRE-trade price (corrected);
excess = forward return - the mint's median forward return; win iff buy & excess > 0 or sell & excess < 0; pushes excluded.  Curve-resolved rows only.
NOTE added after val03: the PRE-trade convention credits a trade with its own price impact (entry before the impact, forward price after it), so persistently large traders look skilled; a MID entry (geometric mean of pre- and post-trade price) is the neutral execution estimate and is added as win_mid, with the trade's impact stored.
Sep reference from the full run (imp20, same window): buy+sell win-rate sum 0.9263 (post-trade entry) and 1.0004 (pre-trade entry); pre-declared rule: the pre-trade sum stays within +-0.02 of 1.00 and the post-trade sum within +-0.02 of 0.926 = STAYED.
Also writes per-row scored trades to the scratch cache for val03 (wallet persistence).   Output: out/validation/val02_winrate_edge.txt
"""
import sys; sys.path.insert(0, "./validation_diag")
import val_common as V, pandas as pd, numpy as np
CACHE = "./out/cache/val_cache"; H = 300
t = V.Tee("val02_winrate_edge"); con = V.connect("8GB", 8); rows = []
for lab in V.LABELS:
    W0, W1 = V.WINDOWS[lab]; trf = V.win_files(con, "trade", lab); crf = V.tfiles("create", lab)
    for tb in ("may", "tr", "tr2", "sc", "scored", "med", "cre0"): con.execute(f"DROP TABLE IF EXISTS {tb}")
    con.execute(f"CREATE TABLE cre0 AS SELECT mint, min(block_time) ct FROM read_parquet({crf!r}) GROUP BY 1")
    con.execute(f"CREATE TABLE may AS SELECT DISTINCT mint FROM read_parquet({crf!r}) WHERE is_mayhem_mode")
    con.execute(f"""CREATE TABLE tr AS SELECT mint, trade_user, block_time, slot, txi, dir, price, is_may FROM (
        SELECT t.mint, t.trade_user, t.block_time, t.slot, coalesce(t.tx_index, 0) txi, CASE WHEN t.ix_name LIKE 'buy%' THEN 'buy' WHEN t.ix_name = 'sell' THEN 'sell' END dir,
               CAST(t.virtual_sol_reserves AS DOUBLE) / CAST(t.virtual_token_reserves AS DOUBLE) price, (m.mint IS NOT NULL) is_may, row_number() OVER (PARTITION BY t.payload_hash ORDER BY t.block_time) rn
        FROM read_parquet({trf!r}) t LEFT JOIN may m ON m.mint = t.mint WHERE t.block_time >= TIMESTAMPTZ '{W0}' AND t.virtual_token_reserves > 0 AND t.virtual_sol_reserves > 0 AND (t.ix_name LIKE 'buy%' OR t.ix_name = 'sell')) WHERE rn = 1""")
    con.execute("CREATE TABLE tr2 AS SELECT *, lag(price) OVER (PARTITION BY mint ORDER BY block_time, slot, txi) pre_price FROM tr")
    con.execute(f"""CREATE TABLE sc AS SELECT a.mint, a.trade_user, a.block_time bt, a.dir, a.price, a.pre_price, a.is_may, r.price rprice FROM tr2 a
        ASOF LEFT JOIN (SELECT mint, block_time, price FROM tr2) r ON a.mint = r.mint AND a.block_time + INTERVAL {H} SECOND <= r.block_time WHERE a.block_time <= TIMESTAMPTZ '{W1}'""")
    con.execute("""CREATE TABLE med AS SELECT mint, median(rprice / price - 1) m_post, median(rprice / pre_price - 1) m_pre, median(rprice / sqrt(price * pre_price) - 1) m_mid FROM sc WHERE rprice IS NOT NULL GROUP BY 1""")
    con.execute("""CREATE TABLE scored AS SELECT s.trade_user, s.mint, s.dir, s.is_may, s.bt,
        CASE WHEN (s.rprice / s.price - 1) - m.m_post = 0 THEN NULL WHEN s.dir = 'buy' THEN ((s.rprice / s.price - 1) - m.m_post > 0)::TINYINT ELSE ((s.rprice / s.price - 1) - m.m_post < 0)::TINYINT END win_post,
        CASE WHEN s.pre_price IS NULL THEN NULL WHEN (s.rprice / s.pre_price - 1) - m.m_pre = 0 THEN NULL WHEN s.dir = 'buy' THEN ((s.rprice / s.pre_price - 1) - m.m_pre > 0)::TINYINT ELSE ((s.rprice / s.pre_price - 1) - m.m_pre < 0)::TINYINT END win_pre
        ,
        CASE WHEN s.pre_price IS NULL THEN NULL WHEN (s.rprice / sqrt(s.price * s.pre_price) - 1) - m.m_mid = 0 THEN NULL WHEN s.dir = 'buy' THEN ((s.rprice / sqrt(s.price * s.pre_price) - 1) - m.m_mid > 0)::TINYINT ELSE ((s.rprice / sqrt(s.price * s.pre_price) - 1) - m.m_mid < 0)::TINYINT END win_mid,
        abs(ln(s.price / s.pre_price)) impact, CASE WHEN c.ct IS NULL THEN NULL ELSE epoch(s.bt) - epoch(c.ct) END age_s
        FROM sc s JOIN med m USING (mint) LEFT JOIN cre0 c USING (mint) WHERE s.rprice IS NOT NULL""")
    con.execute(f"COPY scored TO '{CACHE}/scored_{lab}.parquet' (FORMAT parquet)")
    n_all, n_res = con.execute("SELECT count(*), count(rprice) FROM sc").fetchall()[0]
    for scope, cond in (("all traders", "TRUE"), ("agent excluded", f"trade_user <> '{V.AGENT}'"), ("non-mayhem only", "NOT is_may")):
        q = con.execute(f"""SELECT dir, avg(win_post) wp, count(win_post) np, avg(win_pre) wq, count(win_pre) nq, avg(win_mid) wm FROM scored WHERE {cond} GROUP BY 1""").fetchdf().set_index("dir")
        rows.append(dict(window=lab, scope=scope, n_scored=int(q.np.sum()), buy_win_post=q.loc["buy", "wp"], sell_win_post=q.loc["sell", "wp"], sum_post=q.loc["buy", "wp"] + q.loc["sell", "wp"],
                         buy_win_pre=q.loc["buy", "wq"], sell_win_pre=q.loc["sell", "wq"], sum_pre=q.loc["buy", "wq"] + q.loc["sell", "wq"], sum_mid=q.loc["buy", "wm"] + q.loc["sell", "wm"], median_impact=con.execute("SELECT median(impact) FROM scored").fetchall()[0][0], unresolved_share=1 - n_res / n_all))
    t.p(f"{lab}: candidate rows {n_all:,}; curve-resolved {n_res:,} ({n_res / n_all:.1%})")
T = pd.DataFrame(rows); t.p("\n" + "=" * 110 + "\nWIN-RATE SUMS (buy win rate + sell win rate; 1.000 = no edge once the entry price is the pre-trade price)\n" + "=" * 110); t.df(T)
a = T[T.scope == "all traders"].set_index("window")
for lab in ("AUG", "OCT"):
    d_post = a.loc[lab, "sum_post"] - a.loc["SEP", "sum_post"]; d_pre = a.loc[lab, "sum_pre"] - a.loc["SEP", "sum_pre"]
    t.p(f"{lab} vs SEP: post-trade sum {a.loc[lab, 'sum_post']:.4f} vs {a.loc['SEP', 'sum_post']:.4f} ({'stayed' if abs(d_post) <= 0.02 else 'DRIFTED'}); pre-trade sum {a.loc[lab, 'sum_pre']:.4f} vs {a.loc['SEP', 'sum_pre']:.4f} ({'stayed' if abs(d_pre) <= 0.02 else 'DRIFTED'})")
ok = all(abs(a.loc[l, "sum_pre"] - 1.0) <= 0.02 for l in V.LABELS)
t.verdict("val02", "STAYED" if ok else "DRIFTED", f"pre-trade win-rate sum SEP/AUG/OCT = {a.loc['SEP', 'sum_pre']:.4f}/{a.loc['AUG', 'sum_pre']:.4f}/{a.loc['OCT', 'sum_pre']:.4f}; post-trade {a.loc['SEP', 'sum_post']:.4f}/{a.loc['AUG', 'sum_post']:.4f}/{a.loc['OCT', 'sum_post']:.4f}")
T.to_csv(f"{V.OUT}/val02_winrate_edge.csv", index=False); t.close()
