#!/usr/bin/env python3
"""
pred1_explore.py -- EXPLORATORY (NOT pre-registered; written after the P1 verdict) decomposition of the P1 result.  Question: how much of the frozen list's persistent edge is wallets trading mints THEY created (operator launch-and-trade),
and how does the gap depend on mint age?  Nothing here changes the pre-registered verdict; it conditions how it may be read.  Each number is a single look at an already-opened window.
(1) E1 recomputed after dropping, for EVERY wallet, trades in mints created by that same wallet (create row creator == trade_user).   (2) E2 recomputed after dropping (wallet, mint) positions where the wallet is the mint's creator.
(3) share of the list's realized PnL (closed positions) that comes from creator-own positions.  (4) E1 gap by mint-age bin (group vs all others inside the bin, MID entry).
"""
import sys; sys.path.insert(0, "./todo_diag")
import pred1_run as P, numpy as np, pandas as pd
lab = sys.argv[1]; W0, W1 = P.WINDOWS[lab]; t = P.Tee(f"pred1_explore_{lab}"); con = P.connect()
top = list(pd.read_csv(f"{P.OUT}/pred1_frozen_list.csv").u); ctrl = pd.read_csv(f"{P.OUT}/pred1_control_draws.csv")
trf = P.overlapping("trade", W0, W1); crf = P.create_files_for(trf); path = f"{P.CACHE}/scored_{lab}.parquet"
cr = con.execute(f"SELECT mint, arg_min(creator, block_time) creator FROM read_parquet({crf!r}) GROUP BY 1").fetchdf(); con.register("crdf", cr); con.execute("CREATE TABLE crm AS SELECT * FROM crdf")
# (1) E1 without creator-own trades
con.execute(f"""CREATE TABLE sc_w AS SELECT u, win_pre, win_mid, win_post, ab * 10 + iq ib, ab FROM (SELECT s.trade_user u, s.win_pre, s.win_mid, s.win_post, ntile(5) OVER (ORDER BY s.impact) iq, {P.age_bin_sql().replace('age_s', 's.age_s')} ab
    FROM read_parquet('{path}') s LEFT JOIN crm c ON c.mint = s.mint WHERE s.trade_user <> '{P.AGENT}' AND s.impact IS NOT NULL AND c.creator IS DISTINCT FROM s.trade_user)""")
r = P.e1_group(con, top, "win_mid", np.random.default_rng(7)); t.p("(1) E1 with creator-own trades dropped for every wallet:"); t.df(pd.DataFrame([r]))
share_self = con.execute(f"""SELECT avg((c.creator = s.trade_user)::INT) FROM read_parquet('{path}') s LEFT JOIN crm c ON c.mint = s.mint WHERE s.trade_user IN ({','.join(repr(x) for x in top)}) AND s.win_mid IS NOT NULL""").fetchall()[0][0]
share_all = con.execute(f"SELECT avg((c.creator = s.trade_user)::INT) FROM read_parquet('{path}') s LEFT JOIN crm c ON c.mint = s.mint WHERE s.win_mid IS NOT NULL AND s.trade_user <> '{P.AGENT}'").fetchall()[0][0]
t.p(f"    share of scored trades that are creator-own: frozen list {share_self:.3f}, all wallets {share_all:.4f}")
# (4) gap by mint-age bin
con.execute("DROP TABLE sc_w"); P.e1_tables(con, path)
Bw = con.execute("SELECT u, ib, count(win_mid) n, sum(win_mid) w FROM sc_w WHERE win_mid IS NOT NULL GROUP BY 1, 2").fetchdf(); Bw["ab"] = Bw.ib // 10
g = Bw[Bw.u.isin(set(top))].groupby("ab")[["n", "w"]].sum(); a = Bw.groupby("ab")[["n", "w"]].sum(); o = (a - g)
tab = pd.DataFrame({"age_bin": g.index, "list_trades": g.n.values, "list_wr": (g.w / g.n).values, "others_trades": o.reindex(g.index).n.values, "others_wr": (o.reindex(g.index).w / o.reindex(g.index).n).values}); tab["gap"] = tab.list_wr - tab.others_wr
t.p("\n(4) MID win-rate gap by mint-age bin (0:<2s 1:<5s 2:<10s 3:<30s 4:<60s 5:<2m 6:<5m 7:<15m 8:<1h 9:<6h 10:>=6h 99:unknown), list vs all other wallets in the bin (not impact-adjusted):"); t.df(tab, 20)
# (2)(3) E2 variants
allw = top + list(ctrl.u.unique()); w_all = P.pnl_table(con, trf, W0, W1, allw)
con.execute("DROP TABLE IF EXISTS pos_self"); con.execute("CREATE TABLE pos_self AS SELECT p.u, p.mint, p.bc, p.bt, p.st, p.sp FROM pos p JOIN crm c ON c.mint = p.mint AND c.creator = p.u")
con.execute("CREATE TABLE pos_nonself AS SELECT p.* FROM pos p LEFT JOIN crm c ON c.mint = p.mint WHERE c.creator IS DISTINCT FROM p.u")
def agg(tbl):
    return con.execute(f"""SELECT u, count(*) positions, sum(bc * least(1.0, st / bt)) closed_cost, sum(sp * least(1.0, bt / greatest(st, 1e-9)) * (st > 0)::INT - bc * least(1.0, st / bt)) realized FROM {tbl} GROUP BY 1""").fetchdf().set_index("u")
w_ns = agg("pos_nonself"); w_s = agg("pos_self")
a = w_all.loc[w_all.index.intersection(top)]; a = a[a.closed_cost > 0]; s = w_s.loc[w_s.index.intersection(top)]
t.p(f"\n(3) list realized PnL (closed positions, SOL): all {a.realized.sum() / 1e9:,.1f}; from creator-own positions {s.realized.sum() / 1e9:,.1f} ({s.realized.sum() / a.realized.sum():.1%}); wallets of the list with any creator-own position {len(s)} of {len(a)}; closed cost share creator-own {s.closed_cost.sum() / a.closed_cost.sum():.1%}")
rows = []
for k in range(1, 6):
    r = P.e2_compare(w_ns, top, list(ctrl[ctrl.draw == k].u), np.random.default_rng(100 + k))
    if r: rows.append(dict(control_draw=k, **r))
E = pd.DataFrame(rows); t.p("\n(2) E2 with creator-own (wallet, mint) positions dropped for every wallet, same trimming / controls:"); t.df(E)
t.close()
