#!/usr/bin/env python3
"""
val03_wallet_persistence.py -- S4: 'the ELO top-25 are not explained by luck'.  Out-of-window test: rank wallets by de-trended win rate in a TRAINING window, then look at the SAME wallets in a LATER window.
FIRST VERSION (pre-trade entry only) found persistence in 12/12 tests (top-500 test win rate 0.65-0.67 vs 0.50), but the pre-trade entry credits a trade with its own price impact, so persistently
large traders look skilled; and the per-mint median is dominated by later trades, so persistent EARLY arrivers (snipers) would look skilled too -> the adjustment cells include mint age.  THIS VERSION scores three entry conventions (pre-trade, MID = geometric mean of pre/post price, post-trade) and also compares the top group with all other wallets
inside the same TRADE-IMPACT x MINT-AGE cell (cells = 11 mint-age bins x 5 impact quintiles; others' win rate per cell, direct standardisation to the top group's mix; mint age = seconds since the create row, unknown age is its own bin).
Pairs: AUG -> SEP, AUG -> OCT, SEP -> OCT.  Top 50 / top 500 by training win rate among wallets with >= 100 scored trades; test wallets need >= 30 scored test trades (here: any, pooled).
Pre-declared rule: persistent if the impact- and age-adjusted diff >= 0.02 and its wallet-bootstrap 95% CI excludes 0 under the MID entry.
Output: out/validation/val03_wallet_persistence.txt
"""
import sys; sys.path.insert(0, "./validation_diag")
import val_common as V, pandas as pd, numpy as np
from scipy import stats
CACHE = "./out/cache/val_cache"
t = V.Tee("val03_wallet_persistence"); con = V.connect("6GB", 6); rng = np.random.default_rng(7)
def load(lab):
    con.execute(f"DROP TABLE IF EXISTS sc_{lab}")
    con.execute(f"""CREATE TABLE sc_{lab} AS SELECT u, win_pre, win_mid, win_post, ab * 10 + iq ib FROM (SELECT trade_user u, win_pre, win_mid, win_post, ntile(5) OVER (ORDER BY impact) iq,
        CASE WHEN age_s IS NULL THEN 99 WHEN age_s < 2 THEN 0 WHEN age_s < 5 THEN 1 WHEN age_s < 10 THEN 2 WHEN age_s < 30 THEN 3 WHEN age_s < 60 THEN 4 WHEN age_s < 120 THEN 5 WHEN age_s < 300 THEN 6
             WHEN age_s < 900 THEN 7 WHEN age_s < 3600 THEN 8 WHEN age_s < 21600 THEN 9 ELSE 10 END ab
        FROM read_parquet('{CACHE}/scored_{lab}.parquet') WHERE trade_user <> '{V.AGENT}' AND impact IS NOT NULL)""")
for lab in V.LABELS: load(lab)
rows = []
for conv in ("win_pre", "win_mid", "win_post"):
    for tr_lab, te_lab in (("AUG", "SEP"), ("AUG", "OCT"), ("SEP", "OCT")):
        A = con.execute(f"SELECT u, count({conv}) n, avg({conv}) wr FROM sc_{tr_lab} GROUP BY 1 HAVING count({conv}) >= 100").fetchdf().set_index("u")
        # test-window per-bin win rate of every wallet, and of all wallets (others)
        Bw = con.execute(f"SELECT u, ib, count({conv}) n, sum({conv}) w FROM sc_{te_lab} WHERE {conv} IS NOT NULL GROUP BY 1, 2").fetchdf()
        allb = Bw.groupby("ib")[["n", "w"]].sum(); wr_bin = (allb.w / allb.n)
        base_all = allb.w.sum() / allb.n.sum()
        for k in (50, 500):
            top = A.nlargest(k, "wr").index; G = Bw[Bw.u.isin(top)]
            if G.u.nunique() < 10: continue
            def stat(Gx):
                cells = sorted(allb.index); nb = Gx.groupby("ib").n.sum().reindex(cells, fill_value=0); wb = Gx.groupby("ib").w.sum().reindex(cells, fill_value=0)
                wr_top = wb.sum() / nb.sum(); std = float((nb / nb.sum() * wr_bin.reindex(cells)).sum()); return wr_top, wr_top - base_all, wr_top - std
            wr_top, d_raw, d_adj = stat(G); byw = {u: g for u, g in G.groupby("u")}; us = list(byw); bs = []
            for _ in range(500):
                pick = rng.choice(len(us), len(us)); bs.append(stat(pd.concat([byw[us[i]] for i in pick]))[2])
            lo, hi = np.percentile(bs, [2.5, 97.5]); rows.append(dict(entry=conv, train=tr_lab, test=te_lab, top_k=k, wallets_in_test=G.u.nunique(), train_wr_top=A.loc[top, "wr"].mean(), test_wr_top=wr_top, test_wr_all=base_all,
                             diff_raw=d_raw, diff_impact_adjusted=d_adj, ci_lo=lo, ci_hi=hi))
T = pd.DataFrame(rows); T["persistent"] = (T.diff_impact_adjusted >= 0.02) & (T.ci_lo > 0)
t.p("\n" + "=" * 130 + "\nTRAIN-WINDOW TOP WALLETS vs THE SAME WALLETS IN A LATER WINDOW (entry convention x impact adjustment)\n" + "=" * 130); t.df(T, 60)
for conv in ("win_pre", "win_mid", "win_post"):
    x = T[T.entry == conv]; t.p(f"{conv}: persistent after impact adjustment in {int(x.persistent.sum())} of {len(x)} tests; mean raw diff {x.diff_raw.mean():+.3f}, mean impact-adjusted diff {x.diff_impact_adjusted.mean():+.3f}")
mid = T[T.entry == "win_mid"]
t.verdict("val03", f"MID-entry persistent in {int(mid.persistent.sum())} of {len(mid)} tests", "; ".join(f"{r.train}->{r.test} top{int(r.top_k)} raw {r.diff_raw:+.3f} adj {r.diff_impact_adjusted:+.3f} [{r.ci_lo:+.3f},{r.ci_hi:+.3f}]" for r in mid.itertuples()))
T.to_csv(f"{V.OUT}/val03_wallet_persistence.csv", index=False); t.close()
