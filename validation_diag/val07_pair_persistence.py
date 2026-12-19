#!/usr/bin/env python3
"""
val07_pair_persistence.py -- #6: wallets with IDENTICAL mint sets (exact signer/wallet pairs, 175 pairs / 227 wallets in the Sep date_dir, self-paid, not co-signers).  Do such groups exist in AUG and OCT, and do the same wallets keep operating together?
SIMPLE version: trade_user instead of first_signer (99.96% of those wallets' trades are self-paid, imp25); buy rows only; (mint, wallet) distinct within the 4.9-day window; mints with > 300 distinct buyers keep 300 (smallest md5 of wallet);
wallets with >= 30 mints (shorter window than the 12-day date_dir of imp25, which used >= 50); groups = identical mint sets (md5 of the sorted mint list).  Persistence: wallets of a train-window group -> are they active and do they sit in the SAME group again in a later window?
Pre-declared rule: structure 'stayed' if the later window has groups of the same kind (>= 50% of the train window's group count per day of window).  Persistent if >= 20% of train-group wallets are again in a group together with an identical partner set.
Output: out/validation/val07_pair_persistence.txt
"""
import sys; sys.path.insert(0, "./validation_diag")
import val_common as V, pandas as pd, numpy as np
t = V.Tee("val07_pair_persistence"); con = V.connect("8GB", 8); MINM = 30; CAP = 300; rows = []
for lab in V.LABELS:
    W0, W1 = V.WINDOWS[lab]; trf = V.win_files(con, "trade", lab)
    for tb in ("mw", "wg"): con.execute(f"DROP TABLE IF EXISTS {tb}_{lab}")
    con.execute(f"""CREATE TABLE mw_{lab} AS SELECT mint, trade_user u FROM (SELECT mint, trade_user, row_number() OVER (PARTITION BY mint ORDER BY md5(trade_user)) r FROM (SELECT DISTINCT mint, trade_user FROM read_parquet({trf!r})
        WHERE block_time >= TIMESTAMPTZ '{W0}' AND block_time <= TIMESTAMPTZ '{W1}' AND ix_name LIKE 'buy%')) WHERE r <= {CAP}""")
    con.execute(f"""CREATE TABLE wg_{lab} AS SELECT u, n, h, count(*) OVER (PARTITION BY h) gsize FROM (SELECT u, count(*) n, md5(string_agg(mint, ',' ORDER BY mint)) h FROM mw_{lab} GROUP BY 1 HAVING count(*) >= {MINM})""")
    g = con.execute(f"SELECT count(*) wallets_ge{MINM}, count(DISTINCT h) FILTER (WHERE gsize >= 2) groups, count(*) FILTER (WHERE gsize >= 2) wallets_in_groups, count(*) FILTER (WHERE gsize = 2) / 2 pairs FROM wg_{lab}").fetchdf(); g["window"] = lab
    days = (pd.Timestamp(W1) - pd.Timestamp(W0)) / pd.Timedelta(days=1); g["groups_per_day"] = g.groups / days; rows.append(g)
G = pd.concat(rows); t.p("\nexact mint-set groups per window (wallets with >= %d mints, identical sets):" % MINM); t.df(G[["window"] + [c for c in G.columns if c != "window"]])
pr = []
for tr_, te_ in (("SEP", "OCT"), ("AUG", "SEP"), ("AUG", "OCT")):
    x = con.execute(f"""SELECT count(*) train_wallets_in_groups, count(*) FILTER (WHERE EXISTS (SELECT 1 FROM mw_{te_} m WHERE m.u = a.u)) active_in_test,
        count(*) FILTER (WHERE b.u IS NOT NULL) in_test_ge{MINM}_mints, count(*) FILTER (WHERE b.gsize >= 2) in_a_test_group,
        count(*) FILTER (WHERE b.gsize >= 2 AND EXISTS (SELECT 1 FROM wg_{tr_} a2 JOIN wg_{te_} b2 ON a2.u = b2.u WHERE a2.h = a.h AND b2.h = b.h AND a2.u <> a.u)) with_a_train_partner_in_same_test_group
        FROM wg_{tr_} a LEFT JOIN wg_{te_} b USING (u) WHERE a.gsize >= 2""").fetchdf(); x["train"] = tr_; x["test"] = te_; pr.append(x)
P = pd.concat(pr); P["share_active"] = P.active_in_test / P.train_wallets_in_groups; P["share_with_partner_again"] = P.with_a_train_partner_in_same_test_group / P.train_wallets_in_groups
t.p("\npersistence of train-window group wallets in a later window:"); t.df(P[["train", "test", "train_wallets_in_groups", "active_in_test", "in_test_ge30_mints", "in_a_test_group", "with_a_train_partner_in_same_test_group", "share_active", "share_with_partner_again"]])
gp = G.set_index("window").groups_per_day
res = [f"groups per day SEP {gp['SEP']:.1f}, AUG {gp['AUG']:.1f} ({'stayed' if gp['AUG'] >= 0.5 * gp['SEP'] else 'DRIFTED'}), OCT {gp['OCT']:.1f} ({'stayed' if gp['OCT'] >= 0.5 * gp['SEP'] else 'DRIFTED'})"]
for r in P.itertuples(): res.append(f"{r.train}->{r.test}: {r.share_active:.0%} of group wallets active again, {r.share_with_partner_again:.0%} again with an identical partner ({'persistent' if r.share_with_partner_again >= 0.2 else 'not persistent'})")
for r in res: t.p("  " + r)
t.verdict("val07", "see lines", "; ".join(res)); G.to_csv(f"{V.OUT}/val07_groups.csv", index=False); P.to_csv(f"{V.OUT}/val07_persistence.csv", index=False); t.close()
