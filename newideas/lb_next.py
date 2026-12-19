#!/usr/bin/env python3
"""lb_next.py -- profit leaderboard Q3 (rules out/lb5/rules.txt): the top 1,000 of block k in block k+1 (persistence against activity-matched controls) and copying them in k+1.
 Reads out/lb5/w_<b>, top_<b>, ctop_<b>, pos_<b> (lb_board.py)."""
from nlib import *
OUT = f"{PROJ}/out/lb5"; P = Log("lb_next"); c = con("4500MB", 4); H24 = 86_400_000
PAIRS = [(VALID[i], VALID[i + 1]) for i in range(len(VALID) - 1)]; CONFP = [p for p in PAIRS if p[0] in CONF]
P(f"pairs {PAIRS}; confirmation pairs (verdict) {CONFP}")
def grp(Wk1, ids, top1):
    a = Wk1[Wk1.wid.isin(ids)]; return dict(n=len(ids), active=len(a) / len(ids), again_top=int(top1.isin(ids).sum()), pooled=a.pnl.sum() / a.stake.sum(), clean_pooled=a.pnl_O.sum() / max(a.stake_O.sum(), 1e-9), profitable=(a.pnl > 0).mean(), med_pnl=a.pnl.median(), pnl_sum=a.pnl.sum())
rows, cp = [], []
for k, k1 in PAIRS:
    Wk = pd.read_parquet(f"{OUT}/w_{k}.parquet").sort_values("pnl", ascending=False).reset_index(drop=True); Wk1 = pd.read_parquet(f"{OUT}/w_{k1}.parquet")
    top = pd.read_parquet(f"{OUT}/top_{k}.parquet"); ctop = pd.read_parquet(f"{OUT}/ctop_{k}.parquet"); top1 = pd.read_parquet(f"{OUT}/top_{k1}.parquet").wid
    Wk["dn"] = pd.qcut(Wk.npos.rank(method="first"), 10, labels=False); Wk["ds"] = pd.qcut(Wk.stake.rank(method="first"), 10, labels=False); pool = Wk.iloc[5000:]; rng = np.random.default_rng(0)
    def ctrl(ids):
        L_ = Wk[Wk.wid.isin(ids)]; out = []
        for (a, s), n in L_.groupby(["dn", "ds"]).size().items():
            cand = pool[(pool.dn == a) & (pool.ds == s)].wid.to_numpy()
            if len(cand): out.extend(rng.choice(cand, n, replace=True))
        return pd.Series(out)
    for name, ids in [("raw top 1,000", top.wid), ("clean top 1,000", ctop.wid), ("survivors", top.wid[top.surv])]:
        if len(ids) == 0: rows.append(dict(pair=f"{k}->{k1}", group=name, n=0)); continue
        cw = ctrl(ids); rows.append(dict(pair=f"{k}->{k1}", group=name, **grp(Wk1, set(ids), top1))); rows.append(dict(pair=f"{k}->{k1}", group=name + " CONTROL", **grp(Wk1, set(cw), top1), unique_controls=cw.nunique()))
    # ---------- copying the raw and the clean top 1,000 of block k in block k1
    c.execute(f"CREATE OR REPLACE TABLE lab AS SELECT mid, ct FROM '{BASE}/lab_{k1}.parquet'")
    for name, ids in [("raw", top.wid), ("clean", ctop.wid)]:
        c.execute("SELECT 1").fetchall(); c.register("ldf", pd.DataFrame({"wid": ids.astype("int64")})); c.execute("CREATE OR REPLACE TABLE ld AS SELECT wid::INTEGER wid FROM ldf"); c.unregister("ldf")
        c.execute(f"""CREATE OR REPLACE TABLE e AS SELECT q.mid, q.wid, q.cat, lab.ct, CASE WHEN po.nbc > 0 THEN po.s0 ELSE po.ps0 END sb, coalesce(po.tb0, po.ptb0) tb, po.ts0, po.pts0, least(po.ts0, po.pts0) tsale
            FROM '{OUT}/pos_{k1}.parquet' q JOIN ld USING (wid) JOIN '{BASE}/po_{k1}.parquet' po USING (mid, wid) JOIN lab USING (mid) WHERE NOT q.may AND (po.nbc > 0 OR po.nbp > 0) AND (least(po.ts0, po.pts0) IS NULL OR coalesce(po.tb0, po.ptb0) < least(po.ts0, po.pts0))""")
        c.execute(f"CREATE OR REPLACE TABLE px AS SELECT mid, slot, t, p FROM '{BASE}/px_{k1}.parquet' WHERE mid IN (SELECT mid FROM e)")
        c.execute(f"CREATE OR REPLACE TABLE cs AS SELECT t.mid, t.wid, min(t.slot) s FROM '{BASE}/tr_{k1}.parquet' t JOIN e USING (mid, wid) WHERE NOT t.b AND t.ok AND t.t = e.ts0 GROUP BY 1, 2")
        c.execute("""CREATE OR REPLACE TABLE e2 AS WITH ps AS (SELECT e.mid, e.wid, x.slot s FROM e ASOF JOIN px x ON x.mid = e.mid AND x.t <= e.pts0 WHERE e.pts0 IS NOT NULL AND (e.ts0 IS NULL OR e.pts0 < e.ts0))
            SELECT e.*, coalesce(cs.s, ps.s) ss FROM e LEFT JOIN cs USING (mid, wid) LEFT JOIN ps USING (mid, wid)""")
        nsold = c.execute("SELECT count(*), count(tsale), count(ss) FROM e2").fetchall()[0]
        for d in (1, 2, 5, 25):
            r = c.execute(f"""WITH a AS (SELECT e2.*, x.p pb FROM e2 ASOF JOIN px x ON x.mid = e2.mid AND x.slot <= e2.sb + {d}),
                s1 AS (SELECT a.mid, a.wid, y.p ps FROM a ASOF JOIN px y ON y.mid = a.mid AND y.slot <= a.ss + {d} WHERE a.ss IS NOT NULL),
                s2 AS (SELECT a.mid, a.wid, y.p ps FROM a ASOF JOIN px y ON y.mid = a.mid AND y.t <= a.ct + {H24} WHERE a.tsale IS NULL)
                SELECT a.wid, a.cat, a.tsale IS NULL unsold, coalesce(s1.ps, s2.ps) / a.pb * 0.9875 / 1.0125 - 1 r FROM a LEFT JOIN s1 USING (mid, wid) LEFT JOIN s2 USING (mid, wid) WHERE coalesce(s1.ps, s2.ps) IS NOT NULL ORDER BY a.wid, a.mid""").df()
            r["rc"] = np.minimum(r.r, 10)
            for sub, rr in [("all", r), ("leader is launcher (L)", r[r.cat == "L"]), ("leader not launcher", r[r.cat != "L"]), ("leader sold", r[~r.unsold])]:
                if len(rr) < 30: cp.append(dict(pair=f"{k}->{k1}", board=name, d=d, subset=sub, copies=len(rr))); continue
                rr = rr.reset_index(drop=True); ci = cboot(rr, "wid", lambda w: (w * rr.rc).sum() / w.sum(), 500)
                cp.append(dict(pair=f"{k}->{k1}", board=name, d=d, subset=sub, copies=len(rr), leaders=rr.wid.nunique(), mean=rr.rc.mean(), lo=ci[0], hi=ci[1], median=rr.r.median(), win=(rr.r > 0).mean(), top_leader_share=rr.groupby("wid").size().max() / len(rr)))
        P(f"{k}->{k1} {name}: leader positions copied {nsold[0]:,} (sold {nsold[1]:,}, sale slot found {nsold[2]:,})")
R = pd.DataFrame(rows); R.to_csv(f"{OUT}/q3_persist.csv", index=False); CP = pd.DataFrame(cp); CP.to_csv(f"{OUT}/q3_copy.csv", index=False)
P("\nQ3a PERSISTENCE (block k+1 results of the block-k groups; controls = one wallet per leader from the same decile of positions x decile of stake in k, outside the top 5,000)\n" + R.round(4).to_string(index=False))
P("\nQ3b COPYING (copier buys d slots after the leader's first buy, sells d slots after the leader's first sale or at 24 h; 1.25% fee each way; return capped at +1,000%; 95% interval by leader-cluster bootstrap)\n" + CP.round(4).to_string(index=False))
v = CP[(CP.board == "raw") & (CP.d == 1) & (CP.subset == "all") & CP.pair.isin([f"{a}->{z}" for a, z in CONFP])]
P(f"\nLB3 (copying the 5-day leaderboard loses): upper bound < 0 at d = 1 in {(v.hi < 0).sum()} of {len(v)} confirmation pairs (needs >= 3) -> {'CONFIRMED' if (v.hi < 0).sum() >= 3 else 'NOT CONFIRMED'}")
P.done()
