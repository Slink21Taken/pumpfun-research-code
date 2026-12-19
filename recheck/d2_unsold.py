#!/usr/bin/env python3
"""d2_unsold.py -- final skim 2026-12-12: positions without any recorded sale are booked at the 24-h mark; part of those tokens were moved to another wallet (found for DFlow, new_ideas_results.txt 18.3). Do per-wallet results survive without them?
 P2 H3 persistence (training B02-B07 -> B08-B12), P14 H1 pooled returns by role, P6 L1 / L3 (wallet effects slope and selection). Same definitions as s_p2 / s_p14 / s4_p6; variant = only positions with at least one sale within 24 h (cells re-averaged)."""
import sys; sys.path.insert(0, "./newideas"); from nlib import *; import fe
P = L.Log(f"{PROJ}/out/recheck/d2_unsold.txt"); c = con("4GB", 3); TR = ["B02", "B03", "B04", "B05", "B07"]; o = []
AB = "CASE WHEN role = 'g pool only' THEN 9 WHEN ds = 0 THEN 0 WHEN ds <= 2 THEN 1 WHEN ds <= 25 THEN 2 WHEN ds <= 200 THEN 3 WHEN ds <= 2000 THEN 4 ELSE 5 END"
for nm, w in (("all positions (as logged)", "true"), ("sold at least once", "ns > 0")):
    M = []
    for b in TR + CONF: c.execute(f"CREATE OR REPLACE TABLE a AS SELECT wid, r - avg(r) OVER (PARTITION BY d, ab, big) x FROM (SELECT wid, least(greatest((cash + mk) / buy, -1), 10) r, (t // 86400000) d, {AB} ab, buy > .5 big FROM '{BASE}/rl_{b}.parquet' WHERE role <> 'a creator' AND NOT xfer AND buy >= .01 AND {w})"); M.append(c.execute("SELECT wid, sum(x) s, count(*) n FROM a GROUP BY 1").df().assign(b=b))
    M = pd.concat(M); t = M[M.b.isin(TR)].groupby("wid")[["s", "n"]].sum(); t = t[t.n >= 20]; t = (t.s / t.n).rename("m"); r = dict(check="P2 rank correlation training -> block", positions=nm)
    for b in CONF: z = M[(M.b == b) & (M.n >= 20)].set_index("wid"); j = (z.s / z.n).rename("y").to_frame().join(t, how="inner"); r[b] = j.m.corr(j.y, "spearman")
    o.append(r)
    for ro in ("a creator", "b sniper 0", "c sniper 1-2", "e follower", "f rest", "g pool only"):
        r = dict(check=f"P14 pooled 24-h return, {ro}", positions=nm)
        for b in CONF: r[b] = c.execute(f"SELECT sum(cash + mk) / sum(buy) FROM '{BASE}/rl_{b}.parquet' WHERE role = '{ro}' AND NOT xfer AND buy > 0 AND {w}").fetchall()[0][0]
        o.append(r)
r = dict(check="share of outside positions without any sale", positions="")
for b in CONF: r[b] = c.execute(f"SELECT avg((ns = 0)::INT) FROM '{BASE}/rl_{b}.parquet' WHERE role <> 'a creator' AND NOT xfer").fetchall()[0][0]
P(pd.DataFrame(o + [r]).round(3).to_string(index=False)); A, Z = ms("2026-09-13"), END_MS
for nm, w in (("all positions (as logged)", "true"), ("sold at least once", "ns > 0")):
    c.execute("CREATE OR REPLACE TABLE a AS " + " UNION ALL ".join(f"SELECT q.wid, kk.k, kk.f0, r - avg(r) OVER (PARTITION BY d, ab, big) x FROM (SELECT wid, mid, least(greatest((cash + mk) / buy, -1), 10) r, (t // 86400000) d, {AB} ab, buy > .5 big FROM '{BASE}/rl_{b}.parquet' WHERE role NOT IN ('a creator', 'g pool only') AND NOT xfer AND buy >= .01 AND {w}) q LEFT JOIN '{BASE}/kk_{b}.parquet' kk USING (wid, mid)" for b in CONF))
    c.execute("CREATE OR REPLACE TABLE mk AS SELECT wid, max(k) mk, min(f0) f0 FROM (" + " UNION ALL ".join(f"SELECT wid, k, f0 FROM '{BASE}/kk_{b}.parquet' WHERE f0 >= {A}" for b in CONF) + ") GROUP BY 1")
    d = c.execute(f"SELECT a.wid, a.k, a.x, mk.mk, mk.f0 FROM a JOIN mk USING (wid) WHERE a.k <= 100 AND a.f0 >= {A} ORDER BY wid, k").df(); q = d[d.mk >= 105]; e, s, n = fe.ols(q.x, np.log10(q.k.to_numpy(float)), [q.wid], q.wid); u = d[d.f0 < A + 10 * 86400000]; f, l, sv = u.k <= 5, u.k > 50, u.mk >= 100; tot = u.x[l].mean() - u.x[f].mean(); wi = u.x[l & sv].mean() - u.x[f & sv].mean()
    P(f"P6, {nm}: slope per tenfold experience {e[0]:+.4f} [{e[0] - 1.96 * s[0]:+.4f},{e[0] + 1.96 * s[0]:+.4f}]; experience premium {tot:+.4f}, inside wallets {wi:+.4f}, share of selection {1 - wi / tot:.2f}")
P("# FINISHED")
