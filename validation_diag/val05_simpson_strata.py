#!/usr/bin/env python3
"""
val05_simpson_strata.py -- X8: pooled results of idea #10 and idea2 hide opposite-signed mayhem / non-mayhem strata.  Does the pattern appear in AUG (idea #10 only: txmeta not downloaded) and OCT?
idea #10: distinct slots among the first 20 buys, organic graduates (> 60 s, <= 6 h) vs dead (never graduated within 6 h); AUC > 0.5 = more distinct slots among graduates.
idea2: compute-unit price of the r-th buy (r = 2, 3, 5), organic vs dead (txmeta join on signature; SEP and OCT only); mayhem stratum is shown with the agent's buys removed before ranking.
Sep reference (imp24, window 09-08 03:30 -> 09-12 09:00): #10 AUC pooled 0.552, non-mayhem 0.413, mayhem 0.47; idea2 AUC rank 2-5 pooled 0.48-0.50, non-mayhem 0.55-0.59.
Pre-declared rules: #10 'pattern stayed' = pooled AUC > 0.5 AND non-mayhem AUC < 0.5 (opposite signs).  idea2 'stayed' = non-mayhem AUC >= 0.53 at ranks 2-5 while pooled is within +-0.03 of 0.5.
Output: out/validation/val05_simpson_strata.txt
"""
import sys; sys.path.insert(0, "./validation_diag")
import val_common as V, pandas as pd, numpy as np
from scipy import stats
t = V.Tee("val05_simpson_strata"); con = V.connect("8GB", 8); r10 = []; r2 = []
def auc(x, y):
    x = np.asarray(x, float); y = np.asarray(y, bool); n1, n0 = y.sum(), (~y).sum()
    if n1 < 30 or n0 < 30: return np.nan, np.nan, int(n1)
    r = stats.rankdata(x); a = (r[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)
    q1, q2 = a / (2 - a), 2 * a * a / (1 + a); se = np.sqrt((a * (1 - a) + (n1 - 1) * (q1 - a * a) + (n0 - 1) * (q2 - a * a)) / (n1 * n0)); return a, se, int(n1)
for lab in V.LABELS:
    W0, W1 = V.WINDOWS[lab]; CE = V.cohort_end(lab); trf = V.win_files(con, "trade", lab); crf = V.tfiles("create", lab); grf = V.tfiles("graduate", lab)
    for tb in ("cre", "gr", "b0", "o"): con.execute(f"DROP TABLE IF EXISTS {tb}")
    con.execute(f"""CREATE TABLE cre AS SELECT mint, min(block_time) ct, bool_or(is_mayhem_mode) is_may FROM read_parquet({crf!r}) WHERE block_time >= TIMESTAMPTZ '{W0}' AND block_time <= TIMESTAMPTZ '{CE}' GROUP BY 1""")
    con.execute(f"CREATE TABLE gr AS SELECT mint, min(block_time) gt FROM read_parquet({grf!r}) GROUP BY 1")
    con.execute("""CREATE TABLE o AS SELECT c.mint, c.is_may, c.ct, CASE WHEN g.gt IS NULL OR g.gt > c.ct + INTERVAL 6 HOUR THEN 'dead' WHEN g.gt <= c.ct + INTERVAL 60 SECOND THEN 'instant' ELSE 'organic' END outcome FROM cre c LEFT JOIN gr g USING (mint)""")
    con.execute(f"""CREATE TABLE b0 AS SELECT * FROM (SELECT c.mint, t.trade_user u, t.slot, coalesce(t.tx_index, 0) txi, t.payload_hash ph, t.signature, (t.trade_user = '{V.AGENT}') is_agent, row_number() OVER (PARTITION BY t.payload_hash ORDER BY t.block_time) dd
        FROM read_parquet({trf!r}) t JOIN cre c ON c.mint = t.mint AND t.block_time >= c.ct AND t.block_time <= c.ct + INTERVAL 6 HOUR WHERE t.ix_name LIKE 'buy%' AND t.sol_amount > 0) WHERE dd = 1""")
    # ---- idea #10
    d = con.execute("""SELECT o.mint, o.is_may, o.outcome, count(DISTINCT slot) ds FROM (SELECT mint, slot, row_number() OVER (PARTITION BY mint ORDER BY slot, txi, ph) rn FROM b0) b JOIN o USING (mint) WHERE rn <= 20 GROUP BY 1, 2, 3 HAVING count(*) = 20""").fetchdf() if False else None
    d = con.execute("""SELECT o.mint, o.is_may, o.outcome, count(DISTINCT slot) ds, count(*) k FROM (SELECT mint, slot, row_number() OVER (PARTITION BY mint ORDER BY slot, txi, ph) rn FROM b0) b JOIN o USING (mint) WHERE rn <= 20 GROUP BY 1, 2, 3""").fetchdf()
    d = d[(d.k == 20) & d.outcome.isin(["organic", "dead"])]
    for name, m in (("pooled", d), ("non-mayhem", d[~d.is_may]), ("mayhem (agent included)", d[d.is_may])):
        a, se, npos = auc(m.ds, (m.outcome == "organic")); r10.append(dict(window=lab, stratum=name, launches=len(m), organic=npos, AUC=a, se=se))
    # ---- idea2 (txmeta needed)
    tm = V.TXMETA.get(lab, [])
    if tm:
        for variant in ("agent_included", "agent_removed"):
            where = "" if variant == "agent_included" else "WHERE NOT is_agent"
            con.execute("DROP TABLE IF EXISTS cand")
            con.execute(f"""CREATE TABLE cand AS SELECT mint, signature, rn FROM (SELECT mint, signature, row_number() OVER (PARTITION BY mint ORDER BY slot, txi, ph) rn FROM b0 {where}) WHERE rn <= 5""")
            con.execute("DROP TABLE IF EXISTS cu"); con.execute(f"CREATE TABLE cu AS SELECT signature, any_value(compute_unit_price) cup FROM read_parquet({tm!r}) WHERE signature IN (SELECT signature FROM cand) GROUP BY 1")
            e = con.execute("SELECT c.mint, c.rn, u.cup, o.is_may, o.outcome FROM cand c JOIN cu u USING (signature) JOIN o USING (mint) WHERE o.outcome IN ('organic', 'dead')").fetchdf()
            for rk in (2, 3, 5):
                x = e[e.rn == rk]
                for name, m in (("pooled", x), ("non-mayhem", x[~x.is_may]), ("mayhem", x[x.is_may])):
                    if variant == "agent_removed" and name != "mayhem": continue
                    a, se, npos = auc(m.cup.fillna(0), (m.outcome == "organic")); r2.append(dict(window=lab, rank=rk, stratum=name + (" (agent removed)" if variant == "agent_removed" else " (agent incl.)" if name == "mayhem" else ""), launches=len(m), organic=npos, AUC=a, se=se))
    t.p(f"{lab}: cohort launches {con.execute('SELECT count(*) FROM cre').fetchall()[0][0]:,}")
A = pd.DataFrame(r10); B = pd.DataFrame(r2)
t.p("\n" + "=" * 100 + "\nidea #10: AUC of distinct slots among the first 20 buys (organic graduates vs dead)\n" + "=" * 100); t.df(A)
t.p("\n" + "=" * 100 + "\nidea2: AUC of the r-th buyer's compute-unit price (organic graduates vs dead)\n" + "=" * 100); t.df(B)
res = []
for lab in V.LABELS:
    x = A[A.window == lab].set_index("stratum").AUC; res.append(f"#10 {lab}: pooled {x.get('pooled', np.nan):.3f}, non-mayhem {x.get('non-mayhem', np.nan):.3f} -> {'pattern stayed (opposite signs)' if x.get('pooled', 0) > 0.5 and x.get('non-mayhem', 1) < 0.5 else 'pattern NOT present'}")
for lab in ("SEP", "OCT"):
    y = B[(B.window == lab)]
    if len(y):
        nm = y[y.stratum == "non-mayhem"].AUC.values; po = y[y.stratum == "pooled"].AUC.values
        res.append(f"idea2 {lab}: non-mayhem AUC ranks 2/3/5 = {'/'.join(f'{v:.3f}' for v in nm)}, pooled {'/'.join(f'{v:.3f}' for v in po)} -> {'stayed' if (nm >= 0.53).all() and (abs(po - 0.5) <= 0.03).all() else 'changed'}")
for r in res: t.p("  " + r)
t.verdict("val05", "see lines", "; ".join(res)); A.to_csv(f"{V.OUT}/val05_idea10.csv", index=False); B.to_csv(f"{V.OUT}/val05_idea2.csv", index=False); t.close()
