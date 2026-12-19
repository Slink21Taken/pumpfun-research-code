#!/usr/bin/env python3
"""u0_features.py -- feature tables of the separate analysis (seperate_analysis.txt v2, rules out/separate_analysis/rules.txt).
 out/separate_analysis/
   npos_all.parquet   wid -> number of curve positions (distinct tokens with a buy) in the WHOLE corpus (B00-B12)
   s3_<b>.parquet     one row per launch of population N (cw_<b>): raw features, no outcome
   s2_<b>.parquet     one row per wallet with >= 20 curve positions of population N in block b (creators' own tokens and the mayhem agent excluded): raw features
   s1_B07.parquet     one row per first curve buy (ap_B07) by a wallet with 1-5 positions in the corpus; app in direct / direct + other / own program = S1 rows, five named apps = planted rows for T1
   s1d_B07.parquet    descriptive columns of the same rows (never used to form groups): no-sale, return, role, side program, app
 Resumable (skips existing files).  Raw values only; logs / scaling happen in u1 / u2."""
import sys; sys.path.insert(0, "./newideas")
from nlib import *
SA = f"{PROJ}/out/separate_analysis"; os.makedirs(SA, exist_ok=True)
ALL = ["B%02d" % i for i in range(13)]
P = Log("../separate_analysis/u0_features")
NSQL = "NOT may AND NOT zr AND n_curve > 0 AND msk = 0 AND full24 AND NOT coalesce(\"gt\" - ct <= 1000, false)"
ROUND = lambda x: f"(abs(({x}) - round(({x}) / 1e6) * 1e6) <= 3 AND ({x}) >= 1e7)"
c = con("4GB", 3); ag = c.execute(f"SELECT wid FROM '{X}/wallets.parquet' WHERE wallet = '{AG}'").fetchall()[0][0]; P("mayhem agent wid", ag)

# ---------- positions per wallet in the whole corpus ----------
if not os.path.exists(f"{SA}/npos_all.parquet"):
    for b in ALL:
        if not os.path.exists(f"{SA}/tmp_np_{b}.parquet"): put(c, f"SELECT wid, count(DISTINCT mid) n FROM '{BASE}/tr_{b}.parquet' WHERE b GROUP BY 1", f"{SA}/tmp_np_{b}.parquet")
    put(c, f"SELECT wid, sum(n)::BIGINT npos FROM read_parquet({[f'{SA}/tmp_np_{b}.parquet' for b in ALL]!r}) GROUP BY 1", f"{SA}/npos_all.parquet")
    for b in ALL: os.remove(f"{SA}/tmp_np_{b}.parquet")
    P("npos_all", c.execute(f"SELECT count(*), sum((npos <= 5)::INT) FROM '{SA}/npos_all.parquet'").fetchall())

# ---------- S3: launches ----------
for b in VALID:
    f = f"{SA}/s3_{b}.parquet"
    if os.path.exists(f): continue
    t0 = time.time()
    c.execute(f"CREATE OR REPLACE TABLE n AS SELECT w.mid, w.ct, w.lw, w.cslot, w.dev0, w.slot0, w.nslot0, w.t22, w.nlen, coalesce(w.host, '') host, w.n0, w.h_prev FROM '{BASE}/cw_{b}.parquet' w")
    c.execute(f"CREATE OR REPLACE TABLE b60 AS SELECT t.mid, t.wid, t.t, t.sol, t.t - lag(t.t) OVER (PARTITION BY t.mid ORDER BY t.seq) gap, count(*) OVER (PARTITION BY t.mid, t.sol) nsame FROM '{BASE}/tr_{b}.parquet' t JOIN n USING (mid) WHERE t.b AND t.ok AND t.wid <> {ag} AND t.t <= n.ct + 60000")
    c.execute("CREATE OR REPLACE TABLE g AS SELECT mid, count(*) nb60, count(DISTINCT wid) nw60, sum(sol) / 1e9 sol60, median(gap) gmed, stddev_pop(gap) / nullif(avg(gap), 0) gcv, avg((nsame > 1)::INT) eq60 FROM b60 GROUP BY 1")
    put(c, f"""SELECT n.mid, n.ct, n.dev0, n.slot0, n.nslot0, n.t22::INT t22, n.nlen, n.host, n.n0, n.h_prev, coalesce(g.nb60, 0) nb60, coalesce(g.nw60, 0) nw60, coalesce(g.sol60, 0) sol60, g.gmed, g.gcv, g.eq60,
        cr.cr_prev, coalesce(ln.pda, false)::INT pda, ((n.ct // 3600000) % 24)::INT hr
        FROM n LEFT JOIN g USING (mid) LEFT JOIN '{BASE}/ln.parquet' ln USING (mid)
        LEFT JOIN (SELECT mid, row_number() OVER (PARTITION BY cwid ORDER BY ct, mid) - 1 cr_prev FROM '{BASE}/la.parquet') cr USING (mid)""", f, "mid")
    P("S3", b, c.execute(f"SELECT count(*), avg(nb60), avg(pda), avg(cr_prev), avg(h_prev), count(gmed) FROM '{f}'").fetchall(), f"{time.time() - t0:.0f}s")

# ---------- S2: wallets with >= 20 curve positions ----------
for b in VALID:
    f = f"{SA}/s2_{b}.parquet"
    if os.path.exists(f): continue
    t0 = time.time()
    c.execute(f"CREATE OR REPLACE TABLE n AS SELECT mid, cslot, ct FROM '{BASE}/lab_{b}.parquet' WHERE {NSQL}")
    c.execute(f"""CREATE OR REPLACE TABLE e AS SELECT e.mid, e.wid, e.t, e.slot - n.cslot ds, e.ks::DOUBLE / e.nks pis, e.sol, (p.nbc + p.nbp) nb, (p.nsc + p.nsp) ns, coalesce((p.ts0 - p.tb0) / 1000.0, 86400.0) hold
        FROM '{BASE}/en_{b}.parquet' e JOIN n USING (mid) JOIN '{BASE}/po_{b}.parquet' p USING (mid, wid) WHERE NOT (p.cre OR p.itx) AND e.wid <> {ag}""")
    c.execute("CREATE OR REPLACE TABLE w AS SELECT wid FROM e GROUP BY 1 HAVING count(*) >= 20")
    c.execute(f"""CREATE OR REPLACE TABLE po AS SELECT p.mid, p.wid, p.ptb0 t FROM '{BASE}/po_{b}.parquet' p JOIN n USING (mid) JOIN w USING (wid) WHERE p.nbc = 0 AND p.nbp > 0 AND NOT p.cre AND NOT p.mega
        AND NOT EXISTS (SELECT 1 FROM '{BASE}/boost.parquet' bv WHERE bv.mid = p.mid AND bv.wid = p.wid)""")
    c.execute("CREATE OR REPLACE TABLE hh AS SELECT wid, ((t // 3600000) % 24)::INT h, count(*) k FROM (SELECT wid, t FROM e JOIN w USING (wid) UNION ALL SELECT wid, t FROM po) GROUP BY 1, 2")
    H = c.execute("SELECT * FROM hh").df(); M = H.pivot_table(index="wid", columns="h", values="k", fill_value=0).reindex(columns=range(24), fill_value=0).to_numpy(float)
    W = np.stack([np.roll(M, -s, axis=1)[:, :6].sum(1) for s in range(24)], 1).min(1) / M.sum(1)
    q6 = pd.DataFrame({"wid": H.pivot_table(index="wid", columns="h", values="k", fill_value=0).index.astype("int32"), "q6": W}); c.execute("SELECT 1").fetchall(); c.register("q6", q6)
    put(c, f"""WITH a AS (SELECT e.wid, count(*) npos, count(DISTINCT e.t // 86400000) ndays, median(ds) ds_med, quantile_cont(ds, .75) - quantile_cont(ds, .25) ds_iqr, median(pis) pis_med,
          median(sol) st_med, quantile_cont(sol, .75) - quantile_cont(sol, .25) st_iqr, count(DISTINCT sol)::DOUBLE / count(*) st_dist, median(hold) ho_med, quantile_cont(hold, .75) - quantile_cont(hold, .25) ho_iqr,
          avg(nb) nb_mean, avg(ns) ns_mean, count(DISTINCT e.t // 3600000) nhours FROM e JOIN w USING (wid) GROUP BY 1),
        pp AS (SELECT wid, count(*) npool FROM po GROUP BY 1)
        SELECT a.*, a.npos::DOUBLE / a.ndays pos_day, coalesce(pp.npool, 0)::DOUBLE / (a.npos + coalesce(pp.npool, 0)) pool_sh, lm.np::DOUBLE / nullif(lm.n, 0) rnd_sh, q6.q6
        FROM a LEFT JOIN pp USING (wid) LEFT JOIN '{BASE}/lm_{b}.parquet' lm USING (wid) LEFT JOIN q6 USING (wid)""", f, "wid")
    c.unregister("q6")
    if b == "B07":   # fee columns, B07 only (rules: not used in the cross-block runs)
        put(c, f"""SELECT r.wid, median(r.pf0) pf_med, median(r.tip0) tip_med, avg((r.tp0 > 0)::INT) tip_sh, max(cm.sh) cu_modal_sh FROM '{BASE}/rl_{b}.parquet' r JOIN '{f}' s USING (wid)
            LEFT JOIN (SELECT wid, max(n)::DOUBLE / sum(n) sh FROM (SELECT a.wid, c.cu, count(*) n FROM '{BASE}/ap_{b}.parquet' a JOIN '{BASE}/cl_{b}.parquet' c USING (mid, seq) GROUP BY 1, 2) GROUP BY 1) cm USING (wid)
            WHERE r.role NOT IN ('a creator', 'g pool only') GROUP BY 1""", f"{SA}/s2fee_B07.parquet", "wid")
    P("S2", b, c.execute(f"SELECT count(*), median(npos), avg(rnd_sh), count(rnd_sh), avg(q6), avg(pool_sh) FROM '{f}'").fetchall(), f"{time.time() - t0:.0f}s")

# ---------- S1: throwaway first buys, B07 ----------
b = "B07"; f = f"{SA}/s1_{b}.parquet"
if not os.path.exists(f):
    t0 = time.time()
    c.execute(f"""CREATE OR REPLACE TABLE a AS SELECT a.mid, a.wid, a.seq, a.t, a.slot, a.ds, a.ks, a.nks, a.rk, a.rc, a.sol, a.app, a.par, np.npos FROM '{BASE}/ap_{b}.parquet' a JOIN '{SA}/npos_all.parquet' np USING (wid)
        WHERE np.npos <= 5 AND a.app IN ('direct', 'direct + other', 'own program', 'Axiom', 'Pump App', 'Terminal', 'GMGN', 'Trojan')""")
    put(c, f"""SELECT a.mid, a.wid, a.seq, a.t, a.app IN ('direct', 'direct + other', 'own program') s1, a.app, cl.cu, cl.cup, cl.pd, cl.ntr, tx.pf, tx.tip, tx.tp, tx.ns nsig, a.sol, {ROUND('tr.sol')} OR {ROUND('tr.sol + tr.fee + tr.cfee')} OR {ROUND('tr.sol * 1.0125')} rnd,
        a.ds, a.ks, a.nks, a.rk, a.rc, ((a.t // 3600000) % 24)::INT hr, a.npos
        FROM a JOIN '{BASE}/cl_{b}.parquet' cl USING (mid, seq) LEFT JOIN '{BASE}/tx_{b}.parquet' tx USING (mid, seq) JOIN '{BASE}/tr_{b}.parquet' tr USING (mid, seq)""", f, "mid, seq")
    put(c, f"""SELECT s.mid, s.wid, s.seq, s.app, cl.par, cl.side, r.role, r.ns = 0 nosale, r.buy, r.cash, r.mk, least(greatest((r.cash + r.mk) / r.buy, -1), 10) ret, r.hold, r.xfer
        FROM '{f}' s JOIN '{BASE}/cl_{b}.parquet' cl USING (mid, seq) JOIN '{BASE}/rl_{b}.parquet' r USING (mid, wid)""", f"{SA}/s1d_{b}.parquet", "mid, seq")
    P("S1", c.execute(f"SELECT s1, app, count(*), count(DISTINCT wid), count(pf), avg(rnd::INT) FROM '{f}' GROUP BY 1, 2 ORDER BY 1, 3 DESC").fetchall(), f"{time.time() - t0:.0f}s")
    P("S1 desc rows", c.execute(f"SELECT count(*), avg(nosale::INT) FROM '{SA}/s1d_{b}.parquet'").fetchall())
P.done()
