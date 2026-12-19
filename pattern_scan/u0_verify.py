#!/usr/bin/env python3
"""u0_verify.py -- recompute 50 random rows of every feature table with separate code (raw rows fetched by key, arithmetic in pandas), and check row counts against the source tables."""
from u_lib import *
import duckdb
P = Log("u0_verify"); c = duckdb.connect(); c.execute("SET threads=3; SET memory_limit='3GB'"); rng = np.random.default_rng(99); bad = 0
def cmp(name, a, b, tol=1e-6):
    global bad
    a, b = np.asarray(a, float), np.asarray(b, float); ok = np.isclose(a, b, rtol=tol, atol=tol, equal_nan=True); bad += int((~ok).sum()); P(f"   {name:10s} {ok.sum()}/{len(ok)} equal" + ("" if ok.all() else f"  e.g. {a[~ok][:3]} vs {b[~ok][:3]}"))
AGW = c.execute(f"SELECT wid FROM '{PROJ}/out/swap_extract/wallets.parquet' WHERE wallet = 'BwWK17cbHxwWBKZkUYvzxLcNQ1YVyaFezduWbtm2de6s'").fetchall()[0][0]
# ---- row counts ----
for b in SEARCH + CHECK:
    n3 = c.execute(f"SELECT count(*) FROM '{SA}/s3_{b}.parquet'").fetchall()[0][0]; nN = c.execute(f"SELECT count(*) FROM '{BASE}/lab_{b}.parquet' WHERE NOT may AND NOT zr AND n_curve > 0 AND msk = 0 AND full24 AND NOT coalesce(gt - ct <= 1000, false)").fetchall()[0][0]
    P(f"rows {b}: s3 {n3} vs population N {nN} -> {'OK' if n3 == nN else 'MISMATCH'}"); bad += n3 != nN
n1 = c.execute(f"SELECT count(*) FROM '{SA}/s1_B07.parquet'").fetchall()[0][0]; n1b = c.execute(f"SELECT count(*) FROM '{BASE}/ap_B07.parquet' a JOIN '{SA}/npos_all.parquet' n USING (wid) WHERE n.npos <= 5 AND a.app IN ('direct', 'direct + other', 'own program', 'Axiom', 'Pump App', 'Terminal', 'GMGN', 'Trojan')").fetchall()[0][0]
P(f"rows s1: {n1} vs ap_B07 selection {n1b} (difference = rows without a cl_ match)")
# ---- S3: 50 launches of B03 ----
b = "B03"; S = pd.read_parquet(f"{SA}/s3_{b}.parquet"); S = S.iloc[rng.choice(len(S), 50, replace=False)]; q = ",".join(map(str, S.mid))
T = c.execute(f"SELECT mid, seq, wid, t, sol, b, ok FROM '{BASE}/tr_{b}.parquet' WHERE mid IN ({q})").df(); LA = c.execute(f"SELECT mid, cwid, ct FROM '{BASE}/la.parquet'").df()
P(f"\nS3 {b}, 50 launches")
r = []
for _, s in S.iterrows():
    t = T[(T.mid == s.mid) & T.b & T.ok & (T.wid != AGW) & (T.t <= s.ct + 60000)].sort_values("seq"); g = t.t.diff().dropna()
    cw = LA.loc[LA.mid == s.mid, "cwid"].iloc[0]; prev = LA[(LA.cwid == cw)]; prev = ((prev.ct < s.ct) | ((prev.ct == s.ct) & (prev.mid < s.mid))).sum()
    r.append((len(t), t.wid.nunique(), t.sol.sum() / 1e9, g.median() if len(g) else np.nan, (t.sol.map(t.sol.value_counts()) > 1).mean() if len(t) else np.nan, prev))
r = np.array(r, float)
for i, col in enumerate(["nb60", "nw60", "sol60", "gmed", "eq60", "cr_prev"]): cmp(col, S[col].to_numpy(float), r[:, i])
# ---- S2: 50 wallets of B04 ----
b = "B04"; S = pd.read_parquet(f"{SA}/s2_{b}.parquet"); S = S.iloc[rng.choice(len(S), 50, replace=False)]; q = ",".join(map(str, S.wid))
N = c.execute(f"SELECT mid, cslot FROM '{BASE}/lab_{b}.parquet' WHERE NOT may AND NOT zr AND n_curve > 0 AND msk = 0 AND full24 AND NOT coalesce(gt - ct <= 1000, false)").df()
E = c.execute(f"SELECT mid, wid, t, slot, sol FROM '{BASE}/en_{b}.parquet' WHERE wid IN ({q})").df(); PO = c.execute(f"SELECT * FROM '{BASE}/po_{b}.parquet' WHERE wid IN ({q})").df()
E = E.merge(N, on="mid").merge(PO, on=["mid", "wid"]); E = E[~(E.cre | E.itx)]
P(f"\nS2 {b}, 50 wallets"); r = []
for _, s in S.iterrows():
    e = E[E.wid == s.wid]; hold = ((e.ts0 - e.tb0) / 1000.0).fillna(86400.0)
    po = PO[(PO.wid == s.wid) & (PO.nbc == 0) & (PO.nbp > 0) & ~PO.cre & ~PO.mega & PO.mid.isin(N.mid)]
    r.append((len(e), (e.slot - e.cslot).median(), e.sol.median(), hold.median(), (e.nbc + e.nbp).mean(), (e.nsc + e.nsp).mean(), len(po)))
r = np.array(r, float)
for i, col in enumerate(["npos", "ds_med", "st_med", "ho_med", "nb_mean", "ns_mean"]): cmp(col, S[col].to_numpy(float), r[:, i])
cmp("pool_sh~", S.pool_sh.to_numpy(float), r[:, 6] / (r[:, 0] + r[:, 6]), tol=0.05)   # boost-vault positions are not removed here: approximate
# ---- S1: 50 rows ----
S = pd.read_parquet(f"{SA}/s1_B07.parquet"); S = S.iloc[rng.choice(len(S), 50, replace=False)]; key = ",".join(f"({m},{s})" for m, s in zip(S.mid, S.seq))
CL = c.execute(f"SELECT mid, seq, cu, pd FROM '{BASE}/cl_B07.parquet' WHERE (mid, seq) IN ({key})").df(); TX = c.execute(f"SELECT mid, seq, pf, tip FROM '{BASE}/tx_B07.parquet' WHERE (mid, seq) IN ({key})").df()
TR = c.execute(f"SELECT mid, seq, sol, fee, cfee FROM '{BASE}/tr_B07.parquet' WHERE (mid, seq) IN ({key})").df(); X1 = S.merge(CL, on=["mid", "seq"], suffixes=("", "_v")).merge(TX, on=["mid", "seq"], how="left", suffixes=("", "_v")).merge(TR, on=["mid", "seq"], suffixes=("", "_t"))
def rnd(x): return (np.abs(x - np.round(x / 1e6) * 1e6) <= 3) & (x >= 1e7)
P("\nS1 B07, 50 rows"); cmp("cu", X1.cu, X1.cu_v); cmp("pf", X1.pf, X1.pf_v); cmp("tip", X1.tip, X1.tip_v); P(f"   pd         {(X1['pd'] == X1['pd_v']).sum()}/50 equal"); bad += int((X1['pd'] != X1['pd_v']).sum())
cmp("rnd", X1.rnd.astype(float), (rnd(X1.sol_t) | rnd(X1.sol_t + X1.fee + X1.cfee) | rnd(X1.sol_t * 1.0125)).astype(float)); cmp("sol", X1.sol, X1.sol_t / 1e9)
ws = ",".join(map(str, S.wid.unique())); n = sum(c.execute(f"SELECT wid, count(DISTINCT mid) n FROM '{BASE}/tr_B{i:02d}.parquet' WHERE b AND wid IN ({ws}) GROUP BY 1").df().set_index("wid").n.reindex(S.wid.unique()).fillna(0) for i in range(13))
cmp("npos", S.drop_duplicates("wid").npos.to_numpy(float), n.reindex(S.drop_duplicates("wid").wid).to_numpy(float))
P(f"\nVERIFY: {bad} mismatches (pool_sh compared with 5% tolerance)")
