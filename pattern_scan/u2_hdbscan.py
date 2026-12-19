#!/usr/bin/env python3
"""u2_hdbscan.py <s1|s2> [--time] -- HDBSCAN of the separate analysis (rules.txt).
 60,000 random rows (seed 0), PCA to 90% variance, sklearn HDBSCAN min_cluster_size 300 and 1,000, min_samples 50, eom.  Other rows: label of the nearest sampled row (noise -> unassigned).
 T1 (S1 only): 2,000 rows (or all there are) of Axiom, Pump App, Terminal, GMGN, Trojan mixed into the 60,000 in a SEPARATE run, labels hidden; judged at 300.  The main groups come from the S1 rows alone.
 T2 shuffled columns, T3 20 bootstrap draws (with replacement) + S2 per-block refits (>= 4 of 6) / S1 halves of B07 (split 09-10 12:00 UTC), T4 value groups, T5 known sets.  Descriptive columns are joined only after the groups are fixed.
 Output: <kind>_hdb_labels.parquet (all rows: keys, labels at 300 and 1000), u2_<kind>.txt"""
from u_lib import *
from sklearn.cluster import HDBSCAN
from sklearn.decomposition import PCA
from sklearn.neighbors import NearestNeighbors
kind = sys.argv[1]; TIME = "--time" in sys.argv; P = Log(f"u2_{kind}" + ("_time" if TIME else "")); SIZES = (300, 1000); NS = 60000; t0 = time.time()
def hdb(Y, m): return HDBSCAN(min_cluster_size=m, min_samples=50, cluster_selection_method="eom", copy=True).fit(Y).labels_
def nn_assign(Ys, lab, Y):
    nn = NearestNeighbors(n_neighbors=1).fit(Ys); _, j = nn.kneighbors(Y); return lab[j[:, 0]]
def jac(a, b): u = (a | b).sum(); return (a & b).sum() / u if u else 0.0
def best_jac(A, labs):   # A boolean mask, labs labels on the same rows -> best Jaccard against any non-noise label
    cand = np.unique(labs[A]); cand = cand[cand >= 0]; return max([jac(A, labs == m) for m in cand], default=0.0)
d, X, cols, binc = mat(kind, SEARCH); P(kind, "rows", len(d), "features", len(cols), cols)
if kind == "s1":
    plant = ~d.s1.to_numpy(); main = np.flatnonzero(~plant)
else:
    plant = np.zeros(len(d), bool); main = np.arange(len(d))
rng = np.random.default_rng(0); samp = np.sort(rng.choice(main, min(NS, len(main)), replace=False))
pca = PCA(n_components=0.90, svd_solver="full", random_state=0).fit(X[samp]); Y = pca.transform(X); P(f"PCA: {pca.n_components_} components hold {pca.explained_variance_ratio_.sum():.3f} of the variance")
if TIME:
    for m in SIZES: t1 = time.time(); l = hdb(Y[samp], m); P(f"timing m={m}: {time.time() - t1:.0f}s groups {l.max() + 1} noise {np.mean(l < 0):.3f}")
    sys.exit()
# ---------------- main fit ----------------
L = {}
for m in SIZES:
    t1 = time.time(); ls = hdb(Y[samp], m); la = nn_assign(Y[samp], ls, Y[main]); full = np.full(len(d), -2); full[main] = la; L[m] = (ls, full)
    P(f"\nMAIN m={m}: {ls.max() + 1} groups, noise {np.mean(ls < 0):.3f} of the sample; sizes (sample) {np.bincount(ls[ls >= 0]).tolist()}  ({time.time() - t1:.0f}s)")
lab = d[["mid", "wid", "seq"] if kind == "s1" else ["wid", "blk"]].copy(); lab["g300"] = L[300][1]; lab["g1000"] = L[1000][1]; lab["insamp"] = False; lab.iloc[samp, lab.columns.get_loc("insamp")] = True
lab.to_parquet(f"{SA}/{kind}_hdb_labels.parquet")
# ---------------- second run with the same seed (determinism) ----------------
ls2 = hdb(Y[samp], 300); P(f"same seed twice, m=300: identical labels = {np.array_equal(ls2, L[300][0])}")
# ---------------- T1 (S1) ----------------
if kind == "s1":
    apps = ["Axiom", "Pump App", "Terminal", "GMGN", "Trojan"]; pl = []
    for a in apps:
        ii = np.flatnonzero(d.app.to_numpy() == a); pl.append(rng.choice(ii, min(2000, len(ii)), replace=False))
    pl = np.concatenate(pl); fit = np.concatenate([samp, pl]); lt = hdb(Y[fit], 300); lp = lt[len(samp):]; appv = d.app.to_numpy()[pl]; ok = 0
    P(f"\nT1 PLANTED APPS (labels hidden; {len(pl)} planted rows: {pd.Series(appv).value_counts().to_dict()}; {lt.max() + 1} groups)")
    for a in apps:
        x = lp[appv == a]; nz = x[x >= 0]
        if len(nz) == 0: P(f"   {a}: all planted rows are noise -> not recovered"); continue
        g = np.bincount(nz).argmax(); share = np.mean(x == g); pur = np.mean(appv[lp == g] == a); rec = share >= .5 and pur >= .8; ok += rec
        P(f"   {a:9s}: group {g} holds {share:.2f} of its planted rows, purity among planted rows {pur:.2f}, group size {np.sum(lt == g)} (planted {np.sum(lp == g)}); noise {np.mean(x < 0):.2f} -> {'RECOVERED' if rec else 'not'}")
    P(f"T1: {ok} of 5 recovered (rule >= 3) -> {'PASS' if ok >= 3 else 'FAIL'}")
# ---------------- T2 noise ----------------
Xs = X[samp].copy(); r2 = np.random.default_rng(7)
for j in range(Xs.shape[1]): Xs[:, j] = Xs[r2.permutation(len(Xs)), j]
Ysh = PCA(n_components=0.90, svd_solver="full", random_state=0).fit_transform(Xs)
for m in SIZES:
    l = hdb(Ysh, m); ng, nr = l.max() + 1, L[m][0].max() + 1
    P(f"T2 SHUFFLED m={m}: {ng} groups (real {nr}); noise {np.mean(l < 0):.3f} -> {'PASS' if ng <= max(2, .2 * nr) else 'FAIL'}; shuffled group sizes {np.bincount(l[l >= 0]).tolist()[:30]}")
# ---------------- T3 bootstrap ----------------
R = {m: np.zeros((20, L[m][0].max() + 1)) for m in SIZES}; Ys = Y[samp]
for i in range(20):
    bi = np.random.default_rng(100 + i).integers(0, len(samp), len(samp)); u = np.unique(bi)
    for m in SIZES:
        lb = hdb(Ys[bi], m); lu = pd.Series(lb).groupby(bi).first().reindex(u).to_numpy(); l0 = L[m][0][u]   # label of each distinct drawn row (duplicates share their position's label)
        for g in range(L[m][0].max() + 1): R[m][i, g] = best_jac(l0 == g, lu)
    P(f"   bootstrap {i + 1}/20 done ({time.time() - t0:.0f}s)")
STAB = {m: R[m].mean(0) for m in SIZES}
for m in SIZES: P(f"T3 BOOTSTRAP m={m}: mean best Jaccard per group", STAB[m].round(2).tolist(), f"-> stable: {int((STAB[m] >= .5).sum())} of {len(STAB[m])}")
# ---------------- T3 time / block repeats ----------------
REP = {}
for m in SIZES:
    full = L[m][1]; ng = L[m][0].max() + 1
    if kind == "s1":
        half = (d.t >= int(pd.Timestamp("2026-09-10 12:00", tz="UTC").timestamp() * 1000)).to_numpy(); parts = {"first half": ~half & ~plant, "second half": half & ~plant}
    else:
        parts = {b: (d.blk == b).to_numpy() for b in SEARCH}
    res = np.zeros((len(parts), ng))
    for k, (nm, msk) in enumerate(parts.items()):
        ii = np.flatnonzero(msk); ii = np.random.default_rng(1).choice(ii, min(len(ii), NS), replace=False); lb = hdb(Y[ii], m)
        for g in range(ng): res[k, g] = best_jac(full[ii] == g, lb)
    need = 2 if kind == "s1" else 4; REP[m] = (res >= .5).sum(0) >= need
    P(f"T3 REPEAT m={m} ({' / '.join(parts)}): best Jaccard per group\n" + pd.DataFrame(res.round(2), index=list(parts)).to_string() + f"\n   comes back in >= {need}: {REP[m].astype(int).tolist()}")
# ---------------- T4 / T5 / description ----------------
if kind == "s1":
    D = pd.read_parquet(f"{SA}/s1d_B07.parquet"); D = d[["mid", "seq"]].merge(D, on=["mid", "seq"], how="left"); RAW = ["cu", "cup", "pf", "tip", "tp", "pd", "ntr", "nsig", "rnd", "sol"]
    import duckdb; c = duckdb.connect(); c.execute("SET threads=3; SET memory_limit='3GB'")
    sw = set(c.execute(f"SELECT DISTINCT wid FROM '{BASE}/sc_B07.parquet'").df().wid); fo = set(c.execute(f"SELECT DISTINCT f FROM '{BASE}/fp_B07.parquet'").df().f); lw = set(c.execute(f"SELECT DISTINCT lw FROM '{BASE}/ln.parquet'").df().lw)
    KN = {**{f"role {r}": (D.role == r).to_numpy() for r in D.role.dropna().unique()}, "swarm core": d.wid.isin(sw).to_numpy(), "follower": d.wid.isin(fo).to_numpy(), "launcher": d.wid.isin(lw).to_numpy()}
else:
    import duckdb; c = duckdb.connect(); c.execute("SET threads=3; SET memory_limit='3GB'"); RAW = list(SPEC["s2"]); KN = {}
    mr = pd.concat([c.execute(f"SELECT wid, '{b}' blk, mode(role) role FROM '{BASE}/rl_{b}.parquet' WHERE role NOT IN ('a creator') GROUP BY 1").df() for b in SEARCH if os.path.exists(f"{BASE}/rl_{b}.parquet")])
    mr = d[["wid", "blk"]].merge(mr, on=["wid", "blk"], how="left").role; KN.update({f"majority role {r}": (mr == r).to_numpy() for r in mr.dropna().unique()})
    sw = pd.concat([c.execute(f"SELECT DISTINCT wid, '{b}' blk FROM '{BASE}/sc_{b}.parquet'").df() for b in SEARCH]); KN["swarm core"] = d.merge(sw.assign(x=1), on=["wid", "blk"], how="left").x.notna().to_numpy()
    fo = pd.concat([c.execute(f"SELECT DISTINCT f wid, '{b}' blk FROM '{BASE}/fp_{b}.parquet'").df() for b in SEARCH if os.path.exists(f"{BASE}/fp_{b}.parquet")]); KN["follower"] = d.merge(fo.assign(x=1), on=["wid", "blk"], how="left").x.notna().to_numpy()
    lw = set(c.execute(f"SELECT DISTINCT lw FROM '{BASE}/ln.parquet'").df().lw); KN["launcher"] = d.wid.isin(lw).to_numpy()
    D = None
for m in SIZES:
    full = L[m][1]; ng = L[m][0].max() + 1; rows = []
    for g in range(ng):
        G = full == g; r = {"group": g, "rows": int(G.sum()), "wallets": d.wid[G].nunique(), "stab": round(STAB[m][g], 2), "repeat": bool(REP[m][g])}
        bv, bj = None, 0.0
        for col in RAW:
            v = d[col].astype(str).to_numpy(); top = pd.Series(v[G]).value_counts().index[0]; j = jac(G, v == top)
            if j > bj: bj, bv = j, f"{col}={top}"
        r["value"] = bv; r["value_jac"] = round(bj, 2); r["VALUE"] = bj >= .8
        kn = {k: v[G].mean() for k, v in KN.items()}; kk = max(kn, key=kn.get); r["known_set"] = kk; r["known_sh"] = round(kn[kk], 2); r["KNOWN"] = kn[kk] >= .8
        if kind == "s1":
            r["nosale"] = round(D.nosale[G].mean(), 3); r["ret"] = round(D.ret[G].mean(), 3); r["app"] = pd.Series(D.app[G]).value_counts(normalize=True).round(2).head(2).to_dict(); r["side"] = pd.Series(D.side[G]).value_counts(normalize=True).round(2).head(2).to_dict()
        else:
            r["blocks"] = int(d.blk[G].nunique())
        r["LEAD"] = r["stab"] >= .5 and r["repeat"] and not r["VALUE"] and not r["KNOWN"]; rows.append(r)
    T = pd.DataFrame(rows); P(f"\nGROUPS m={m} (stab = T3 bootstrap; repeat = T3 time/blocks; VALUE = T4; KNOWN = T5; LEAD = passes all):\n" + T.to_string())
    med = pd.DataFrame({g: d.loc[full == g, RAW].apply(pd.to_numeric, errors="coerce").median() for g in range(ng)}).T; med["ALL"] = np.nan
    P(f"median raw features per group m={m}:\n" + pd.concat([med.drop(columns="ALL"), d[RAW].apply(pd.to_numeric, errors="coerce").median().to_frame("ALL").T]).round(4).to_string())
    if kind == "s1":
        avg = D.nosale[full >= -1].mean(); P(f"S1 KEY QUESTION m={m}: average no-sale share {avg:.3f}; rule 'group >= 2x the average' (>= {2 * avg:.3f}) met by: {T[T.nosale >= 2 * avg].group.tolist()}")
        P("   unassigned rows: share", round(np.mean(full[main] < 0), 3), "no-sale", round(D.nosale[full == -1].mean(), 3))
    T.to_csv(f"{SA}/u2_{kind}_groups_{m}.csv", index=False)
P(f"# FINISHED in {time.time() - t0:.0f}s")
