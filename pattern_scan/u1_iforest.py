#!/usr/bin/env python3
"""u1_iforest.py <s3|s2> -- isolation forest of the separate analysis (rules.txt).  500 trees, 2,048 rows per tree, seeds 0..9, score = mean of -score_samples.
 T1 planted: 50 real rows, 3 random NON-BINARY features replaced by the 99.9th or 0.1th percentile (random) -> >= 40 in the top 1%.
 S3 also T1 drift: forest fitted on B01-B05, applied to B07 (scaled inside B07): flagged share after 2026-09-12 15:00 UTC >= 2x before, and creator-field != launcher flagged >= 3x the others after it.
 Output: <kind>_if_scores.parquet (row keys + score), u1_<kind>.txt.  The top 200 are read in groups by the feature with the largest |scaled value|."""
from u_lib import *
from sklearn.ensemble import IsolationForest
kind = sys.argv[1]; P = Log(f"u1_{kind}"); SEEDS = range(10)
def forest(Xfit, Xs):
    s = np.zeros(len(Xs))
    for sd in SEEDS: s += -IsolationForest(n_estimators=500, max_samples=2048, random_state=sd, n_jobs=3).fit(Xfit).score_samples(Xs)
    return s / len(SEEDS)
t0 = time.time(); d, X, cols, binc = mat(kind, SEARCH); P(kind, "rows", len(d), "per block", d.blk.value_counts().sort_index().to_dict(), "features", len(cols)); P("columns", cols)
key = ["mid"] if kind == "s3" else ["wid"]
# ---- T1 planted ----
rng = np.random.default_rng(12345); cont = [i for i, c in enumerate(cols) if c not in binc]
idx = rng.choice(len(X), 50, replace=False); Xp = X[idx].copy(); hi, lo = np.percentile(X, 99.9, axis=0), np.percentile(X, 0.1, axis=0); plan = []
for r in range(50):
    fs = rng.choice(cont, 3, replace=False); sg = rng.integers(0, 2, 3)
    for f_, s_ in zip(fs, sg): Xp[r, f_] = hi[f_] if s_ else lo[f_]
    plan.append([(cols[f_], "hi" if s_ else "lo") for f_, s_ in zip(fs, sg)])
sc = forest(X, np.vstack([X, Xp])); thr = np.percentile(sc, 99); k = int((sc[len(X):] >= thr).sum())
P(f"\nT1 PLANTED: {k} of 50 planted rows in the top 1% (rule >= 40) -> {'PASS' if k >= 40 else 'FAIL'}   ({time.time() - t0:.0f}s)")
miss = [plan[i] for i in range(50) if sc[len(X) + i] < thr]; P("   missed plants (features, direction):", miss[:15])
s = sc[:len(X)]; out = d[key + ["blk"]].copy(); out["score"] = s; out.to_parquet(f"{SA}/{kind}_if_scores.parquet")
if kind == "s3":
    P("\nT1 DRIFT (S3): forest fitted on B01-B05 only, applied to B07")
    m = d.blk != "B07"; s0 = forest(X[m.to_numpy()], X); thr0 = np.percentile(s0[m.to_numpy()], 99); b7 = d[~m].copy(); b7["fl"] = s0[(~m).to_numpy()] >= thr0
    cut = int(pd.Timestamp("2026-09-12 15:00", tz="UTC").timestamp() * 1000); b7["after"] = b7.ct >= cut
    a = b7.groupby("after").fl.agg(["mean", "size"]); P(a.to_string())
    aft = b7[b7.after]; r = aft.groupby("pda").fl.agg(["mean", "size"]); P(r.to_string())
    ratio1 = a.loc[True, "mean"] / max(a.loc[False, "mean"], 1e-9); ratio2 = r.loc[1, "mean"] / max(r.loc[0, "mean"], 1e-9) if 1 in r.index else np.nan
    P(f"   after / before = {ratio1:.2f} (rule >= 2);  creator field != launcher / others after = {ratio2:.2f} (rule >= 3)  -> {'PASS' if ratio1 >= 2 and ratio2 >= 3 else 'FAIL'}")
    b7["day"] = pd.to_datetime(b7.ct, unit="ms", utc=True).dt.strftime("%m-%d %H") .str[:5]; P("   B07 flagged share by day:", b7.groupby("day").fl.mean().round(4).to_dict())
    P("   flagged share per search block when the forest is fitted on all search blocks (threshold = overall 99th pct):", pd.Series(s >= np.percentile(s, 99)).groupby(d.blk.to_numpy()).mean().round(4).to_dict())
# ---- top 200, grouped by the feature that makes them odd ----
top = np.argsort(-s)[:200]; Z = pd.DataFrame(X[top], columns=cols); dom = Z.abs().idxmax(axis=1); sgn = np.sign(Z.to_numpy()[np.arange(200), Z.abs().to_numpy().argmax(1)])
T = d.iloc[top].copy(); T["score"] = s[top]; T["odd_by"] = [f"{a}{'+' if g > 0 else '-'}" for a, g in zip(dom, sgn)]
T["odd_by2"] = [", ".join(Z.iloc[i].abs().sort_values(ascending=False).index[:3]) for i in range(200)]
P(f"\nTOP 200 by score (threshold of the top 1%: {np.percentile(s, 99):.4f}; top-200 min {s[top].min():.4f}); grouped by the feature with the largest |scaled value|:")
P(T.groupby("odd_by").agg(n=("score", "size"), blocks=("blk", lambda v: ",".join(sorted(set(v))))).sort_values("n", ascending=False).to_string())
P("\nTOP 200: three strongest features (pattern counts):"); P(T.odd_by2.value_counts().head(25).to_string())
P("\nTOP 200 by block (share of block rows):", (T.blk.value_counts() / d.blk.value_counts()).dropna().round(5).to_dict())
show = [c for c in d.columns if c not in ("ct",)]
P("\nTOP 40 rows (raw values):"); P(T[show + ["score", "odd_by"]].head(40).to_string())
P("\nmedian raw values, all rows vs top 200:"); num = [c for c in SPEC[kind]]; P(pd.DataFrame({"all": d[num].median(), "top200": T[num].median(), "top200_mean": T[num].mean()}).round(3).to_string())
if kind == "s2":
    W = wallets(T.wid.head(40)); P("\nTOP 40 wallets:", [(W.get(w, "?"), b) for w, b in zip(T.wid.head(40), T.blk.head(40))])
    rep = T.groupby("wid").size(); P("wallets that appear in the top 200 in >= 2 blocks:", int((rep >= 2).sum()), rep[rep >= 2].to_dict())
    T.to_parquet(f"{SA}/s2_if_top200.parquet")
else:
    T.to_parquet(f"{SA}/s3_if_top200.parquet")
P(f"# FINISHED in {time.time() - t0:.0f}s")
