#!/usr/bin/env python3
"""u5_sensitivity.py <s1|s2> -- POST HOC, NOT part of the frozen rules: no lead can come from it.
 Same 60,000-row sample and PCA as u2.  Grid: min_cluster_size 50 / 100 / 300 / 1000 x min_samples 5 / 15 / 50 x selection eom / leaf.
 Per setting: number of groups, noise share, adjusted Rand against the pre-registered labels (m=300, ms=50, eom) on the rows both call non-noise, and whether each pre-registered group is found again (best Jaccard >= 0.5).
 Also the shuffled-column null at the same setting, so a setting that 'finds' groups in shuffled data is visible."""
from u_lib import *
from sklearn.cluster import HDBSCAN
from sklearn.decomposition import PCA
from sklearn.metrics import adjusted_rand_score
kind = sys.argv[1]; P = Log(f"u5_{kind}_sensitivity"); P("POST HOC sensitivity grid -- descriptive only, no lead can come from it"); t0 = time.time()
d, X, cols, binc = mat(kind, SEARCH)
main = np.flatnonzero(d.s1.to_numpy()) if kind == "s1" else np.arange(len(d))
rng = np.random.default_rng(0); samp = np.sort(rng.choice(main, min(60000, len(main)), replace=False))   # identical draw to u2
pca = PCA(n_components=0.90, svd_solver="full", random_state=0).fit(X[samp]); Ys = pca.transform(X[samp])
Xs = X[samp].copy(); r2 = np.random.default_rng(7)
for j in range(Xs.shape[1]): Xs[:, j] = Xs[r2.permutation(len(Xs)), j]
Ysh = PCA(n_components=0.90, svd_solver="full", random_state=0).fit_transform(Xs)
ref = HDBSCAN(min_cluster_size=300, min_samples=50).fit(Ys).labels_; nref = ref.max() + 1; P(f"reference (pre-registered m=300, ms=50, eom): {nref} groups, noise {np.mean(ref < 0):.3f}")
rows = []
for sel in ("eom", "leaf"):
    for ms in (5, 15, 50):
        for m in (50, 100, 300, 1000):
            t1 = time.time(); l = HDBSCAN(min_cluster_size=m, min_samples=ms, cluster_selection_method=sel).fit(Ys).labels_; ls = HDBSCAN(min_cluster_size=m, min_samples=ms, cluster_selection_method=sel).fit(Ysh).labels_
            both = (l >= 0) & (ref >= 0); ari = adjusted_rand_score(ref[both], l[both]) if both.sum() > 1 and nref > 0 else np.nan
            refound = [round(max([((ref == g) & (l == k)).sum() / ((ref == g) | (l == k)).sum() for k in range(l.max() + 1)], default=0), 2) for g in range(nref)]
            sz = np.bincount(l[l >= 0]); rows.append({"select": sel, "min_samples": ms, "min_size": m, "groups": l.max() + 1, "noise": round(np.mean(l < 0), 3), "largest_share": round(sz.max() / len(l), 3) if len(sz) else 0,
                "shuffled_groups": ls.max() + 1, "ARI_vs_prereg": round(ari, 3), "prereg_groups_refound(J)": refound, "sec": round(time.time() - t1)})
            P(rows[-1])
T = pd.DataFrame(rows); P("\n" + T.to_string()); T.to_csv(f"{SA}/u5_{kind}_sensitivity.csv", index=False); P(f"# FINISHED in {time.time() - t0:.0f}s")
