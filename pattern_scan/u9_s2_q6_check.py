#!/usr/bin/env python3
"""u9_s2_q6_check.py -- POST HOC (found while reading the S2 picture): q6 has a point mass at 0 (72%), its IQR is 0.012-0.022, so robust scaling gives it variance 4.9 (others <= 1.1) and it dominates PC1.
 Does the S2 HDBSCAN verdict depend on it?  Same sample as u2; versions: (a) as run, (b) q6 dropped, (c) q6 scaled by its standard deviation.  Each with the shuffled-column null.  No lead can come from this."""
import sys; sys.path.insert(0, "./pattern_scan")
from u_lib import *
from sklearn.cluster import HDBSCAN
from sklearn.decomposition import PCA
P = Log("u9_s2_q6_check"); d, X, cols, binc = mat("s2", SEARCH); j = cols.index("q6")
samp = np.sort(np.random.default_rng(0).choice(np.arange(len(d)), 60000, replace=False)); ref = None
q = d.q6.astype(float).to_numpy(); zs = np.zeros(len(d))
for b in d.blk.unique():
    m = (d.blk == b).to_numpy(); zs[m] = np.clip((q[m] - np.nanmedian(q[m])) / np.nanstd(q[m]), -8, 8)
V = {"a as run": X, "b q6 dropped": np.delete(X, j, axis=1), "c q6 / std": np.column_stack([np.delete(X, j, axis=1), np.nan_to_num(zs)])}
for nm, M in V.items():
    Ms = M[samp]; pca = PCA(n_components=0.90, svd_solver="full", random_state=0).fit(Ms); Y = pca.transform(Ms)
    Xs = Ms.copy(); r = np.random.default_rng(7)
    for k in range(Xs.shape[1]): Xs[:, k] = Xs[r.permutation(len(Xs)), k]
    Ysh = PCA(n_components=0.90, svd_solver="full", random_state=0).fit_transform(Xs)
    for m in (300, 1000):
        l = HDBSCAN(min_cluster_size=m, min_samples=50).fit(Y).labels_; ls = HDBSCAN(min_cluster_size=m, min_samples=50).fit(Ysh).labels_
        if nm.startswith("a") and m == 300: ref = l
        sz = np.bincount(l[l >= 0]).tolist(); g1 = max([((ref == 1) & (l == k)).sum() / ((ref == 1) | (l == k)).sum() for k in range(l.max() + 1)], default=0)
        desc = {k: d.iloc[samp][l == k][["npos", "nb_mean", "ns_mean", "st_dist", "ho_med", "nhours", "q6"]].median().round(3).to_dict() for k in range(min(l.max() + 1, 6))}
        P(f"{nm:14s} m={m:4d}: PCA comps {pca.n_components_}, groups {l.max() + 1}, noise {np.mean(l < 0):.3f}, sizes {sz[:12]}; shuffled groups {ls.max() + 1}; old group 1 found again J={g1:.2f}")
        for k, v in desc.items(): P(f"      group {k}: {v}")
P("# FINISHED")
