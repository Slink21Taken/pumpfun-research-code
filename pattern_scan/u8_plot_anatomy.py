#!/usr/bin/env python3
"""u8_plot_anatomy.py -- POST HOC.  Runs in venv_umap/.  Recomputes the embeddings of u4 (same sample, PCA, UMAP seed) and explains every visible shape with RAW features.
 A shape is marked on the picture (DBSCAN on the 2-D UMAP coordinates, only to name the islands / filaments), then described by raw features: medians, shares, a depth-2 decision tree on the scaled features,
 within-shape spread (which features are constant, which vary along it).  PCA axes are read from their loadings.  Every number quoted in the write-up is a raw-feature number, never a UMAP distance."""
import sys; sys.path.insert(0, "./pattern_scan")
from u_lib import *
import umap
from sklearn.decomposition import PCA
from sklearn.cluster import DBSCAN
from sklearn.tree import DecisionTreeClassifier, export_text
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40); pd.set_option("display.max_rows", 200)
P = Log("u8_plot_anatomy"); P("POST HOC picture anatomy -- descriptive only")
def tree(Z, y, cols, depth=2):
    t = DecisionTreeClassifier(max_depth=depth, min_samples_leaf=200, random_state=0).fit(Z, y); return t.score(Z, y), export_text(t, feature_names=cols, decimals=2)
for kind in ("s2", "s1"):
    P(f"\n{'=' * 40} {kind.upper()} {'=' * 40}")
    d, X, cols, binc = mat(kind, SEARCH); lab = pd.read_parquet(f"{SA}/{kind}_hdb_labels.parquet")
    main = np.flatnonzero(d.s1.to_numpy()) if kind == "s1" else np.arange(len(d))
    samp = np.sort(np.random.default_rng(0).choice(main, min(60000, len(main)), replace=False)); pca = PCA(n_components=0.90, svd_solver="full", random_state=0).fit(X[samp]); Y = pca.transform(X[samp])
    E = umap.UMAP(n_neighbors=30, min_dist=0.1, random_state=0).fit_transform(Y); s = d.iloc[samp].reset_index(drop=True); Z = X[samp]; g = lab.g300.to_numpy()[samp]
    pd.DataFrame({"u1": E[:, 0], "u2": E[:, 1], "pc1": Y[:, 0], "pc2": Y[:, 1], "g300": g, "row": samp}).to_parquet(f"{SA}/{kind}_embedding.parquet")
    P("\nPCA AXES: explained variance", pca.explained_variance_ratio_[:4].round(3).tolist())
    for k in range(2):
        ld = pd.Series(pca.components_[k], index=cols); top = ld.reindex(ld.abs().sort_values(ascending=False).index)[:8]; P(f"   PC{k + 1} loadings (largest 8):", top.round(2).to_dict())
    # islands on the picture
    span = np.ptp(E, axis=0).max(); isl = DBSCAN(eps=span / 60, min_samples=20).fit(E).labels_; s["isl"] = isl; s["g300"] = g
    sz = pd.Series(isl).value_counts(); big = [i for i in sz.index if i >= 0 and sz[i] >= 0.01 * len(E)]; P(f"\nISLANDS ON THE UMAP PICTURE (DBSCAN on 2-D coordinates, eps = span/60): {len(big)} with >= 1% of rows; sizes", sz[big].to_dict(), "; small or stray", int(len(E) - sz[big].sum()))
    raw = list(SPEC[kind])
    for i in big:
        m = isl == i; P(f"\n-- island {i}: {m.sum()} rows ({m.mean():.1%}); HDBSCAN labels inside:", pd.Series(g[m]).value_counts(normalize=True).round(3).head(6).to_dict())
        num = s.loc[m, raw].apply(pd.to_numeric, errors="coerce"); P("   raw medians:", num.median().round(4).to_dict())
        P("   binary / one-hot shares (> 0.02 difference from all rows):", {c: round(Z[m, j].mean(), 3) for j, c in enumerate(cols) if c in binc and not c.startswith("hr_") and abs(Z[m, j].mean() - Z[:, j].mean()) > 0.02})
        if kind == "s1": P("   tokens (top 3):", s.loc[m, "mid"].value_counts(normalize=True).round(3).head(3).to_dict(), "| app:", s.loc[m, "app"].value_counts(normalize=True).round(3).head(3).to_dict(), "| hours:", s.loc[m, "hr"].value_counts(normalize=True).round(2).head(4).to_dict())
        else: P("   blocks:", s.loc[m, "blk"].value_counts(normalize=True).round(3).to_dict())
    if len(big) >= 2:
        y = np.where(np.isin(isl, big), isl, -1); keep = y >= 0; acc, txt = tree(Z[keep], y[keep], cols); P(f"\nWHAT SEPARATES THE ISLANDS: depth-2 tree on the scaled features, accuracy {acc:.3f}\n{txt}")
    if kind == "s2":
        # PCA picture: the far-right dense band
        hi = Y[:, 0] >= np.percentile(Y[:, 0], 95); P(f"\nPCA PICTURE: rows with PC1 in its top 5% ({hi.sum()}): raw medians", s.loc[hi, raw].median().round(3).to_dict(), "\n   all rows:", s[raw].median().round(3).to_dict())
        # check the island rule directly on ALL S2 rows (not only the picture sample)
        for c in ["pool_sh", "ns_mean", "nb_mean", "ho_med", "rnd_sh", "q6", "pis_med"]:
            P(f"   share of all {len(d)} S2 rows with {c} == 0: {np.mean(pd.to_numeric(d[c], errors='coerce') == 0):.3f}; == 1: {np.mean(pd.to_numeric(d[c], errors='coerce') == 1):.3f}")
    if kind == "s1":
        # filaments inside the dust campaigns
        for mid, nm in [(1099404, "UDGC"), (1206698, "REAL")]:
            m = (s.mid == mid).to_numpy() & (isl >= -1); sub = s[m].copy(); Em = E[m]
            fil = DBSCAN(eps=span / 150, min_samples=5).fit(Em).labels_; sub["fil"] = fil; nf = (pd.Series(fil).value_counts() >= 20).sum()
            P(f"\nFILAMENTS OF {nm}: {m.sum()} sampled dust rows form {nf} pieces of >= 20 rows (DBSCAN eps = span/150); unattached {np.mean(fil < 0):.2f}")
            v = sub[sub.fil >= 0].groupby("fil")
            per = v.agg(n=("mid", "size"), hr_n=("hr", "nunique"), hr=("hr", lambda x: x.mode()[0]), ks_n=("ks", "nunique"), ks=("ks", lambda x: x.mode()[0]), sol_n=("sol", "nunique"), rk_min=("rk", "min"), rk_max=("rk", "max"),
                        rc_min=("rc", "min"), rc_max=("rc", "max"), t_span_min=("t", lambda x: (x.max() - x.min()) / 60000)).query("n >= 20")
            P("   per piece: number of distinct values inside it (1 = constant) and ranges\n" + per.sort_values("rk_min").head(40).round(2).to_string())
            P("   summary over pieces: share with ONE hour", round((per.hr_n == 1).mean(), 3), "| with ONE place-in-slot", round((per.ks_n == 1).mean(), 3), "| median minutes spanned", round(per.t_span_min.median(), 1),
              "| median rk range", round((per.rk_max - per.rk_min).median(), 0), "| median SOL-in-curve range", round((per.rc_max - per.rc_min).median(), 3))
            for c in ["rk", "ds", "rc", "t", "sol", "ks"]:
                r = [np.corrcoef(sub.loc[sub.fil == f, c].astype(float), Em[(sub.fil == f).to_numpy(), 0])[0, 1] for f in per.index if sub.loc[sub.fil == f, c].astype(float).std() > 0]
                P(f"   |corr| of {c} with the position along the piece (UMAP x), median over pieces: {np.nanmedian(np.abs(r)) if r else float('nan'):.2f}")
            P(f"   raw spread of the whole campaign: SOL in curve {sub.rc.min():.2f}..{sub.rc.max():.2f}, buy amounts {sub.sol.nunique()} distinct, place in slot {sorted(sub.ks.unique())[:8]}, hours {sorted(sub.hr.unique())}")
        # the grey centre and the 'other groups' region
        grey = g < 0; dust = (s.sol < 1e-6).to_numpy(); oth = (g >= 0) & ~dust & (g != 1)
        for nm, m in [("unassigned (grey)", grey), ("other groups, not dust, not group 1", oth), ("group 1", g == 1)]:
            P(f"\n{nm}: {m.sum()} rows; raw medians", s.loc[m, raw].median().round(4).to_dict(), "\n   app", s.loc[m, "app"].value_counts(normalize=True).round(3).head(3).to_dict(), "| dust share", round(dust[m].mean(), 3),
              "| tp", s.loc[m, "tp"].value_counts(normalize=True).round(2).head(4).to_dict(), "| nsig", s.loc[m, "nsig"].value_counts(normalize=True).round(2).head(4).to_dict())
        y = np.select([dust, g == 1, oth], [0, 1, 2], 3); acc, txt = tree(Z, y, cols, 3); P(f"\nDUST(0) / GROUP 1(1) / OTHER GROUPS(2) / UNASSIGNED(3): depth-3 tree accuracy {acc:.3f}\n{txt}")
P("# FINISHED")
