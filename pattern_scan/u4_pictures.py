#!/usr/bin/env python3
"""u4_pictures.py -- PICTURES ONLY (rules: no number comes from UMAP).  Runs in venv_umap/.  Same 60,000-row samples and PCA as u2; UMAP (n_neighbors 30, min_dist 0.1, seed 0) and a PCA picture side by side.
 Colour = a handful of described categories (never the 52 raw group ids); grey = unassigned.  Writes out/separate_analysis/pic_<kind>.png"""
import sys; sys.path.insert(0, "./pattern_scan")
from u_lib import *
import umap, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
C = ["#257de0", "#f47230", "#00b894", "#f2a600"]; GREY = "#c8c8c8"; INK = "#2b2b2b"; INK2 = "#6b6b6b"
for kind in ("s1", "s2"):
    d, X, cols, binc = mat(kind, SEARCH); lab = pd.read_parquet(f"{SA}/{kind}_hdb_labels.parquet")
    main = np.flatnonzero(d.s1.to_numpy()) if kind == "s1" else np.arange(len(d))
    samp = np.sort(np.random.default_rng(0).choice(main, min(60000, len(main)), replace=False)); Y = PCA(n_components=0.90, svd_solver="full", random_state=0).fit_transform(X[samp])
    g = lab.g300.to_numpy()[samp]
    if kind == "s1":
        mids = d.mid.to_numpy()[samp]; cat = np.where(g < 0, "unassigned", "other groups").astype(object)
        cat[(g >= 0) & (mids == 1206698)] = "dust campaign, token REAL (09-12)"; cat[(g >= 0) & (mids == 1099404)] = "dust campaign, token UDGC (09-09)"
        cat[g == 1] = "group 1: 4-signer create-slot buys"; order = ["dust campaign, token UDGC (09-09)", "dust campaign, token REAL (09-12)", "group 1: 4-signer create-slot buys", "other groups"]
        title = "S1 throwaway first buys, B07 (60,000 rows)"
    else:
        cat = np.where(g < 0, "unassigned", np.where(g == 1, "group 1: many trades per position", "group 0: the bulk")).astype(object); order = ["group 0: the bulk", "group 1: many trades per position"]
        title = "S2 regular wallets, B01-B05 + B07 (60,000 wallet-blocks)"
    E = umap.UMAP(n_neighbors=30, min_dist=0.1, random_state=0).fit_transform(Y)
    fig, axs = plt.subplots(1, 2, figsize=(14, 6.4), dpi=130)
    for ax, Z, nm in ((axs[0], E, "UMAP (picture only)"), (axs[1], Y[:, :2], "PCA, first two components")):
        m = cat == "unassigned"; ax.scatter(Z[m, 0], Z[m, 1], s=1.5, c=GREY, linewidths=0, rasterized=True, label=f"unassigned ({m.mean():.0%})")
        for i, k in enumerate(order):
            m = cat == k
            if m.sum() == 0: continue
            ax.scatter(Z[m, 0], Z[m, 1], s=2.5, c=C[i], linewidths=0, rasterized=True, label=f"{k} ({m.mean():.0%})")
            if ax is axs[0]: cx, cy = np.median(Z[m, 0]), np.median(Z[m, 1]); ax.annotate(k.split(":")[0].replace("dust campaign, ", "dust "), (cx, cy), fontsize=8, color=INK, ha="center", va="center", bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="none", alpha=0.8))
        ax.set_title(nm, fontsize=10, color=INK, loc="left"); ax.set_xticks([]); ax.set_yticks([])
        for s in ax.spines.values(): s.set_color("#e0e0e0")
    axs[0].legend(loc="upper left", bbox_to_anchor=(0, -0.02), ncol=2, fontsize=8, frameon=False, markerscale=5, labelcolor=INK)
    fig.suptitle(title + " -- HDBSCAN groups (min size 300) drawn in 2-D", fontsize=11, color=INK, x=0.01, ha="left")
    fig.text(0.01, 0.005, "UMAP can show groups that do not exist; no number in the write-up comes from it.  Axes have no units.", fontsize=7.5, color=INK2)
    fig.tight_layout(rect=(0, 0.06, 1, 0.95)); fig.savefig(f"{SA}/pic_{kind}.png"); plt.close(fig); print(kind, "written", flush=True)
