#!/usr/bin/env python3
"""u4b_annotated.py -- annotated versions of the u4 UMAP pictures (coordinates from u8: same sample, PCA and UMAP seed).  Callout text = raw-feature explanations from u8 / u9 (u8_plot_anatomy.txt); positions = median of each region."""
import sys; sys.path.insert(0, "./pattern_scan")
from u_lib import *
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
C = ["#257de0", "#f47230", "#00b894", "#f2a600"]; GREY = "#c8c8c8"; INK = "#2b2b2b"; INK2 = "#6b6b6b"
def callout(ax, x, y, txt, fx, fy):
    ax.annotate(txt, (x, y), xytext=(fx, fy), textcoords="axes fraction", fontsize=7.6, color=INK, ha="left", va="center", arrowprops=dict(arrowstyle="-", color=INK2, lw=0.7), bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="#d0d0d0", lw=0.6))
for kind in ("s1", "s2"):
    E = pd.read_parquet(f"{SA}/{kind}_embedding.parquet"); d = load(kind, SEARCH).iloc[E.row.to_numpy()].reset_index(drop=True); g = E.g300.to_numpy(); u = E[["u1", "u2"]].to_numpy(); sp = np.ptp(u, axis=0)
    fig, ax = plt.subplots(figsize=(13, 8.2), dpi=130)
    if kind == "s1":
        dust = (d.sol < 1e-6).to_numpy(); cat = np.where(g < 0, "x", "o").astype(object); cat[dust & (d.mid == 1099404).to_numpy()] = "U"; cat[dust & (d.mid == 1206698).to_numpy()] = "R"; cat[g == 1] = "g1"
        lay = [("x", GREY, "unassigned"), ("U", C[0], "dust campaign UDGC (09-09)"), ("R", C[1], "dust campaign REAL (09-12)"), ("g1", C[2], "group 1: 4-signer create-slot buys"), ("o", C[3], "other groups")]
        med = lambda m: (np.median(u[m, 0]), np.median(u[m, 1]))
        notes = [((cat == "U"), "UDGC dust: LONG STRANDS. Each strand = one place in the slot (up to 8 dust\nbuys share a slot), drawn in time order (|corr| with time 0.92). Long because\nthe curve sat still at ~1.4 SOL for 3.5 h: the token was already dumped.", 0.60, 0.95),
                 ((cat == "R"), "REAL dust: SHORT DASHES (244 pieces of ~5 min vs 53 for UDGC). Same strands,\nbut real trading moved the curve (24 -> 48 SOL) between dust buys,\nso each strand breaks every few minutes. Graduated 6 h later.", 0.01, 0.06),
                 ((g == 2), "paid landing: tip ~0.001 SOL, priority fee 0.0002,\nservices tp 2 / 8 / 6 (HDBSCAN group 2)", 0.36, 0.95),
                 ((g == 0), "create-slot buys, 2 trades per tx,\n~0.94 SOL (group 0)", 0.01, 0.80),
                 ((g == 1), "group 1: 4 signers, create slot,\nmean 24-h return ~+100%", 0.01, 0.95),
                 ((g < 0) & ~dust, "grey centre: ordinary direct buys,\nno tip, 1 signer, compute 200k --\ntoo varied to form groups", 0.55, 0.06)]
        title = "S1 throwaway first buys, B07 -- what the UMAP shapes are (explained with raw features)"
    else:
        isl = (d.q6.astype(float) > 0).to_numpy(); cat = np.where(g < 0, "x", np.where(g == 1, "g1", "g0")).astype(object)
        lay = [("x", GREY, "unassigned"), ("g0", C[0], "group 0: the bulk"), ("g1", C[1], "group 1: many trades per position")]
        notes = [(~isl, "LEFT ISLAND = q6 == 0: the wallet has an empty 6-hour window.\nMostly wallets active in few hours (median 15 h per block).\nShorter holds (35 s), earlier entries (114 slots).", 0.01, 0.95),
                 (isl, "RIGHT ISLAND = q6 > 0: active in every part of the day.\nMore positions (53), more hours (25), later entries,\nlonger holds (82 s). HDBSCAN calls 73% of it noise.\nThe gap is a SCALING ARTIFACT: q6 is 0 for 72%, so its\nIQR is tiny and it dominates (variance 4.9 vs <= 1.1).\nWithout q6 the groups are the same (u9).", 0.62, 0.20),
                 ((g == 1), "group 1: 7.5 buys and 4.9 sells per position,\na new stake every time (394 wallets)", 0.50, 0.95)]
        title = "S2 regular wallets -- what the UMAP shapes are (explained with raw features)"
    for k, col, nm in lay:
        m = cat == k; ax.scatter(u[m, 0], u[m, 1], s=1.6 if k == "x" else 2.4, c=col, linewidths=0, rasterized=True, label=f"{nm} ({m.mean():.0%})")
    for m, txt, fx, fy in notes:
        if m.sum(): x, y = np.median(u[m, 0]), np.median(u[m, 1]); callout(ax, x, y, txt, fx, fy)
    ax.set_xticks([]); ax.set_yticks([]); [s.set_color("#e0e0e0") for s in ax.spines.values()]
    ax.margins(0.22); ax.legend(loc="upper left", bbox_to_anchor=(0, -0.01), ncol=3, fontsize=8, frameon=False, markerscale=5, labelcolor=INK)
    ax.set_title(title, fontsize=11, color=INK, loc="left")
    fig.text(0.01, 0.005, "UMAP picture (n_neighbors 30, min_dist 0.1, seed 0); distances on it mean nothing. Every number in the callouts is a raw-feature number (u8_plot_anatomy.txt, u9_s2_q6_check.txt).", fontsize=7.2, color=INK2)
    fig.tight_layout(rect=(0, 0.03, 1, 1)); fig.savefig(f"{SA}/pic_{kind}_annotated.png"); plt.close(fig); print(kind, "annotated written")
