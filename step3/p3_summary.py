#!/usr/bin/env python3
"""step3/p3_summary.py -- Round 5 step 3, PICK 3 summary (amendment A3): per-window table of the independent win-rate sums vs val02's block values, the A3 explanation steps (i)-(iv), and (v) Benjamini-Hochberg (q = 0.05) over the
12 blocks x 2 sums using the mint-cluster bootstrap p-values (PRE vs 1, POST vs the SEP value 0.91696).  Output out/step3/p3_summary.txt, p3_summary.csv."""
import sys, json, glob, os
import numpy as np, pandas as pd
sys.path.insert(0, "./step3"); import common as C
V = {}
for f in glob.glob(f"{C.PROJ}/out/suite/blocks_pair/val02_winrate_edge/*/val02_winrate_edge.csv"):
    x, y = os.path.basename(os.path.dirname(f)).split("_"); d = pd.read_csv(f); d = d[d.scope == "all traders"].set_index("window")
    V[x] = (d.loc["AUG", "sum_pre"], d.loc["AUG", "sum_post"]); V[y] = (d.loc["OCT", "sum_pre"], d.loc["OCT", "sum_post"]); V["SEP"] = (d.loc["SEP", "sum_pre"], d.loc["SEP", "sum_post"])
rows = []
for lab in ["SEP"] + [f"B{i:02d}" for i in range(1, 13)]:
    R = json.load(open(f"{C.OUT}/p3/{lab}.json")); b = R["base"]
    rows.append({"window": lab, "pre": b["pre"]["sum"], "val02_pre": V[lab][0], "post": b["post"]["sum"], "val02_post": V[lab][1], "pre_cp": b["pre_cp"]["sum"], "n_scored": b["post"]["n_scored"],
                 "nonpos_res_share": R["nonpositive_reserve_rows"] / R["curve_rows"], "masked_pre": R["masked"]["pre"]["sum"], "masked_post": R["masked"]["post"]["sum"], "feeadj_pre": R["fee_adj"]["pre"]["sum"],
                 "drop_top1_pre": R["drop_top1pct_pre"], "drop_top1_post": R["drop_top1pct_post"], "top1_share": R["top1pct_share_pre"], "loo_pre_min": min(R["loo_pre"].values()), "loo_pre_max": max(R["loo_pre"].values()),
                 "boot_pre_lo": R["boot_pre"]["ci_lo"], "boot_pre_hi": R["boot_pre"]["ci_hi"], "p_pre": R["boot_pre"]["p_two_sided"], "boot_post_lo": R["boot_post"]["ci_lo"], "boot_post_hi": R["boot_post"]["ci_hi"], "p_post": R["boot_post"]["p_two_sided"]})
T = pd.DataFrame(rows); T["pre_in_band"] = (T.pre - 1).abs() <= 0.02; T["post_in_band"] = (T.post - T.post[T.window == "SEP"].iloc[0]).abs() <= 0.02
T["pre_dropTop1_in_band"] = (T.drop_top1_pre - 1).abs() <= 0.02
B = T[T.window != "SEP"].copy(); ps = np.r_[B.p_pre.to_numpy(), B.p_post.to_numpy()]; m = len(ps); ps = np.maximum(ps, 1 / 2001)   # bootstrap resolution floor 1/(2000+1)
o = np.argsort(ps); adj = np.minimum.accumulate((ps[o] * m / np.arange(1, m + 1))[::-1])[::-1]; A = np.empty(m); A[o] = np.minimum(adj, 1)
B["p_pre_bh"] = A[:len(B)]; B["p_post_bh"] = A[len(B):]; T = T.merge(B[["window", "p_pre_bh", "p_post_bh"]], on="window", how="left"); T.to_csv(f"{C.OUT}/p3_summary.csv", index=False)
with pd.option_context("display.width", 260, "display.max_columns", 40):
    s = "# p3_summary: independent win-rate sums vs val02 (all traders), explanation steps, bootstrap + BH (12 blocks x 2 sums; p floored at 1/2001)\n"
    s += T[["window", "pre", "val02_pre", "post", "val02_post", "pre_cp", "n_scored", "pre_in_band", "post_in_band"]].to_string(index=False, float_format=lambda x: f"{x:.5f}") + "\n\n"
    s += "(i) masked / (ii) non-positive-reserve share / (iii) fee-adjusted PRE / (iv) drop top-1% mints and leave-one-day-out:\n"
    s += T[["window", "masked_pre", "masked_post", "nonpos_res_share", "feeadj_pre", "drop_top1_pre", "drop_top1_post", "top1_share", "loo_pre_min", "loo_pre_max", "pre_dropTop1_in_band"]].to_string(index=False, float_format=lambda x: f"{x:.4f}") + "\n\n"
    s += "(v) mint-cluster bootstrap (2,000) and BH:\n" + T[["window", "boot_pre_lo", "boot_pre_hi", "p_pre", "p_pre_bh", "boot_post_lo", "boot_post_hi", "p_post", "p_post_bh"]].to_string(index=False, float_format=lambda x: f"{x:.4f}") + "\n"
    s += f"\nmax |independent - val02|: pre {np.max(np.abs(T.pre - T.val02_pre)):.5f}, post {np.max(np.abs(T.post - T.val02_post)):.5f}\n"
open(f"{C.OUT}/p3_summary.txt", "w").write(s); print(s)
