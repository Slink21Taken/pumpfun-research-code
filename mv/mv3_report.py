#!/usr/bin/env python3
"""mv3_report.py -- labels for M4, M5, M10 from mv2_winrate.py's specification tables (rules 21.1)."""
from mv_lib import *
P = L.Log(f"{O}/mv3_report.txt"); R = []
W = pd.concat([pd.read_parquet(f"{O}/mv2_{w}.parquet") for w in ("NEW1", "B08P", "OCT2")]); lo = W.lo.values; P("M10 gates:\n" + W[(W.list == "500") & (W.horizon == "300s") & (W.entry == "MID")].round(4).to_string(index=False))
for nm, t in (("strict", .04), ("declared", .02), ("loose", .01)): W[nm] = (W.v >= t) & (W.lo > 0)
R.append(report(P, "M10", "the listed wallets keep winning more often (gap and CI low > 0)", W, ["window", "list", "horizon", "entry", "excluded"], (.04, .02, .01), lambda v, t, r: v >= t and r.lo > 0))
if len(sys.argv) < 2:
    D = pd.concat([pd.read_parquet(f"{O}/mv2_{a}.parquet") for a in ANCH]); ax = ["anchor", "length", "horizon", "entry", "agent", "mayhem", "top1pct", "weight", "mask", "dedup"]; P("rows", len(D))
    R.append(report(P, "M4", "no raw edge: win-rate sum <= 1.02", D, ax, (1.01, 1.02, 1.04), lambda v, t, r: v <= t)); R.append(report(P, "M5", "the pre-trade win-rate sum is 1", D[D.entry == "PRE"], [a for a in ax if a != "entry"], (.01, .02, .04), lambda v, t, r: abs(v - 1) <= t))
    for a in ANCH: x = D[(D.anchor == a) & (D.entry == "PRE") & (D.weight == "pooled") & (D.dedup == "on") & (D["mask"] == "off") & (D.agent == "in") & (D.length == "5d")]; P(a, "PRE pooled, 5 d:\n" + x.pivot_table(index=["mayhem", "top1pct"], columns="horizon", values="v").round(4).to_string())
    pd.DataFrame(R).to_csv(f"{O}/mv3_summary.csv", index=False); P(pd.DataFrame(R).drop(columns=["sentence", "flippers"]).round(4).to_string(index=False))
