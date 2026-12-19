#!/usr/bin/env python3
"""a2_compare.py -- A1 / A2 evaluation: analyze_blocks.py (unchanged) on the launcher suite, then block verdicts and labels against the logged suite; the 12-h panel for #14; val12 for #24."""
import os, subprocess, sys, glob; import numpy as np, pandas as pd
P0 = "."; U, M = f"{P0}/out/suite", f"{P0}/out/suite_launcher"; F = open(f"{P0}/out/recheck/a2_compare.txt", "w"); pd.set_option("display.width", 260, "display.max_colwidth", 95, "display.max_rows", 200)
def P(*a): s = " ".join(map(str, a)); print(s, flush=True); F.write(s + "\n")
for sub in ("blocks", "blocks_pair"):
    os.makedirs(f"{M}/{sub}", exist_ok=True)
    for d in os.listdir(f"{U}/{sub}"):
        if d == "val14_fingerprints" and sub == "blocks_pair":
            for e in os.listdir(f"{U}/{sub}/{d}"):
                if not os.path.lexists(f"{M}/{sub}/{d}/{e}"): os.symlink(os.path.abspath(f"{U}/{sub}/{d}/{e}"), f"{M}/{sub}/{d}/{e}")
        elif not os.path.lexists(f"{M}/{sub}/{d}"): os.symlink(os.path.abspath(f"{U}/{sub}/{d}"), f"{M}/{sub}/{d}")
if not os.path.lexists(f"{M}/txmeta_ranges.json"): os.symlink(os.path.abspath(f"{U}/txmeta_ranges.json"), f"{M}/txmeta_ranges.json")
r = subprocess.run([sys.executable, "-W", "ignore", f"{P0}/claims_suite/analyze_blocks.py"], env={**os.environ, "SUITE_OUT": M}, capture_output=True, text=True); P("analyze_blocks exit", r.returncode, r.stderr[-400:])
def norm(v):
    v = str(v)
    for k in ("DRIFTED up", "DRIFTED down", "DRIFTED", "stayed"):
        if v.startswith(k): return k
    return "underpowered" if v.lower().startswith("underp") else v
a, b = [pd.read_csv(f"{x}/block_series.csv") for x in (U, M)]; X = a.merge(b, on=["script", "idea", "metric", "block"], suffixes=("_u", "_m"), how="outer", indicator=True); P("rows", len(a), len(b), X._merge.value_counts().to_dict()); X = X[X._merge == "both"]; RR = ["val06_operator_decay_and_fees", "val10_timing_grad_nonswap", "val14_fingerprints"]; X = X[X.script.isin(RR)].copy()
X["same_"] = (X.value_u == X.value_m) | (X.value_u.isna() & X.value_m.isna()) | ((X.value_u - X.value_m).abs() <= 1e-9 * X.value_u.abs().clip(lower=1)); X["ch"] = X.verdict_u.map(norm) != X.verdict_m.map(norm); CR = X.metric.str.contains("creator|self-trade|single-operator|#30|operator", case=False)
P(f"GATE 1: metrics without the creator: {(~CR).sum()} block values, different {int((~X.same_ & ~CR).sum())}"); P(X[~X.same_ & ~CR][["metric", "block", "value_u", "value_m"]].head(12).to_string()); e = X[CR & X.block.isin(["B01", "B02", "B03", "B04", "B05"])]; P(f"GATE 2: creator metrics in B01-B05: {len(e)} values, different {int((~e.same_).sum())}")
z = X[CR]; P(f"\nCREATOR METRICS: block verdicts {len(z)}, changed {int(z.ch.sum())}"); T = z.pivot_table(index="metric", columns="block", values=["value_u", "value_m"], aggfunc="first"); Q = []
for m in T.index:
    for k, n in (("value_u", "logged"), ("value_m", "launcher")): Q.append(dict(metric=m[:95], data=n, SEP=z[z.metric == m].iloc[0]["sep_ref_" + k[-1]], **{c: T.loc[m, (k, c)] for c in ("B05", "B07", "B08", "B09", "B10", "B11", "B12") if (k, c) in T.columns}))
P(pd.DataFrame(Q).round(4).to_string(index=False)); P("\nchanged verdicts\n" + z[z.ch][["metric", "block", "value_u", "verdict_u", "value_m", "verdict_m"]].to_string(index=False))
l1, l2 = [pd.read_csv(f"{x}/metric_labels.csv") for x in (U, M)]; key = [c for c in ("script", "idea", "metric") if c in l1]; lab = [c for c in l1.columns if "label" in c.lower() or c in ("break", "break_block")]; y = l1.merge(l2, on=key, suffixes=("_logged", "_launcher")); y = y[y.script.isin(RR)]; d = np.zeros(len(y), bool)
for c in lab: d |= (y[c + "_logged"].astype(str) != y[c + "_launcher"].astype(str)).to_numpy()
P("\nLABELS THAT CHANGE\n" + y[d][["metric"] + [c + s for c in lab for s in ("_logged", "_launcher")]].to_string(index=False))
# A2 panel
pn = [pd.read_csv(f"{P0}/out/{x}/blocks/val10_timing_grad_nonswap/val10_timing_grad_nonswap.csv") for x in ("suite_panel12", "suite_panel12_launcher")]; V = open(f"{P0}/out/suite_panel12/valid_bins.txt").read().split(); t0 = pd.Timestamp("2026-08-09", tz="UTC"); P("\nA2: #14 'launches with a creator self-trade (share)', 12-h bins, break rule 6.8(iii) (band 0.05, p < 0.01)")
for nm, q in zip(("logged", "launcher"), pn):
    r_ = q[q.metric.str.contains("launches with a creator self-trade", regex=False)].iloc[0]; x = np.array([float(r_[f"val_{h}"]) for h in V]); h = [v for v, k in zip(V, np.isfinite(x)) if k]; x = x[np.isfinite(x)]; n = len(x); f = lambda s: max((abs(s[k:].mean() - s[:k].mean()) * np.sqrt(k * (n - k) / n), k) for k in range(8, n - 7)); st, k = f(x); rng = np.random.default_rng(20261208); pv = np.mean([f(np.roll(x, rng.integers(1, n)))[0] >= st for _ in range(2000)]); sh = x[k:].mean() - x[:k].mean()
    P(f"   {nm:9s} best split {(t0 + pd.Timedelta(hours=12 * (int(h[k][1:]) - 1))):%Y-%m-%d %H:%M}; mean {x[:k].mean():.4f} -> {x[k:].mean():.4f}; shift {sh:+.4f}; p {pv:.4f}; {'FLAGGED' if abs(sh) > .05 and pv < .01 else 'not flagged'}")
F.close()
