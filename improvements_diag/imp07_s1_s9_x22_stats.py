#!/usr/bin/env python3
"""
imp07_s1_s9_x22_stats.py -- cheap statistical audits (improvements.md S1, S9, X22). Light: pandas/scipy on small tables.
 S1  'noise floor' comparisons: the cited correlations are significant at their n; effect sizes in outcome units (graduation rate by fee-temperature decile, hour-of-day standardised)
 S9  #28 adjusted lifts resting on 3-15 co-firings: exact (Garwood) Poisson CIs, upper-tail p, BH; loao convergence flags
 X22 the 'validated-signal inventory' counted a keyword (Bonferroni|FDR|multiple.compar) as evidence: how often does BH appear in log and scripts?
Output: out/improvements/imp07_s1_s9_x22_stats.txt
"""
import sys, re, glob
sys.path.insert(0, "."); sys.path.insert(0, "./improvements_diag")
import numpy as np, pandas as pd
from scipy import stats
import imp_common as C

t = C.Tee("imp07_s1_s9_x22_stats")
P = C.PROJECT + "/out"

def z_of_r(r, n):
    z = r * np.sqrt((n - 2) / (1 - r * r)); return z, 2 * stats.norm.sf(abs(z))

# ================================================================ S1
t.p("=" * 100 + "\nS1. 'noise floor' is not a significance test: z and p for the correlations the log called noise\n" + "=" * 100)
cited = [("#11 tx_index vs compute_unit_price (the 'noise floor')", 0.001115, 3704829), ("#3 n_platform_tx vs graduated", -0.0072, 286260), ("#3 cu_price vs graduated", -0.0040, 286260),
         ("#3 max |corr| (log: 0.007249)", 0.007249, 286260), ("#1 top1_pct vs cu_price", -0.0206, 348700), ("#1 top1_pct vs tip_amount", -0.0298, 348700), ("#1 smallest cited |r|", -0.016, 348700)]
rows = [dict(claim=c, r=r, n=n, z=z_of_r(r, n)[0], p=z_of_r(r, n)[1]) for c, r, n in cited]
t.df(pd.DataFrame(rows))
t.p("  => every one of them, INCLUDING the benchmark used as 'noise', is statistically distinguishable from 0 at its own n; they are small effects, not zero effects, and the comparison of one r against another test's r carries no inferential meaning.")

g = pd.read_parquet(f"{P}/idea3_graduation_join.parquet")
g["hour"] = g.launch_time.dt.hour; g["date"] = g.launch_time.dt.strftime("%m-%d"); g["y"] = g.is_graduated.astype(float)
t.p(f"\nrecomputed on out/idea3_graduation_join.parquet: {len(g):,} launches, graduation rate {g.y.mean():.4%}, span {g.launch_time.min()} -> {g.launch_time.max()}")
rows = []
for col in ["n_platform_tx_in_window", "median_priority_fee", "p90_priority_fee", "median_cu_price", "p90_cu_price"]:
    x = g[col].astype(float); r = np.corrcoef(x, g.y)[0, 1]; rho = stats.spearmanr(x, g.y)[0]; z, p = z_of_r(r, len(g)); zs, ps = z_of_r(rho, len(g))
    rows.append(dict(variable=col, pearson=r, z=z, p=p, spearman=rho, z_spearman=zs, p_spearman=ps))
t.df(pd.DataFrame(rows))
# decile effect with hour-of-day + date standardisation (within hour-of-day x date cells rank the variable)
g["cell"] = g.date + "_" + g.hour.astype(str)
g["rk"] = g.groupby("cell").n_platform_tx_in_window.rank(pct=True)
g["dec_within"] = np.minimum((g.rk * 10).astype(int), 9)
g["dec_raw"] = pd.qcut(g.n_platform_tx_in_window.rank(method="first"), 10, labels=False)
raw = g.groupby("dec_raw").y.agg(["mean", "size"]); within = g.groupby("dec_within").y.agg(["mean", "size"])
tab = pd.DataFrame({"decile": range(10), "grad_rate_raw_decile": raw["mean"].values, "grad_rate_within_hour_x_date_decile": within["mean"].values, "n_raw": raw["size"].values})
t.p("\ngraduation rate by decile of platform activity in the launch window (raw global deciles | deciles within date x hour cells = the confound-free contrast):")
t.df(tab)
d_raw = tab.grad_rate_raw_decile.iloc[9] - tab.grad_rate_raw_decile.iloc[0]; d_w = tab.grad_rate_within_hour_x_date_decile.iloc[9] - tab.grad_rate_within_hour_x_date_decile.iloc[0]
# bootstrap by date for the within-cell top-minus-bottom decile difference
dates = g.date.unique(); rng = np.random.default_rng(3); bs = []
byd = {d: g[g.date == d] for d in dates}
for _ in range(300):
    ds = rng.choice(dates, size=len(dates), replace=True); s = pd.concat([byd[d] for d in ds]); m = s.groupby("dec_within").y.mean(); bs.append(m.iloc[9] - m.iloc[0])
t.p(f"top-minus-bottom decile difference: raw {d_raw * 100:+.3f} pp; within-cell {d_w * 100:+.3f} pp (date-cluster bootstrap 95% CI {np.percentile(bs, 2.5) * 100:+.3f} .. {np.percentile(bs, 97.5) * 100:+.3f} pp) against a base rate of {g.y.mean() * 100:.3f}%")
import statsmodels.api as sm
Xd = pd.get_dummies(g[["hour"]].astype(str), drop_first=True).astype(float); Xd["rk"] = g.rk.values - 0.5; Xd = sm.add_constant(Xd)
m = sm.Logit(g.y.values, Xd.values).fit(disp=0, maxiter=60); k = list(Xd.columns).index("rk")
t.p(f"logit with hour-of-day FE: coefficient on within-cell activity rank (0..1) = {m.params[k]:+.4f} (se {m.bse[k]:.4f}, z {m.params[k] / m.bse[k]:+.2f}); odds ratio top-vs-bottom = {np.exp(m.params[k]):.3f}")

c1 = pd.read_parquet(f"{P}/idea1_fee_concentration_w20.parquet")
rows = []
for col in ["priority_fee", "compute_unit_price", "tip_amount"]:
    s = c1[["top1_pct", col]].dropna(); r = np.corrcoef(s.top1_pct, s[col])[0, 1]; rho = stats.spearmanr(s.top1_pct, s[col])[0]; z, p = z_of_r(r, len(s))
    rows.append(dict(pair=f"top1_pct vs {col}", n=len(s), pearson=r, z=z, spearman=rho, p_pearson=p))
t.p("\n#1 recomputed (out/idea1_fee_concentration_w20.parquet; note the log's own caveat: ix_name='buy' only, 17.9% of buys dropped, and no maturity control):")
t.df(pd.DataFrame(rows))

# ================================================================ S9
t.p("\n" + "=" * 100 + "\nS9. #28 model-free evidence: small counts need uncertainty\n" + "=" * 100)
pl = pd.read_csv(f"{P}/idea28/posthoc_lift.csv")
pl = pl[pl.observed > 0].copy()
def garwood(k, a=0.05):
    lo = 0.0 if k == 0 else stats.chi2.ppf(a / 2, 2 * k) / 2; hi = stats.chi2.ppf(1 - a / 2, 2 * k + 2) / 2; return lo, hi
pl["obs_lo"], pl["obs_hi"] = zip(*[garwood(int(k)) for k in pl.observed])
pl["lift_lo"] = pl.obs_lo / pl.expected_activity_adjusted; pl["lift_hi"] = pl.obs_hi / pl.expected_activity_adjusted
pl["p_upper"] = [stats.poisson.sf(k - 1, e) for k, e in zip(pl.observed, pl.expected_activity_adjusted)]
p_ = pl.p_upper.values; o = np.argsort(p_); n_ = len(p_); rk = np.empty(n_); r = p_[o] * n_ / (np.arange(n_) + 1); r = np.minimum.accumulate(r[::-1])[::-1]; rk[o] = np.minimum(r, 1); pl["q_BH"] = rk
show = pl[["axis_i", "axis_j", "observed", "expected_activity_adjusted", "adjusted_lift", "lift_lo", "lift_hi", "p_upper", "q_BH"]].sort_values("observed")
t.df(show, 40)
small = pl[pl.observed <= 15]
t.p(f"\ncells with <= 15 co-firings: {len(small)} of {len(pl)}; of these the exact 95% lower bound on the adjusted lift is < 12 for {int((small.lift_lo < 12).sum())}, < 10 for {int((small.lift_lo < 10).sum())}, < 2 for {int((small.lift_lo < 2).sum())}")
t.p(f"all {len(pl)} cells: lower bound >= 12 for {int((pl.lift_lo >= 12).sum())}; >= 10 for {int((pl.lift_lo >= 10).sum())}; BH q < 0.05 for {int((pl.q_BH < 0.05).sum())}  (the log: 'all 21 cross-source pairs >= 12', min 12.0, median 256)")
cross = pl[~pl.same_source.astype(bool)]
t.p(f"cross-source only ({len(cross)} cells with >=1 co-fire): lower bound >= 12: {int((cross.lift_lo >= 12).sum())}; median point lift {cross.adjusted_lift.median():.1f}; median lower bound {cross.lift_lo.median():.1f}; cells with observed <= 6: {int((cross.observed <= 6).sum())}")
lo = pd.read_csv(f"{P}/idea28/loao_validation.csv")
t.p(f"\nleave-one-axis-out refits: {len(lo)} rows; converged True: {int(lo.converged.astype(str).str.lower().eq('true').sum())}; converged False: {int(lo.converged.astype(str).str.lower().eq('false').sum())}")
t.df(lo[["mode", "held_out", "n_pairs", "auc", "auc_count_baseline", "converged"]])

# ================================================================ X22
t.p("\n" + "=" * 100 + "\nX22. 'validated-signal inventory' counted a keyword as evidence\n" + "=" * 100)
log = open(f"{C.PROJECT}/research_done.txt", errors="ignore").read()
pat = {"Bonferroni|FDR|multiple.compar (the inventory's pattern)": r"Bonferroni|FDR|multiple.compar", "Benjamini|BH-adjust|q_BH|BH across|BH q": r"Benjamini|BH-adjust|q_BH|BH across|BH q|\bBH\b"}
for k, v in pat.items(): t.p(f"  research_done.txt matches for [{k}]: {len(re.findall(v, log)):,}")
py = glob.glob(f"{C.PROJECT}/*.py")
n_bh = [f.split('/')[-1] for f in py if re.search(r"def bh\(|benjamini|Benjamini|q_BH", open(f, errors='ignore').read())]
t.p(f"  project scripts that implement/use Benjamini-Hochberg: {len(n_bh)}: {', '.join(sorted(n_bh)[:25])}")
t.p("  => the inventory's 'multiple-comparison correction = 0' reflects its search pattern, not the practice: BH is used throughout #26/#28/#30/#31v/regime scans.")
t.verdict("S1/S9/X22", "CONFIRMED (presentation/rigor)", "noise-floor z-values all > 2; effect sizes in outcome units shown; #28 small cells have wide exact CIs; BH is used widely so the inventory keyword count mis-states practice")
t.close()
