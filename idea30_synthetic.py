#!/usr/bin/env python3
"""
idea30_synthetic.py -- Idea #30 session 2: synthetic ground-truth test of the decay estimator (TWFE: operator FE + calendar-day FE, regressor log(k/20), launches k>20,
operators entering at launch 20). Scenarios with KNOWN truth; the estimator must recover a real decay (A), return ~0 under a calendar shock (B), informative quitting (C),
and the combinations (E, F) -- BEFORE any real fit. Scenario D (decay in CALENDAR age, not in launch index) is a misattribution DIAGNOSTIC, not a pass/fail case.
Truth in probability units: the coefficient on log(k/20) equals -b.
Outputs: out/idea30/synthetic_recovery.csv, out/idea30/synthetic_run_output.txt
Usage: python idea30_synthetic.py [--reps 8] [--n-ops 2500]
"""
import argparse, os, sys, time
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import idea30_lib as L

SCEN = {
    "A_decay_only":              dict(b=0.010),
    "B_calendar_shock_only":     dict(shock=-0.03),
    "C1_quit_after_bad_streak":  dict(kappa=10.0),
    "C2_quit_strong":            dict(kappa=25.0),
    "D_calendar_age_decay":      dict(c_age=0.001),
    "E_decay+shock+quit":        dict(b=0.010, shock=-0.03, kappa=10.0),
    "F_null+shock+quit":         dict(b=0.0, shock=-0.03, kappa=10.0),
}
TRIMS = [0, 5, 10, 20]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", type=int, default=8)
    ap.add_argument("--n-ops", type=int, default=2500)
    a = ap.parse_args()
    os.makedirs("out/idea30", exist_ok=True)
    lines = []
    def out(s=""):
        print(s, flush=True); lines.append(str(s))
    out(f"SYNTHETIC RECOVERY: {a.reps} replications x {a.n_ops} operators per scenario; coefficient on log(k/20) in probability units; truth = -b")
    rows = []
    t0 = time.time()
    for name, par in SCEN.items():
        truth = -par.get("b", 0.0)
        res = {tr: [] for tr in TRIMS}
        sizes = []
        for rep in range(a.reps):
            rng = np.random.default_rng(1000 * (list(SCEN).index(name) + 1) + rep)
            df = L.simulate(rng, n_ops=a.n_ops, **par)
            sizes.append((df.op.nunique(), (df.groupby('op').k.max() >= 20).sum(), int((df.k > 20).sum())))
            for tr in TRIMS:
                d = L.analysis_sample(df, trim=tr)
                r = L.estimate_decay(d)
                res[tr].append((r.coef, r.se, r.p))
        for tr in TRIMS:
            arr = np.array(res[tr])
            rows.append(dict(scenario=name, trim=tr, truth=truth, mean_est=arr[:, 0].mean(), sd_est=arr[:, 0].std(ddof=1), mean_se=arr[:, 1].mean(),
                             bias=arr[:, 0].mean() - truth, reject5=(arr[:, 2] < 0.05).mean(), coverage=((np.abs(arr[:, 0] - truth) < 1.96 * arr[:, 1]).mean()),
                             avg_ops_ge20=np.mean([s[1] for s in sizes]), avg_launches_post_entry=np.mean([s[2] for s in sizes])))
        out(f"  {name:26s} done ({time.time()-t0:.0f}s)")
    R = pd.DataFrame(rows)
    R.to_csv("out/idea30/synthetic_recovery.csv", index=False)
    out("\nscenario | trim | truth | mean estimate | sd across reps | mean SE | bias | reject@5% | coverage(95% CI contains truth) | avg operators>=20 | avg post-entry launches")
    for r in R.itertuples():
        out(f"  {r.scenario:26s} | trim {r.trim:2d} | {r.truth:+.4f} | {r.mean_est:+.5f} | {r.sd_est:.5f} | {r.mean_se:.5f} | {r.bias:+.5f} | {r.reject5:.2f} | {r.coverage:.2f} | {r.avg_ops_ge20:.0f} | {r.avg_launches_post_entry:,.0f}")
    open("out/idea30/synthetic_run_output.txt", "w").write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
