#!/usr/bin/env python3
"""
idea30_fit.py -- Idea #30 session 3: the PRE-REGISTERED real fit (see out/idea30/PREREG.md) + negative control + sensitivity grid + piecewise profile.
Primary spec: G=7 d stop gap, trim J=10 last launches of stopped operators, entry launch K=20, burn-in 14 d, TWFE (operator FE + calendar-day FE), x=log(k/K), operator-clustered SEs.
Primary family = 3 outcomes (O1 grad6, O2 log1p(100*fee6_SOL), O3 reach10) x 2 strata (mayhem flag of the launch) = 6 tests, BH across the 6.
Usage: python idea30_fit.py [--self-test] ; reads out/idea30/launch_panel.parquet (+ create table for the negative control)
"""
import argparse, glob, os, sys, time
import numpy as np, pandas as pd, duckdb
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import idea30_lib as L

OUT = "out/idea30"
OUTCOMES = {"O1_grad6": ("grad6", "valid_o1"), "O2_log1p100fee6": ("y_fee", "valid_o23"), "O3_reach10": ("reach10", "valid_o23")}


def bh(p):
    p = np.asarray(p, float); n = len(p); o = np.argsort(p); q = np.empty(n)
    r = p[o] * n / (np.arange(n) + 1); r = np.minimum.accumulate(r[::-1])[::-1]; q[o] = np.minimum(r, 1.0); return q


def build_sample(P, G=7, J=10, K=20, burn=14, corpus_start=None, corpus_end=None):
    """Analysis launches under spec. P has columns creator,t,k,mint,... ; returns frame with x, day, stopped, n_total."""
    g = P.groupby("creator")
    opn = g.agg(n_total=("k", "max"), t_first=("t", "min"), t_last=("t", "max"))
    opn["stopped"] = (corpus_end - opn.t_last) >= pd.Timedelta(days=G)
    opn["entrant"] = opn.t_first >= corpus_start + pd.Timedelta(days=burn)
    keep = opn[opn.entrant & (opn.n_total >= K)]
    d = P[P.creator.isin(keep.index) & (P.k > K)].merge(keep[["n_total", "stopped"]], left_on="creator", right_index=True)
    if J > 0:
        d = d[~(d.stopped & (d.k > d.n_total - J))]
    d = d.copy(); d["x"] = np.log(d.k / K)
    d["day"] = np.floor((d.t - corpus_start).dt.total_seconds() / 86400).astype(int)
    return d, keep


def fit_one(d, ycol, vcol, mh, x="x"):
    s = d[(d.mayhem == mh) & d[vcol]]
    r = L.twfe(s[ycol].values, s[[x]].values, s.creator.values, s.day.values, names=["log_k"]).iloc[0]
    return r, len(s), s.creator.nunique()


def self_test():
    ok = []; t = lambda n, c: ok.append((n, bool(c)))
    t("bh monotone / bounds", np.all(np.diff(np.sort(bh([0.001, 0.02, 0.5, 0.04])))>=0) and bh([0.5])[0] == 0.5)
    P = pd.DataFrame({"creator": ["a"] * 30 + ["b"] * 30 + ["c"] * 5, "t": list(pd.date_range("2026-09-01", periods=30, freq="D")) * 2 + list(pd.date_range("2026-09-01", periods=5, freq="D")),
                      "mint": [f"m{i}" for i in range(65)], "mayhem": False})
    P["t"] = pd.to_datetime(P.t, utc=True); P = P.sort_values(["creator", "t"]); P["k"] = P.groupby("creator").cumcount() + 1
    cs = pd.Timestamp("2026-08-08", tz="UTC"); ce = pd.Timestamp("2026-10-08", tz="UTC")
    d, keep = build_sample(P, G=7, J=10, K=20, burn=14, corpus_start=cs, corpus_end=ce)
    t("entrants with >=K launches only (a,b; not c)", set(keep.index) == {"a", "b"})
    t("stopped operators trimmed: k in 21..20 -> none left (30-10=20)", len(d) == 0)
    d0, _ = build_sample(P, G=7, J=0, K=20, burn=14, corpus_start=cs, corpus_end=ce)
    t("J=0 keeps k=21..30 for both operators (20 rows)", len(d0) == 20 and d0.k.min() == 21)
    d2, _ = build_sample(P, G=7, J=5, K=20, burn=14, corpus_start=cs, corpus_end=ce)
    t("J=5 keeps k=21..25 (10 rows)", len(d2) == 10 and d2.k.max() == 25)
    ce2 = pd.Timestamp("2026-10-01", tz="UTC") - pd.Timedelta(days=0)
    d3, _ = build_sample(P, G=7, J=10, K=20, burn=14, corpus_start=cs, corpus_end=pd.Timestamp("2026-09-30", tz="UTC"))
    t("operator active within G days of end is censored, not trimmed (a,b last launch 2026-09-30)", len(d3) == 20)
    n = sum(1 for _, k in ok if k); print(f"SELF-TEST idea30_fit: {n}/{len(ok)} passed")
    for nm, k in ok: print(f"  [{'PASS' if k else 'FAIL'}] {nm}")
    sys.exit(0 if n == len(ok) else 1)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--self-test", action="store_true"); ap.add_argument("--root"); a = ap.parse_args()
    if a.self_test: self_test()
    lines = []
    def out(s=""):
        print(s, flush=True); lines.append(str(s))
    t0 = time.time()
    P = pd.read_parquet(f"{OUT}/launch_panel.parquet")
    P["y_fee"] = np.log1p(100.0 * P.fee6_sol)
    nm = duckdb.connect().execute(f"select mint, length(min_by(token_name, block_time)) name_len from read_parquet('{a.root}/*/create/*.parquet') group by mint").df()
    P = P.merge(nm, on="mint", how="left"); P["name_len"] = P.name_len.astype(float)
    P = P.sort_values(["creator", "k"]).reset_index(drop=True)
    cs, ce = P.t.min(), P.t.max()
    out(f"PANEL {len(P):,} launches; corpus {cs} .. {ce}")
    out("PRIMARY SPEC: G=7 d, trim J=10, entry K=20, burn-in 14 d, TWFE(operator FE + calendar-day FE), x = log(k/20), operator-clustered SEs\n")
    d, keep = build_sample(P, 7, 10, 20, 14, cs, ce)
    out(f"analysis set: {len(keep):,} operators (stopped {int(keep.stopped.sum()):,} | censored {int((~keep.stopped).sum()):,}); analysis launches after trimming: {len(d):,}")
    rows = []
    for oname, (ycol, vcol) in OUTCOMES.items():
        for mh in (False, True):
            r, n, ncl = fit_one(d, ycol, vcol, mh)
            rows.append(dict(outcome=oname, stratum="mayhem" if mh else "non_mayhem", coef=r.coef, se=r.se, t=r.t, p=r.p, ci_lo=r.ci_lo, ci_hi=r.ci_hi, n=n, n_ops=ncl,
                             mean_y=d[(d.mayhem == mh) & d[vcol]][ycol].mean(), effect_20_to_200=r.coef * np.log(10)))
    F = pd.DataFrame(rows); F["q_BH6"] = bh(F.p.values)
    F.to_csv(f"{OUT}/fit_primary.csv", index=False)
    out("PRIMARY FAMILY (6 tests, BH across the 6). coef = change in outcome per unit log(k/20); effect_20_to_200 = coef*ln(10) = change from launch 20 to launch 200")
    out(F.to_string(index=False, float_format=lambda v: f"{v:.5g}"))
    pred = F[(F.stratum == "non_mayhem") & (F.coef < 0) & (F.q_BH6 < 0.05)]
    out(f"\nPRE-REGISTERED PREDICTION (non-mayhem: beta_k<0 with BH q<0.05 for >=2 of 3 outcomes): {len(pred)} of 3 outcomes -> {'SHELF LIFE DETECTED' if len(pred) >= 2 else 'NO DETECTABLE SHELF LIFE (launch-count terms)'}")
    # negative control
    out("\nNEGATIVE CONTROL: token-name length, same estimator (expected |t|<2)")
    for mh in (False, True):
        s = d[(d.mayhem == mh) & d.valid_launch & d.name_len.notna()]
        r = L.twfe(s.name_len.values, s[["x"]].values, s.creator.values, s.day.values, names=["log_k"]).iloc[0]
        out(f"  stratum={'mayhem' if mh else 'non_mayhem':10s} coef={r.coef:+.5f} se={r.se:.5f} t={r.t:+.2f} p={r.p:.3g} n={len(s):,}  {'PASS' if abs(r.t) < 2 else 'FAIL (design suspect)'}")
    # FE ladder (primary sample)
    out("\nFE LADDER on the primary sample (what the fixed effects change): pooled OLS | operator FE only | operator + calendar-day FE (primary)")
    lad = []
    for oname, (ycol, vcol) in OUTCOMES.items():
        for mh in (False, True):
            s = d[(d.mayhem == mh) & d[vcol]]
            pooled = np.polyfit(s.x.values, s[ycol].values, 1)[0]
            ro = L.twfe(s[ycol].values, s[["x"]].values, s.creator.values, np.zeros(len(s)), names=["x"]).iloc[0]
            rb = F[(F.outcome == oname) & (F.stratum == ("mayhem" if mh else "non_mayhem"))].iloc[0]
            lad.append(dict(outcome=oname, stratum="mayhem" if mh else "non_mayhem", pooled=pooled, op_FE=ro.coef, op_FE_se=ro.se, op_day_FE=rb.coef, op_day_FE_se=rb.se))
    out(pd.DataFrame(lad).to_string(index=False, float_format=lambda v: f"{v:.5g}"))
    # sensitivity grid
    out("\nSENSITIVITY GRID (one factor changed at a time from the primary spec; secondary analyses, not part of the primary family)")
    configs = [("J=0", dict(J=0)), ("J=5", dict(J=5)), ("J=10 (primary)", dict(J=10)), ("J=20", dict(J=20)),
               ("G=3", dict(G=3)), ("G=14", dict(G=14)), ("K=10", dict(K=10)), ("K=30", dict(K=30)), ("burn=7", dict(burn=7)), ("burn=21", dict(burn=21))]
    sens = []
    for lab, kw in configs:
        spec = dict(G=7, J=10, K=20, burn=14); spec.update(kw)
        dd, kp = build_sample(P, spec["G"], spec["J"], spec["K"], spec["burn"], cs, ce)
        for oname, (ycol, vcol) in OUTCOMES.items():
            for mh in (False, True):
                r, n, ncl = fit_one(dd, ycol, vcol, mh)
                sens.append(dict(config=lab, outcome=oname, stratum="mayhem" if mh else "non_mayhem", coef=r.coef, se=r.se, t=r.t, p=r.p, n=n, n_ops=ncl))
        out(f"  config {lab:16s} done: operators {len(kp):,}, launches {len(dd):,} ({time.time()-t0:.0f}s)")
    S = pd.DataFrame(sens); S.to_csv(f"{OUT}/fit_sensitivity.csv", index=False)
    out(S.to_string(index=False, float_format=lambda v: f"{v:.5g}"))
    # piecewise profile
    out("\nPIECEWISE LAUNCH-COUNT PROFILE (primary sample, TWFE; reference bin = launches 21-50; coefficients are level shifts vs the 21-50 bin)")
    bins = [(51, 100), (101, 200), (201, 10**9)]
    for oname, (ycol, vcol) in OUTCOMES.items():
        for mh in (False, True):
            s = d[(d.mayhem == mh) & d[vcol]]
            X = np.column_stack([((s.k >= lo) & (s.k <= hi)).astype(float).values for lo, hi in bins])
            r = L.twfe(s[ycol].values, X, s.creator.values, s.day.values, names=["51-100", "101-200", "201+"])
            cnt = [int(((s.k >= lo) & (s.k <= hi)).sum()) for lo, hi in bins]
            out(f"  {oname:16s} {('mayhem' if mh else 'non_mayhem'):10s} " + " | ".join(f"{i}: {r.loc[i,'coef']:+.5f} (se {r.loc[i,'se']:.5f}, n={c:,})" for i, c in zip(r.index, cnt)))
    # raw means by k bin
    out("\nRAW MEANS BY LAUNCH-COUNT BIN (no FE, primary sample, mean outcome)")
    d["kbin"] = pd.cut(d.k, [20, 50, 100, 200, 500, 10**9], labels=["21-50", "51-100", "101-200", "201-500", "501+"])
    for oname, (ycol, vcol) in OUTCOMES.items():
        for mh in (False, True):
            s = d[(d.mayhem == mh) & d[vcol]]
            m = s.groupby("kbin", observed=True)[ycol].agg(["mean", "size"])
            out(f"  {oname:16s} {('mayhem' if mh else 'non_mayhem'):10s} " + " | ".join(f"{i}: {r['mean']:.5f} (n={int(r['size']):,})" for i, r in m.iterrows()))
    out(f"\nDONE in {time.time()-t0:.0f}s; tests run in this script: primary 6 + negative control 2 + sensitivity {len(S)} + piecewise 6 families")
    open(f"{OUT}/fit_run_output.txt", "w").write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
