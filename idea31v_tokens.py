#!/usr/bin/env python3
"""
idea31v_tokens.py -- #31 variant, PART T (pre-registered in out/idea31v/PREREG.md): token-level comparison of custom-creator-fee launches vs default-fee launches.
SAMPLE: normal mints created 2026-09-12 17:00 .. 2026-10-07 20:00 UTC, fee observed, cfb==30 (default) or cfb not in {0,30} (custom). Outcomes (unit-free): Y1 reach10, Y2 grad24, Y3 log1p(distinct buyers 6 h).
Specs: Ta hour FE | Tb hour FE + creator FE | Tc hour FE + creation-reserve bin dummies. T2 dose: custom only, cfb/100 + reserve bins + hour FE. BH across the 9 primary tests (Tb,Tc x3 + T2 x3).
Usage: python idea31v_tokens.py --self-test | --root <snapshot p01_... dir>
"""
import argparse, os, sys, time
import numpy as np, pandas as pd, duckdb
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import idea31v_lib as L
from idea30_panel import window_flags

OUT = "out/idea31v"
T0, T1 = pd.Timestamp("2026-09-12 17:00:00", tz="UTC"), pd.Timestamp("2026-10-07 20:00:00", tz="UTC")
BIN_EDGES = np.array([0, 0.1, 1, 3, 10, 29, 31, 100, 1000, np.inf]) * 1e9
BIN_NAMES = ["<0.1", "0.1-1", "1-3", "3-10", "10-29", "29-31(std)", "31-100", "100-1000", ">1000"]
STD = BIN_NAMES.index("29-31(std)")


def bh(p):
    p = np.asarray(p, float); n = len(p); o = np.argsort(p); q = np.empty(n)
    r = p[o] * n / (np.arange(n) + 1); r = np.minimum.accumulate(r[::-1])[::-1]; q[o] = np.minimum(r, 1.0); return q


def reserve_bin(v):
    return np.clip(np.searchsorted(BIN_EDGES, np.asarray(v, float), side="right") - 1, 0, len(BIN_NAMES) - 1)


def bin_dummies(b, drop=STD):
    cols = [j for j in range(len(BIN_NAMES)) if j != drop and (b == j).any()]
    return np.column_stack([(b == j).astype(float) for j in cols]), [f"bin_{BIN_NAMES[j]}" for j in cols]


def perm_null_coef(y, x, hour, nperm, rng):
    """Permutation null of the hour-FE coefficient of x on y (labels permuted within hours; FWL shortcut)."""
    h = pd.factorize(hour)[0]; cnt = np.bincount(h)
    ydm = y - (np.bincount(h, weights=y) / cnt)[h]
    xdm = x - (np.bincount(h, weights=x) / cnt)[h]
    den = float(xdm @ xdm); order0 = np.argsort(h, kind="stable"); hs = h[order0]; xs = x[order0]
    out = np.empty(nperm)
    for i in range(nperm):
        o = np.lexsort((rng.random(len(hs)), hs)); xp = np.empty_like(xs); xp[order0] = xs[o]
        out[i] = float(ydm @ xp) / den
    return out


def self_test():
    ok = []; t = lambda n, c: ok.append((n, bool(c)))
    t("reserve bins: 30e9 -> std, 1.9e9 -> '1-3', 5e12 -> '>1000', 0.005e9 -> '<0.1'", [BIN_NAMES[i] for i in reserve_bin([30e9, 1.9e9, 5e12, 0.005e9])] == ["29-31(std)", "1-3", ">1000", "<0.1"])
    D, nm = bin_dummies(reserve_bin([30e9, 1.9e9, 1.9e9, 5e12])); t("bin dummies drop the reference bin and empty bins", D.shape == (4, 2) and D.sum() == 3)
    rng = np.random.default_rng(3); n = 4000; hour = rng.integers(0, 40, n); x = (rng.uniform(size=n) < 0.2 + 0.01 * (hour % 5)).astype(float)
    y = 0.5 * x + 0.1 * hour + rng.normal(size=n)
    tab, _ = L.fe_ols(y, x, [hour], np.arange(n), ["x"]); null = perm_null_coef(y, x, hour, 400, rng)
    t("permutation null centred near 0 and sd ~ analytic SE (within 25%)", abs(null.mean()) < 0.03 and abs(null.std() / tab.se["x"] - 1) < 0.25)
    t("observed true effect is outside the permutation null (|obs| > 99th pct)", abs(tab.coef["x"]) > np.quantile(np.abs(null), 0.99))
    t("BH monotone", np.all(np.diff(np.sort(bh([0.001, 0.02, 0.5, 0.04]))) >= 0))
    n_ = sum(1 for _, k in ok if k); print(f"SELF-TEST idea31v_tokens: {n_}/{len(ok)} passed")
    for nm_, k in ok: print(f"  [{'PASS' if k else 'FAIL'}] {nm_}")
    sys.exit(0 if n_ == len(ok) else 1)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--self-test", action="store_true"); ap.add_argument("--root"); a = ap.parse_args()
    if a.self_test: self_test()
    lines = []
    def out(s=""):
        print(s, flush=True); lines.append(str(s))
    t0 = time.time(); R = a.root
    M = pd.read_parquet(f"{OUT}/mint_fee.parquet")
    P = pd.read_parquet("out/idea30/launch_panel.parquet", columns=["mint", "t", "valid_launch", "valid_o1", "valid_o23", "reach10", "n_buys6", "grad_time"])
    mk = pd.read_parquet("out/regime_scan_full/masks.parquet"); mk.index = pd.DatetimeIndex(mk.index).tz_convert("UTC"); grid0 = mk.index[0]
    cum = {c: np.concatenate([[0], np.cumsum(mk[c].values.astype(int))]) for c in ["create", "graduate"]}
    S = M[(~M.mayhem) & M.cfb.notna() & (M.t_create >= T0) & (M.t_create <= T1)].merge(P[["mint", "valid_launch", "valid_o23", "reach10", "n_buys6"]], on="mint", how="left")
    S = S[S.cfb.isin([30]) | ~S.cfb.isin([0, 30])].copy()
    S["custom"] = (S.cfb != 30).astype(float); S["cfb"] = S.cfb.astype(float)
    h = np.floor((S.t_create - grid0).dt.total_seconds().values / 3600).astype(int)
    gmax = M.grad_time.max()
    S["valid_g24"] = window_flags(h, cum["create"], 0) & window_flags(h, cum["graduate"], 24) & (S.t_create + pd.Timedelta(hours=24) <= gmax)
    S["grad24"] = (S.grad_time.notna() & (S.grad_time <= S.t_create + pd.Timedelta(hours=24))).astype(float)
    # distinct buyers in 6h
    con = duckdb.connect(); con.execute("set TimeZone='UTC'; set threads=4; set memory_limit='9GB'; set preserve_insertion_order=false; set temp_directory='duckdb_tmp'")
    con.register("S", S[["mint", "t_create"]])
    nb = con.execute(f"""select s.mint, count(distinct t.trade_user) n_buyers6 from read_parquet('{R}/*/trade/*.parquet') t join S s on t.mint = s.mint
                         where t.is_buy and t.block_time >= s.t_create - interval 1 minute and t.block_time <= s.t_create + interval 6 hour group by s.mint""").df()
    S = S.merge(nb, on="mint", how="left"); S["n_buyers6"] = S.n_buyers6.fillna(0)
    S["y1"] = S.reach10.astype(float); S["y2"] = S.grad24; S["y3"] = np.log1p(S.n_buyers6)
    S["hour"] = np.floor((S.t_create - T0).dt.total_seconds() / 3600).astype(int); S["rbin"] = reserve_bin(S.v_sol0.values)
    out(f"PART T SAMPLE: {len(S):,} normal mints created {T0} .. {T1}; default (cfb 30) {int((S.custom==0).sum()):,}; custom {int(S.custom.sum()):,}; creators {S.creator.nunique():,}; ({time.time()-t0:.0f}s)")
    out("   valid for Y1/Y3: " + f"{int(S.valid_o23.sum()):,}; valid for Y2: {int(S.valid_g24.sum()):,}")
    out("\nOVERLAP: creation-reserve bin x group (counts; share of the group in the bin)")
    ov = pd.crosstab(pd.Categorical([BIN_NAMES[i] for i in S.rbin], BIN_NAMES), np.where(S.custom == 1, "custom", "default"))
    ov["custom_share"] = ov.custom / ov.custom.sum(); ov["default_share"] = ov.default / ov.default.sum(); out(ov.to_string(float_format=lambda v: f"{v:.4f}"))
    sw = S.groupby("creator").custom.agg(["min", "max", "size"]); sw = sw[(sw["min"] == 0) & (sw["max"] == 1)]
    out(f"\nSWITCHERS (creators with BOTH custom and default mints in the sample): {len(sw):,}; their mints {int(sw['size'].sum()):,}")
    out("\nRAW OUTCOME MEANS by fee group (valid mints)")
    S["grp"] = pd.cut(S.cfb, [-1, 0.5, 29.5, 30.5, 99.5, 100.5, 299.5, 1e9], labels=["0?", "1-29", "30 default", "31-99", "100", "101-299", "300+"])
    rows = []
    for g, s in S.groupby("grp", observed=True):
        r = dict(group=g, n=len(s))
        for y, v in [("y1_reach10", "valid_o23"), ("y2_grad24", "valid_g24"), ("y3_log1p_buyers", "valid_o23")]:
            ss = s[s[v]]; r[y] = ss[y.split("_")[0]].mean() if len(ss) else np.nan; r["n_" + y.split("_")[0]] = len(ss)
        rows.append(r)
    out(pd.DataFrame(rows).to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    # ---- regressions
    OUTC = [("Y1_reach10", "y1", "valid_o23"), ("Y2_grad24", "y2", "valid_g24"), ("Y3_log1p_buyers6", "y3", "valid_o23")]
    res = []
    for oname, y, v in OUTC:
        s = S[S[v]]
        yv, xv = s[y].values, s[["custom"]].values
        ta, _ = L.fe_ols(yv, xv, [s.hour.values], s.creator.values, ["custom"])
        tb, _ = L.fe_ols(yv, xv, [s.creator.values, s.hour.values], s.creator.values, ["custom"])
        D, dn = bin_dummies(s.rbin.values)
        tc, _ = L.fe_ols(yv, np.column_stack([xv, D]), [s.hour.values], s.creator.values, ["custom"] + dn)
        td_, _ = L.fe_ols(yv, np.column_stack([xv, D]), [s.creator.values, s.hour.values], s.creator.values, ["custom"] + dn)   # EXPLORATORY post-hoc (see PREREG amendment)
        for spec, tt in [("Ta_hourFE", ta), ("Tb_hour+creatorFE", tb), ("Tc_hourFE+reserveBins", tc), ("EXPL_Td_creatorFE+hourFE+reserveBins", td_)]:
            r = tt.loc["custom"]; res.append(dict(outcome=oname, spec=spec, coef=r.coef, se=r.se, t=r.t, p=r.p, ci_lo=r.ci_lo, ci_hi=r.ci_hi, n=int(r.n), clusters=int(r.n_clusters),
                                                   mean_default=float(s[s.custom == 0][y].mean())))
        # dose within custom
        sc = s[s.custom == 1]; D2, dn2 = bin_dummies(sc.rbin.values, drop=-1) if False else bin_dummies(sc.rbin.values, drop=int(pd.Series(sc.rbin).mode().iloc[0]))
        td, _ = L.fe_ols(sc[y].values, np.column_stack([sc.cfb.values / 100.0, D2]), [sc.hour.values], sc.creator.values, ["cfb_per100"] + dn2)
        r = td.loc["cfb_per100"]; res.append(dict(outcome=oname, spec="T2_dose_custom_only", coef=r.coef, se=r.se, t=r.t, p=r.p, ci_lo=r.ci_lo, ci_hi=r.ci_hi, n=int(r.n), clusters=int(r.n_clusters), mean_default=float(sc[y].mean())))
        td2, _ = L.fe_ols(sc[y].values, np.column_stack([sc.cfb.values / 100.0, D2]), [sc.creator.values, sc.hour.values], sc.creator.values, ["cfb_per100"] + dn2); r = td2.loc["cfb_per100"]   # EXPLORATORY post-hoc
        res.append(dict(outcome=oname, spec="EXPL_T2b_dose_creatorFE", coef=r.coef, se=r.se, t=r.t, p=r.p, ci_lo=r.ci_lo, ci_hi=r.ci_hi, n=int(r.n), clusters=int(r.n_clusters), mean_default=float(sc[y].mean())))
        # standard-curve-only
        ss = s[s.rbin == STD]
        if ss.custom.sum() >= 20:
            tt, _ = L.fe_ols(ss[y].values, ss[["custom"]].values, [ss.hour.values], ss.creator.values, ["custom"]); r = tt.loc["custom"]
            res.append(dict(outcome=oname, spec="SEC_standard_curve_only", coef=r.coef, se=r.se, t=r.t, p=r.p, ci_lo=r.ci_lo, ci_hi=r.ci_hi, n=int(r.n), clusters=int(r.n_clusters), mean_default=float(ss[ss.custom == 0][y].mean())))
    Rz = pd.DataFrame(res)
    prim = Rz[Rz.spec.isin(["Tb_hour+creatorFE", "Tc_hourFE+reserveBins", "T2_dose_custom_only"])].copy()
    prim["q_BH9"] = bh(prim.p.values); Rz = Rz.merge(prim[["outcome", "spec", "q_BH9"]], on=["outcome", "spec"], how="left")
    Rz.to_csv(f"{OUT}/tokens_results.csv", index=False)
    out("\nRESULTS (coef on custom [or on cfb/100 for the dose spec]; LPM/linear; creator-clustered; q = BH across the 9 primary tests = Tb, Tc, T2 x 3 outcomes)")
    out(Rz.to_string(index=False, float_format=lambda v: f"{v:.5g}"))
    p1 = Rz[(Rz.spec == "Tb_hour+creatorFE") & (Rz.coef < 0) & (Rz.q_BH9 < 0.05)]; p2 = Rz[(Rz.spec == "T2_dose_custom_only") & (Rz.coef < 0) & (Rz.q_BH9 < 0.05)]
    out(f"\nPREDICTION P1 (Tb custom<0, BH q<0.05, >=2 of 3 outcomes): {len(p1)} of 3 -> {'SUPPORTED' if len(p1) >= 2 else 'NOT SUPPORTED'}")
    out(f"PREDICTION P2 (T2 dose slope<0, BH q<0.05, >=2 of 3 outcomes): {len(p2)} of 3 -> {'SUPPORTED' if len(p2) >= 2 else 'NOT SUPPORTED'}")
    # placebo + cross-check
    rng = np.random.default_rng(20261207)
    s = S[S.valid_o23]; null = perm_null_coef(s.y1.values, s.custom.values, s.hour.values, 500, rng)
    obs = Rz[(Rz.outcome == "Y1_reach10") & (Rz.spec == "Ta_hourFE")].coef.iloc[0]
    out(f"\nPLACEBO (500 within-hour permutations of the custom label, Ta, Y1): null mean {null.mean():+.5f}, sd {null.std():.5f}, 2.5%/97.5% = {np.quantile(null,0.025):+.5f}/{np.quantile(null,0.975):+.5f}; observed {obs:+.5f}; permutation p = {(np.sum(np.abs(null) >= abs(obs)) + 1) / 501:.4f}")
    import statsmodels.api as sm
    sub = s.sample(30000, random_state=1); Xd = pd.get_dummies(sub.hour, prefix="h", drop_first=True).astype(float); Xd.insert(0, "custom", sub.custom.values)
    m = sm.OLS(sub.y1.values, sm.add_constant(Xd)).fit(); tt, _ = L.fe_ols(sub.y1.values, sub[["custom"]].values, [sub.hour.values], sub.creator.values, ["custom"])
    out(f"CROSS-CHECK vs statsmodels OLS with explicit hour dummies (30k-row subsample, Ta, Y1): coef {tt.coef['custom']:.8f} vs {m.params['custom']:.8f} (diff {abs(tt.coef['custom']-m.params['custom']):.1e})")
    assert abs(tt.coef["custom"] - m.params["custom"]) < 1e-8
    out(f"\nDONE {time.time()-t0:.0f}s. Tests run: 9 primary + 3 Ta + up to 3 standard-curve secondary + 1 placebo family.")
    open(f"{OUT}/tokens_run_output.txt", "w").write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
