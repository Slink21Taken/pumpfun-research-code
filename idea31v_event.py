#!/usr/bin/env python3
"""
idea31v_event.py -- #31 variant, PART E (pre-registered, see out/idea31v/PREREG.md incl. amendments): creator-level stacked event study.
Do ESTABLISHED creators (>=5 normal launches before the custom-fee onset) change behaviour after their FIRST custom-fee launch, relative to never-adopters with a placebo event date?
Outcomes: E1 launches per day (excluding the tau-defining mint), E2 reach10 rate of that day's default-fee launches. Day e=0 is dropped. TWFE: creator FE + (event day x tau-cohort-week) FE.
Pre-trend gate: joint Wald test of leads e=-14..-2 (reference -1), p >= 0.05 required for causal reading.
Usage: python idea31v_event.py --self-test | [--synthetic]
"""
import argparse, os, sys, time
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import idea31v_lib as L
from idea30_panel import window_flags

OUT = "out/idea31v"
ONSET = pd.Timestamp("2026-09-09 19:40:00", tz="UTC")
EMIN, EMAX = -14, 14
DAY = pd.Timedelta(days=1)


def event_day(t, tau):
    return np.floor((t - tau) / DAY).astype(int)


def placebo_tau(pool_tau, strata_pool, strata_target, rng):
    """For each target stratum label draw a tau (with replacement) from pool entries of the same stratum."""
    out = np.empty(len(strata_target), dtype="datetime64[ns]"); pt = np.asarray(pool_tau, dtype="datetime64[ns]")
    for s in np.unique(strata_target):
        idx = np.flatnonzero(strata_target == s); cand = pt[strata_pool == s]
        out[idx] = rng.choice(cand, size=len(idx), replace=True)
    return out


def self_test():
    ok = []; t = lambda n, c: ok.append((n, bool(c)))
    tau = pd.Timestamp("2026-09-20 10:00", tz="UTC")
    ts = pd.Series(pd.to_datetime(["2026-09-20 09:59:59", "2026-09-20 10:00:00", "2026-09-21 09:59:59", "2026-09-21 10:00:00", "2026-09-06 10:00:00"], utc=True))
    t("event_day boundaries (-1, 0, 0, 1, -14)", list(event_day(ts, tau)) == [-1, 0, 0, 1, -14])
    rng = np.random.default_rng(0); pool = np.array(pd.to_datetime(["2026-09-10", "2026-09-11", "2026-09-30"])); sp = np.array([0, 0, 1])
    pt = placebo_tau(pool, sp, np.array([0, 1, 1, 0]), rng)
    t("placebo tau drawn only from the same stratum", all(x in set(pool[:2]) for x in pt[[0, 3]]) and all(x == pool[2] for x in pt[[1, 2]]))
    mc = np.concatenate([[0], np.cumsum(np.array([0] * 30 + [1] + [0] * 100))])
    t("24h window validity: window 5..29 clean, 6..30 touches mask, 10..34 touches, 40..64 clean", window_flags(np.array([5, 6, 10, 40]), mc, 24).tolist() == [True, False, False, True])
    # panel regression recovers a planted DiD on a tiny synthetic panel
    rng = np.random.default_rng(1); n_c = 600; ids = np.arange(n_c); adopter = ids < 150; rows = []
    for e in list(range(EMIN, 0)) + list(range(1, EMAX + 1)):
        mu = 2.0 + 0.3 * (ids % 5); y = rng.poisson(mu * (1.0 + 0.25 * (adopter & (e >= 1))))
        rows.append(pd.DataFrame({"creator": ids, "e": e, "y": y, "adopter": adopter, "cohort": ids % 3}))
    d = pd.concat(rows); d["post"] = (d.adopter & (d.e >= 1)).astype(float); d["ecoh"] = d.e * 10 + d.cohort
    tab, V = L.fe_ols(d.y.values, d[["post"]].values, [d.creator.values, d.ecoh.values], d.creator.values, ["post"])
    exp = (2.0 + 0.3 * (ids[adopter] % 5)).mean() * 0.25
    t("stacked TWFE recovers a planted +25% launch effect (within 3 SE)", abs(tab.coef["post"] - exp) < 3 * tab.se["post"] and tab.p["post"] < 1e-6)
    ks = [k for k in list(range(EMIN, 0)) + list(range(1, EMAX + 1)) if k != -1]
    X = np.column_stack([((d.adopter) & (d.e == k)).astype(float).values for k in ks])
    tabk, Vk = L.fe_ols(d.y.values, X, [d.creator.values, d.ecoh.values], d.creator.values, [f"e{k}" for k in ks])
    lead = [i for i, k in enumerate(ks) if k <= -2]
    t("pre-trend gate does not fire when pre-periods are parallel (p>0.01)", L.wald(tabk.coef.values, Vk, lead)[2] > 0.01)
    n_ = sum(1 for _, k in ok if k); print(f"SELF-TEST idea31v_event: {n_}/{len(ok)} passed")
    for nm, k in ok: print(f"  [{'PASS' if k else 'FAIL'}] {nm}")
    sys.exit(0 if n_ == len(ok) else 1)


def build_panel(M, P, rng, nstrata=3, minpre=5):
    """Returns (panel df, info dict). M mint_fee (deduped creates), P launch_panel slice (mint, valid_o23, reach10)."""
    N = M[~M.mayhem].copy(); N["custom"] = N.cfb.notna() & ~N.cfb.isin([0, 30])
    pre = N[N.t_create < ONSET].groupby("creator").size().rename("n_pre"); est = pre[pre >= minpre].index
    cust = N[N.custom & (N.t_create >= ONSET)].sort_values("t_create").groupby("creator").agg(tau=("t_create", "min"), tau_mint=("mint", "first"))
    ad = cust.loc[cust.index.intersection(est)]; ctl = pd.Index(est).difference(cust.index)
    cre = pd.DataFrame(index=est); cre["n_pre"] = pre.loc[est]; cre["adopter"] = cre.index.isin(ad.index)
    q = np.quantile(cre.n_pre, np.linspace(0, 1, nstrata + 1)[1:-1]); cre["stratum"] = np.digitize(cre.n_pre, q)
    cre["tau"] = pd.NaT; cre.loc[ad.index, "tau"] = ad.tau.values
    cre["tau"] = pd.to_datetime(cre["tau"], utc=True)
    ptau = placebo_tau(ad.tau.values, cre.loc[ad.index, "stratum"].values, cre.loc[ctl, "stratum"].values, rng)
    cre.loc[ctl, "tau"] = pd.to_datetime(ptau, utc=True); cre["tau_mint"] = pd.Series([None] * len(cre), index=cre.index, dtype="object"); cre.loc[ad.index, "tau_mint"] = ad.tau_mint.values
    cre["cohort"] = cre.tau.dt.tz_convert("UTC").dt.tz_localize(None).dt.to_period("W").astype(str)
    # launches of sample creators
    L_ = N[N.creator.isin(est)][["mint", "creator", "t_create", "cfb"]].merge(P[["mint", "valid_o23", "reach10"]], on="mint", how="left")
    L_ = L_.merge(cre[["tau", "tau_mint"]], left_on="creator", right_index=True)
    L_["e"] = event_day(L_.t_create, L_.tau)
    L_ = L_[(L_.e >= EMIN) & (L_.e <= EMAX) & (L_.e != 0) & (L_.mint != L_.tau_mint)]
    cnt = L_.groupby(["creator", "e"]).size().rename("y1")
    dfl = L_[(L_.cfb == 30) & (L_.valid_o23 == True)]
    rr = dfl.groupby(["creator", "e"]).reach10.agg(["mean", "size"]).rename(columns={"mean": "y2", "size": "n_y2"})
    # grid
    es = np.array([e for e in range(EMIN, EMAX + 1) if e != 0])
    grid = pd.MultiIndex.from_product([cre.index, es], names=["creator", "e"]).to_frame(index=False)
    grid = grid.merge(cre[["adopter", "tau", "cohort", "n_pre", "stratum"]], left_on="creator", right_index=True)
    mk = pd.read_parquet("out/regime_scan_full/masks.parquet"); mk.index = pd.DatetimeIndex(mk.index).tz_convert("UTC"); grid0 = mk.index[0]
    cum = np.concatenate([[0], np.cumsum(mk["create"].values.astype(int))])
    start = grid.tau + grid.e * DAY
    h0 = np.floor((start - grid0).dt.total_seconds().values / 3600).astype(int)
    grid["valid"] = window_flags(h0, cum, 24)
    grid = grid.merge(cnt, on=["creator", "e"], how="left").merge(rr, on=["creator", "e"], how="left")
    grid["y1"] = grid.y1.fillna(0.0); grid["ly1"] = np.log1p(grid.y1)
    grid = grid[grid.valid].copy()
    pm = grid[grid.e < 0].groupby("creator").y1.mean().rename("pre_mean"); grid = grid.merge(pm, left_on="creator", right_index=True, how="left")
    grid["y1r"] = np.where(grid.pre_mean > 0, grid.y1 / grid.pre_mean.where(grid.pre_mean > 0), np.nan)   # POST-HOC relative outcome (see PREREG amendment)
    grid["post"] = (grid.adopter & (grid.e >= 1)).astype(float); grid["ecoh"] = pd.factorize(grid.e.astype(str) + "|" + grid.cohort.astype(str))[0]
    return grid, dict(n_est=len(est), n_adopt=int(cre.adopter.sum()), n_ctl=int((~cre.adopter).sum()), cre=cre)


def run_models(g, label, out, gate_only=False):
    res = {}
    ks = [k for k in range(EMIN, EMAX + 1) if k not in (-1, 0)]
    for yname, ycol, d in [("E1_launches_per_day", "y1", g), ("E1s_log1p_launches", "ly1", g), ("E2_reach_rate_default", "y2", g[g.y2.notna()]), ("POSTHOC_E1r_relative_launches", "y1r", g[g.y1r.notna()])]:
        tab, V = L.fe_ols(d[ycol].values, d[["post"]].values, [d.creator.values, d.ecoh.values], d.creator.values, ["post"])
        X = np.column_stack([((d.adopter) & (d.e == k)).astype(float).values for k in ks])
        tk, Vk = L.fe_ols(d[ycol].values, X, [d.creator.values, d.ecoh.values], d.creator.values, [f"e{k}" for k in ks])
        lead = [i for i, k in enumerate(ks) if k <= -2]; chi2, df, p = L.wald(tk.coef.values, Vk, lead)
        lag = [i for i, k in enumerate(ks) if k >= 1]; chi2b, dfb, pb = L.wald(tk.coef.values, Vk, lag)
        r = tab.loc["post"]; base = float(d[(d.adopter) & (d.e < 0)][ycol].mean())
        res[yname] = dict(post_coef=r.coef, se=r.se, t=r.t, p=r.p, ci_lo=r.ci_lo, ci_hi=r.ci_hi, n=int(r.n), clusters=int(r.n_clusters), adopter_pre_mean=base,
                          lead_chi2=chi2, lead_df=df, lead_p=p, lag_p=pb, tk=tk)
    return res


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--self-test", action="store_true"); ap.add_argument("--synthetic", action="store_true"); ap.add_argument("--strata", type=int, default=3); ap.add_argument("--minpre", type=int, default=5); ap.add_argument("--tag", default=""); ap.add_argument("--no-synth", action="store_true"); a = ap.parse_args()
    if a.self_test: self_test()
    lines = []
    def out(s=""):
        print(s, flush=True); lines.append(str(s))
    t0 = time.time(); rng = np.random.default_rng(20261208)
    M = pd.read_parquet(f"{OUT}/mint_fee.parquet"); P = pd.read_parquet("out/idea30/launch_panel.parquet", columns=["mint", "valid_o23", "reach10"])
    g, info = build_panel(M, P, rng, a.strata, a.minpre)
    cre = info["cre"]
    out(f"[strata={a.strata} minpre={a.minpre} tag={a.tag!r}]"); out(f"PART E SAMPLE: established creators (>={a.minpre} pre-onset normal launches) {info['n_est']:,}; adopters {info['n_adopt']:,}; never-adopter controls {info['n_ctl']:,} (placebo tau drawn from adopters' tau within n_pre terciles)")
    ad_valid = g[g.adopter].groupby("creator").e.agg(lambda s: (s < 0).any() and (s >= 1).any()); out(f"   adopters with >=1 valid pre day AND >=1 valid post day: {int(ad_valid.sum()):,} (stop rule: >=500 required) -> {'OK' if ad_valid.sum() >= 500 else 'INFEASIBLE'}")
    out(f"   creator-days after validity filters: {len(g):,}; adopter first-custom dates by week: " + str(cre[cre.adopter].cohort.value_counts().sort_index().to_dict()))
    bal = cre.groupby("adopter").n_pre.describe()[["count", "mean", "50%", "max"]]; out("   pre-onset launches (balance, strata-matched placebo taus):\n" + bal.to_string(float_format=lambda v: f"{v:.1f}"))
    raw = g.groupby(["adopter", "e"]).y1.mean().unstack(0); raw.columns = ["control", "adopter"]
    out("\nRAW MEAN LAUNCHES/DAY by event day (no FE): e, control, adopter")
    out(raw.to_string(float_format=lambda v: f"{v:.3f}"))
    out("   e=0 dropped by design (see PREREG amendment).")
    R = run_models(g, "real", out)
    out("\nPRIMARY (stacked TWFE: creator FE + event-day x cohort-week FE; post = adopter x 1[e>=1]; creator-clustered) -- pre-trend gate: Wald on leads e=-14..-2 (p>=0.05 required)")
    rows = []
    for k, r in R.items():
        rows.append({kk: vv for kk, vv in r.items() if kk != "tk"} | {"outcome": k})
    T = pd.DataFrame(rows).set_index("outcome")
    prim = T.loc[["E1_launches_per_day", "E2_reach_rate_default"]]; T["q_BH2"] = np.nan
    from idea31v_tokens import bh
    T.loc[prim.index, "q_BH2"] = bh(prim.p.values)
    T["gate_pass"] = T.lead_p >= 0.05
    out(T.to_string(float_format=lambda v: f"{v:.5g}"))
    T.to_csv(f"{OUT}/event_results{a.tag}.csv")
    out("\nEVENT-TIME COEFFICIENTS (adopter x e dummies, reference e=-1), E1 launches/day: e, coef, se")
    tk = R["E1_launches_per_day"]["tk"]; out(tk[["coef", "se", "p"]].to_string(float_format=lambda v: f"{v:.4f}"))
    tk.to_csv(f"{OUT}/event_time_E1{a.tag}.csv"); R["E2_reach_rate_default"]["tk"].to_csv(f"{OUT}/event_time_E2{a.tag}.csv")
    out("\nEVENT-TIME COEFFICIENTS, E2 reach rate of default-fee launches: e, coef, se"); out(R["E2_reach_rate_default"]["tk"][["coef", "se", "p"]].to_string(float_format=lambda v: f"{v:.4f}"))
    # synthetic
    if not a.no_synth:
        out("\nSYNTHETIC CHECK on the real panel structure (pseudo-adopters drawn from CONTROLS only; planted effects added to pseudo-adopters' launches)")
        ctl_ids = cre.index[~cre.adopter].values; n_ps = info["n_adopt"]; sy = []
        for scen, post_f, ramp in [("null", 0.0, 0.0), ("plant +20% post", 0.2, 0.0), ("plant pre-trend ramp (no post effect)", 0.0, 0.03), ("POSTHOC plant +150% post", 1.5, 0.0), ("POSTHOC plant ramp to ~+130% (no post effect)", 0.0, 0.10)]:
            reps = 20 if scen == "null" else 10; est_, gp = [], []; sid = ["null", "plant +20% post", "plant pre-trend ramp (no post effect)", "POSTHOC plant +150% post", "POSTHOC plant ramp to ~+130% (no post effect)"].index(scen)
            for rep in range(reps):
                r_ = np.random.default_rng(100 * rep + sid + 1)
                ps = r_.choice(ctl_ids, n_ps, replace=False); d = g[g.creator.isin(ctl_ids)].copy()
                d["adopter"] = d.creator.isin(ps); e_ = d.e.values
                extra = np.zeros(len(d))
                if post_f: extra = np.where(d.adopter.values & (e_ >= 1), r_.poisson(post_f * d.y1.values), 0)
                if ramp: extra = np.where(d.adopter.values & (e_ < 0), r_.poisson(np.clip(ramp * (e_ + 15), 0, 1.5) * d.y1.values), 0)
                d["y1"] = d.y1.values + extra; d["post"] = (d.adopter & (d.e >= 1)).astype(float)
                ks = [k for k in range(EMIN, EMAX + 1) if k not in (-1, 0)]
                tab, _ = L.fe_ols(d.y1.values, d[["post"]].values, [d.creator.values, d.ecoh.values], d.creator.values, ["post"])
                Xk = np.column_stack([(d.adopter & (d.e == k)).astype(float).values for k in ks])
                tk_, Vk_ = L.fe_ols(d.y1.values, Xk, [d.creator.values, d.ecoh.values], d.creator.values, [f"e{k}" for k in ks])
                est_.append(tab.coef["post"]); gp.append(L.wald(tk_.coef.values, Vk_, [i for i, k in enumerate(ks) if k <= -2])[2])
            base = float(g[g.creator.isin(ctl_ids) & (g.e >= 1)].y1.mean())
            sy.append(dict(scenario=scen, reps=reps, mean_post_coef=np.mean(est_), sd=np.std(est_, ddof=1), expected_if_planted=post_f * base, gate_fires_share=float(np.mean(np.array(gp) < 0.05)), median_gate_p=float(np.median(gp))))
        S = pd.DataFrame(sy); out(S.to_string(index=False, float_format=lambda v: f"{v:.4g}")); S.to_csv(f"{OUT}/event_synthetic{a.tag}.csv", index=False)
    out(f"\nDONE {time.time()-t0:.0f}s")
    open(f"{OUT}/event_run_output{a.tag}.txt", "w").write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
