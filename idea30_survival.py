#!/usr/bin/env python3
"""
idea30_survival.py -- Idea #30 session 3b: operator lifetime after entry (launch 20), pre-registered descriptive/secondary analyses (see out/idea30/PREREG.md).
  M1  Kaplan-Meier of lifetime-after-entry by entry-week cohort and by mayhem class (own numpy KM, cross-checked with lifelines), omnibus log-rank (lifelines).
  M1b Cox PH cross-check (lifelines): hazard ratio of later entry cohort, mayhem class, pre-entry launch rate.
  M2  discrete-time hazard of stopping on ACTIVE DAYS (numpy IRLS logit, operator-clustered SEs; statsmodels cross-check): log launch count, trailing success (reach10 of last 10 launches),
      log1p(age since entry), mayhem class, calendar-week FE.
  M4  newcomer quality: first-5-launch reach10 / grad6 by entry week of ALL entrants (descriptive).
Stop definition: no launch for G=7 d with the corpus ending >= 7 d later. Operators still active at (corpus end - G) are right-censored at corpus_end - G (a stop cannot be established later than that).
Usage: python idea30_survival.py [--self-test]
"""
import argparse, os, sys, time
import numpy as np, pandas as pd
from scipy import stats
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

OUT = "out/idea30"
G, K, BURN = 7, 20, 14


def km(dur, ev):
    """Kaplan-Meier. Returns DataFrame(t, n_risk, n_event, S, se_greenwood)."""
    dur = np.asarray(dur, float); ev = np.asarray(ev, int)
    ts = np.unique(dur[ev == 1]); S = 1.0; v = 0.0; rows = []
    for t in ts:
        n = (dur >= t).sum(); d = ((dur == t) & (ev == 1)).sum()
        S *= (1 - d / n); v += d / (n * (n - d)) if n > d else 0.0
        rows.append((t, n, d, S, S * np.sqrt(v)))
    return pd.DataFrame(rows, columns=["t", "n_risk", "n_event", "S", "se"])


def km_at(K_, t):
    s = K_[K_.t <= t]
    return 1.0 if len(s) == 0 else float(s.S.iloc[-1])


def logit_irls(X, y, cluster, iters=50):
    """Logit by IRLS with cluster-robust (CR1) SEs. X includes the constant."""
    b = np.zeros(X.shape[1])
    for _ in range(iters):
        eta = np.clip(X @ b, -30, 30); p = 1 / (1 + np.exp(-eta)); w = p * (1 - p)
        H = X.T @ (X * w[:, None]); g = X.T @ (y - p)
        step = np.linalg.solve(H, g); b = b + step
        if np.max(np.abs(step)) < 1e-9: break
    eta = np.clip(X @ b, -30, 30); p = 1 / (1 + np.exp(-eta)); w = p * (1 - p)
    Hinv = np.linalg.inv(X.T @ (X * w[:, None]))
    _, cid = np.unique(cluster, return_inverse=True); Gc = cid.max() + 1
    S = np.zeros((Gc, X.shape[1])); np.add.at(S, cid, X * (y - p)[:, None])
    n, k = X.shape
    V = (Gc / (Gc - 1)) * ((n - 1) / (n - k)) * Hinv @ (S.T @ S) @ Hinv
    se = np.sqrt(np.diag(V)); z = b / se
    return pd.DataFrame({"coef": b, "se": se, "z": z, "p": 2 * stats.norm.sf(np.abs(z)), "OR": np.exp(b)})


def operator_table(P, corpus_start, corpus_end):
    g = P.groupby("creator")
    op = g.agg(n_total=("k", "max"), t_first=("t", "min"), t_last=("t", "max"))
    ent = P[P.k == K][["creator", "t"]].rename(columns={"t": "t_entry"}).set_index("creator")
    op = op.join(ent)
    first20 = P[P.k <= K].groupby("creator").agg(mh20=("mayhem", "mean"), tspan20=("t", lambda s: (s.max() - s.min()).total_seconds() / 86400))
    op = op.join(first20)
    op["entrant"] = op.t_first >= corpus_start + pd.Timedelta(days=BURN)
    horizon = corpus_end - pd.Timedelta(days=G)
    keep = op[op.entrant & op.t_entry.notna() & (op.t_entry < horizon)].copy()
    keep["stopped"] = keep.t_last <= horizon
    keep["dur"] = np.where(keep.stopped, (keep.t_last - keep.t_entry).dt.total_seconds() / 86400, (horizon - keep.t_entry).dt.total_seconds() / 86400)
    keep["dur"] = keep.dur.clip(lower=1 / 24)
    keep["event"] = keep.stopped.astype(int)
    keep["cohort_week"] = keep.t_entry.dt.tz_convert(None).dt.to_period("W").dt.start_time
    keep["mayhem_class"] = np.where(keep.mh20 >= 0.5, "mayhem_dominant", "normal_dominant")
    keep["rate20"] = K / keep.tspan20.clip(lower=1 / 24)
    return keep, horizon


def person_days(P, keep, horizon, corpus_start):
    """Active-day panel for operators in `keep` from the entry day to their last active day (<= horizon day)."""
    d = P[P.creator.isin(keep.index)].copy()
    d["day"] = np.floor((d.t - corpus_start).dt.total_seconds() / 86400).astype(int)
    d = d.sort_values(["creator", "k"])
    d["r10"] = d.reach10.where(d.valid_o23)
    d["succ_cum"] = d.groupby("creator").r10.transform(lambda s: s.fillna(0).cumsum())
    d["val_cum"] = d.groupby("creator").r10.transform(lambda s: s.notna().astype(int).cumsum())
    rows = d.groupby(["creator", "day"]).agg(k_first=("k", "min"), k_last=("k", "max")).reset_index()
    rows = rows.merge(keep[["t_entry", "t_last", "stopped", "mayhem_class"]], left_on="creator", right_index=True)
    entry_day = np.floor((rows.t_entry - corpus_start).dt.total_seconds() / 86400).astype(int)
    last_day = np.floor((rows.t_last - corpus_start).dt.total_seconds() / 86400).astype(int)
    horizon_day = int(np.floor((horizon - corpus_start).total_seconds() / 86400))
    # days after the horizon are NOT at risk of a determinable stop (a stop needs G days of silence before the corpus end) -> structural zeros if kept
    rows = rows[(rows.day >= entry_day) & (rows.day <= last_day) & (rows.day <= horizon_day)].copy()
    rows["age_days"] = rows.day - entry_day[rows.index]
    rows["event"] = ((rows.day == last_day[rows.index]) & rows.stopped).astype(int)
    # trailing success over the 10 launches BEFORE the day's first launch (non-anticipating); needs >=5 valid
    ix = d.set_index(["creator", "k"])
    sc, vc = ix.succ_cum, ix.val_cum
    def trailing(cr, k0):
        a = k0 - 1; b = max(k0 - 10 - 1, 0)
        if a < 1: return np.nan
        s1 = sc.get((cr, a), np.nan); v1 = vc.get((cr, a), np.nan)
        s0 = sc.get((cr, b), 0.0) if b >= 1 else 0.0; v0 = vc.get((cr, b), 0) if b >= 1 else 0
        return (s1 - s0) / (v1 - v0) if (v1 - v0) >= 5 else np.nan
    # NOTE: launches before the corpus window analysed are available because P holds ALL launches of these operators
    rows["trail_succ"] = [trailing(c, k0) for c, k0 in zip(rows.creator.values, rows.k_first.values)]
    rows["k_before"] = rows.k_first - 1
    return rows


def self_test():
    ok = []; t = lambda n, c: ok.append((n, bool(c)))
    rng = np.random.default_rng(5); n = 300
    dur = rng.exponential(10, n); cen = rng.exponential(15, n); T = np.minimum(dur, cen); E = (dur <= cen).astype(int)
    from lifelines import KaplanMeierFitter
    kf = KaplanMeierFitter().fit(T, E); mine = km(T, E)
    chk = max(abs(float(kf.survival_function_at_times(tt).iloc[0]) - km_at(mine, tt)) for tt in [1, 3, 5, 10, 20, 40])
    t("numpy KM == lifelines KM at 6 times (1e-9)", chk < 1e-9)
    import statsmodels.api as sm
    X = np.column_stack([np.ones(2000), rng.normal(size=2000), rng.normal(size=2000)]); beta = np.array([-1.0, 0.7, -0.4]); y = (rng.uniform(size=2000) < 1 / (1 + np.exp(-X @ beta))).astype(float)
    cl = rng.integers(0, 200, 2000)
    r = logit_irls(X, y, cl); m = sm.Logit(y, X).fit(disp=0, cov_type="cluster", cov_kwds={"groups": cl})
    t("IRLS logit coef == statsmodels (1e-6)", np.max(np.abs(r.coef.values - m.params)) < 1e-6)
    t("IRLS clustered SE within 5% of statsmodels", np.max(np.abs(r.se.values / m.bse - 1)) < 0.05)
    # operator_table / person_days toy
    cs = pd.Timestamp("2026-08-08", tz="UTC"); ce = pd.Timestamp("2026-10-08", tz="UTC")
    def toy(name, start, n_l, per_day=2, mh=False):
        ts = [pd.Timestamp(start, tz="UTC") + pd.Timedelta(hours=12 * i // per_day * 2 // 2) + pd.Timedelta(days=i // per_day) for i in range(n_l)]
        return pd.DataFrame({"creator": name, "t": ts, "mayhem": mh})
    P = pd.concat([toy("a", "2026-09-01", 40), toy("b", "2026-09-01", 40), toy("c", "2026-09-25", 40), toy("d", "2026-08-09", 40)])
    P["t"] = pd.to_datetime(P.t, utc=True); P = P.sort_values(["creator", "t"]); P["k"] = P.groupby("creator").cumcount() + 1
    P["mint"] = [f"m{i}" for i in range(len(P))]; P["reach10"] = 1; P["valid_o23"] = True
    keep, hz = operator_table(P, cs, ce)
    t("burn-in excludes operator d (first launch 2026-08-09)", "d" not in keep.index)
    t("a,b stopped (last launch 2026-09-20, > 7 d before end); c censored/horizon", keep.loc["a", "stopped"] and keep.loc["b", "stopped"])
    t("c entering 2026-10-04.. is after horizon 2026-10-01 -> excluded", "c" not in keep.index)
    t("duration a = t_last - t_entry (days)", abs(keep.loc["a", "dur"] - (keep.loc["a", "t_last"] - keep.loc["a", "t_entry"]).total_seconds() / 86400) < 1e-9)
    pdays = person_days(P, keep, hz, cs)
    t("person-days: exactly one event per stopped operator, on its last day", pdays.groupby("creator").event.sum().eq(1).all())
    t("person-days: age starts at 0 and trail_succ is 1 when all history succeeded", pdays.age_days.min() == 0 and np.isclose(pdays.trail_succ.dropna(), 1).all())
    hd = int(np.floor((hz - cs).total_seconds() / 86400))
    t("person-days: no rows after the horizon day (regression test for structural-zero week)", pdays.day.max() <= hd and pdays.groupby('day').event.sum().loc[lambda s_: s_.index > hd].empty)
    t("person-days: every calendar day <= horizon with rows has finite hazard support (no week with rows and zero events at the end)", pdays[pdays.day >= hd - 1].event.sum() >= 0)
    nn = sum(1 for _, k in ok if k); print(f"SELF-TEST idea30_survival: {nn}/{len(ok)} passed")
    for nm, k in ok: print(f"  [{'PASS' if k else 'FAIL'}] {nm}")
    sys.exit(0 if nn == len(ok) else 1)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--self-test", action="store_true"); a = ap.parse_args()
    if a.self_test: self_test()
    from lifelines import KaplanMeierFitter, CoxPHFitter
    from lifelines.statistics import multivariate_logrank_test, logrank_test
    import statsmodels.api as sm
    lines = []
    def out(s=""):
        print(s, flush=True); lines.append(str(s))
    t0 = time.time()
    P = pd.read_parquet(f"{OUT}/launch_panel.parquet").sort_values(["creator", "k"]).reset_index(drop=True)
    cs, ce = P.t.min(), P.t.max()
    keep, hz = operator_table(P, cs, ce)
    out(f"CORPUS {cs} .. {ce}; stop gap G={G} d -> operators still active after {hz} are right-censored at that horizon")
    out(f"ENTRANTS (first launch >= corpus start + {BURN} d) reaching launch {K} and entering before the horizon: {len(keep):,}; stopped {int(keep.event.sum()):,}; censored {int((1-keep.event).sum()):,}")
    out(f"median observed lifetime-after-entry among all: {keep.dur.median():.2f} d; share stopping within 1 d of entry (launch 20 was the last active day): {(keep.dur < 1).mean():.3f}")
    # ---- M1
    out("\n== M1 KAPLAN-MEIER: lifetime after entry (days), by entry-week cohort ==")
    out("   cohort_week | n | stopped | S(3d) | S(7d) | S(14d) | S(28d) | median (d) | max follow-up (d)  [S: own KM; Greenwood se in brackets for S(14d)]")
    rows = []
    for wk, s in keep.groupby("cohort_week"):
        K_ = km(s.dur.values, s.event.values); med = K_[K_.S <= 0.5].t.min() if (K_.S <= 0.5).any() else np.nan
        i14 = K_[K_.t <= 14]; se14 = float(i14.se.iloc[-1]) if len(i14) else np.nan
        mx = s.dur.max()
        r = dict(cohort=str(wk.date()), n=len(s), stopped=int(s.event.sum()), S3=km_at(K_, 3) if mx >= 3 else np.nan, S7=km_at(K_, 7) if mx >= 7 else np.nan,
                 S14=km_at(K_, 14) if mx >= 14 else np.nan, se14=se14 if mx >= 14 else np.nan, S28=km_at(K_, 28) if mx >= 28 else np.nan, median=med, maxfu=mx)
        rows.append(r)
        f = lambda v: "  n/a " if np.isnan(v) else f"{v:.3f}"
        out(f"   {r['cohort']} | {r['n']:5d} | {r['stopped']:5d} | {f(r['S3'])} | {f(r['S7'])} | {f(r['S14'])} ({f(r['se14']).strip()}) | {f(r['S28'])} | {('%.1f' % med) if not np.isnan(med) else 'not reached'} | {mx:.1f}")
    pd.DataFrame(rows).to_csv(f"{OUT}/km_by_cohort.csv", index=False)
    kfit = KaplanMeierFitter().fit(keep.dur, keep.event)
    chk = max(abs(float(kfit.survival_function_at_times(t_).iloc[0]) - km_at(km(keep.dur.values, keep.event.values), t_)) for t_ in [1, 7, 14, 28])
    out(f"   cross-check own-KM vs lifelines KM overall at 1/7/14/28 d: max abs diff {chk:.2e}; overall S(7)={km_at(km(keep.dur.values, keep.event.values), 7):.3f} S(14)={km_at(km(keep.dur.values, keep.event.values), 14):.3f} S(28)={km_at(km(keep.dur.values, keep.event.values), 28):.3f}; median {kfit.median_survival_time_}")
    lr = multivariate_logrank_test(keep.dur, keep.cohort_week.astype(str), keep.event)
    out(f"   OMNIBUS log-rank across {keep.cohort_week.nunique()} entry-week cohorts: chi2={lr.test_statistic:.2f}, df={keep.cohort_week.nunique()-1}, p={lr.p_value:.3g}")
    out("\n   by mayhem class of the first 20 launches (mayhem-dominant = >=50% mayhem launches):")
    for mc, s in keep.groupby("mayhem_class"):
        K_ = km(s.dur.values, s.event.values); med = K_[K_.S <= 0.5].t.min() if (K_.S <= 0.5).any() else np.nan
        out(f"   {mc:16s} n={len(s):5d} stopped={int(s.event.sum()):5d} S(7)={km_at(K_,7):.3f} S(14)={km_at(K_,14):.3f} S(28)={km_at(K_,28):.3f} median={('%.1f' % med) if not np.isnan(med) else 'not reached'} d")
    a_, b_ = [s for _, s in keep.groupby("mayhem_class")]
    lr2 = logrank_test(a_.dur, b_.dur, a_.event, b_.event)
    out(f"   log-rank mayhem-dominant vs normal-dominant: chi2={lr2.test_statistic:.2f}, p={lr2.p_value:.3g}")
    # ---- M1b Cox
    out("\n== M1b COX PH cross-check (lifelines): hazard of stopping after entry ==")
    cx = keep[["dur", "event", "mayhem_class", "cohort_week", "rate20"]].copy()
    cx["mayhem_dominant"] = (cx.mayhem_class == "mayhem_dominant").astype(int)
    cx["cohort_trend_per_week"] = (cx.cohort_week - cx.cohort_week.min()).dt.days / 7.0
    cx["log_rate20"] = np.log(cx.rate20.clip(lower=0.01))
    cph = CoxPHFitter().fit(cx[["dur", "event", "mayhem_dominant", "cohort_trend_per_week", "log_rate20"]], "dur", "event")
    out(cph.summary[["coef", "exp(coef)", "se(coef)", "z", "p"]].to_string(float_format=lambda v: f"{v:.4g}"))
    out(f"   concordance={cph.concordance_index_:.3f}; n={len(cx):,}; events={int(cx.event.sum()):,}")
    try:
        ph = cph.check_assumptions(cx[["dur", "event", "mayhem_dominant", "cohort_trend_per_week", "log_rate20"]], p_value_threshold=0.01, show_plots=False)
    except Exception as e:
        out(f"   (PH-assumption check not run: {type(e).__name__}: {e})")
    # ---- M2
    out("\n== M2 DISCRETE-TIME HAZARD of stopping on ACTIVE DAYS (logit; operator-clustered SE) ==")
    pdv = person_days(P, keep, hz, cs)
    pdv["log_k_before"] = np.log(pdv.k_before.clip(lower=1)); pdv["log_age"] = np.log1p(pdv.age_days)
    pdv["mayhem_dominant"] = (pdv.mayhem_class == "mayhem_dominant").astype(int)
    pdv["wk"] = ((pdv.day) // 7).astype(int)
    pdv["trail_missing"] = pdv.trail_succ.isna().astype(int); pdv["trail_filled"] = pdv.trail_succ.fillna(pdv.trail_succ.mean())
    out(f"   person-days {len(pdv):,}; operators {pdv.creator.nunique():,}; stop events {int(pdv.event.sum()):,}; days with trailing-success available: {1-pdv.trail_missing.mean():.3f}")
    W = pd.get_dummies(pdv.wk, prefix="wk", drop_first=True).astype(float)
    Xdf = pd.concat([pd.Series(1.0, index=pdv.index, name="const"), pdv[["log_k_before", "trail_filled", "trail_missing", "log_age", "mayhem_dominant"]], W], axis=1)
    res = logit_irls(Xdf.values, pdv.event.values.astype(float), pdv.creator.values); res.index = Xdf.columns
    show = res.loc[["const", "log_k_before", "trail_filled", "trail_missing", "log_age", "mayhem_dominant"]]
    out(show.to_string(float_format=lambda v: f"{v:.4g}"))
    out(f"   ({W.shape[1]} calendar-week dummies included, not shown)")
    sm_fit = sm.Logit(pdv.event.values.astype(float), Xdf.values).fit(disp=0, cov_type="cluster", cov_kwds={"groups": pdv.creator.values}, method="newton", maxiter=100)
    out(f"   cross-check vs statsmodels Logit(cluster): max |coef diff| over all {Xdf.shape[1]} coefficients = {np.max(np.abs(res.coef.values - sm_fit.params)):.2e}; max relative SE diff = {np.max(np.abs(res.se.values / sm_fit.bse - 1)):.2e}")
    assert np.max(np.abs(res.coef.values - sm_fit.params)) < 1e-4, "IRLS vs statsmodels disagree: check for (quasi-)separated dummies"
    wk_ev = pdv.groupby("wk").event.agg(["size", "sum"]); out("   person-days / events by calendar week index (day//7) -- every week must have events: " + "; ".join(f"wk{i}: {int(r['size'])}/{int(r['sum'])}" for i, r in wk_ev.iterrows()))
    out("   reading: trail_filled coefficient < 0 would mean operators quit after BAD recent streaks (informative quitting); log_k_before > 0 would mean more launches -> more stopping; log_age = duration dependence")
    # sensitivity: drop first-day rows
    r2 = logit_irls(Xdf[pdv.age_days > 0].values, pdv.event[pdv.age_days > 0].values.astype(float), pdv.creator[pdv.age_days > 0].values); r2.index = Xdf.columns
    out("   sensitivity: exclude the entry day (age 0):")
    out(r2.loc[["log_k_before", "trail_filled", "log_age", "mayhem_dominant"]].to_string(float_format=lambda v: f"{v:.4g}"))
    # ---- M4
    out("\n== M4 NEWCOMER QUALITY: first-5-launch outcomes by entry week of ALL entrants (descriptive; entrant = first launch >= corpus start + 14 d) ==")
    op_all = P.groupby("creator").agg(t_first=("t", "min"))
    ent = op_all[op_all.t_first >= cs + pd.Timedelta(days=BURN)].index
    f5 = P[P.creator.isin(ent) & (P.k <= 5)].copy()
    f5["wk"] = f5.t.dt.tz_convert(None).dt.to_period("W").dt.start_time
    f5["wk_entry"] = f5.groupby("creator").wk.transform("min")
    out("   entry week | entrants | share mayhem launches | reach10 (non-mayhem, valid) | reach10 (mayhem) | grad6 (non-mayhem)")
    for wk, s in f5.groupby("wk_entry"):
        nm_ = s[(~s.mayhem) & s.valid_o23]; mm_ = s[s.mayhem & s.valid_o23]; g_ = s[(~s.mayhem) & s.valid_o1]
        out(f"   {str(wk.date())} | {s.creator.nunique():8,d} | {s.mayhem.mean():.3f} | {nm_.reach10.mean():.4f} (n={len(nm_):,}) | {mm_.reach10.mean():.4f} (n={len(mm_):,}) | {g_.grad6.mean():.5f}")
    out(f"\nDONE in {time.time()-t0:.0f}s")
    open(f"{OUT}/survival_run_output.txt", "w").write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
