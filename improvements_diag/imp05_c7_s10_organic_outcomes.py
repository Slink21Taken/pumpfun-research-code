#!/usr/bin/env python3
"""
imp05_c7_s10_organic_outcomes.py -- improvements.md C7 (operator-made 'success'), S10 (#30 unit / entry-at-20 / wallet rotation), X8/X16/X17/X18 side effects.
READ-ONLY, light (pandas on a 2.2M-row panel). Needs out/improvements/launch_outcomes_alt.parquet (imp05a). Output: out/improvements/imp05_c7_s10_organic_outcomes.txt
 A. composition of 'success': non-mayhem graduation by time-to-graduation; reach10 by who made the buys
 B. the pre-registered idea30 primary fit (TWFE, entry K=20, G=7, J=10) re-run with market-response outcomes, next to the original outcomes
 C. S10: outcome profile by launch index 1..20 (before the analysed range) and within-operator profile of operators that reach >= 40
 D. S10: wallet-rotation test -- does a stopped operator's metadata host reappear on a NEW creator wallet within 24 h (vs a time-shifted null)?
"""
import sys, time, glob
sys.path.insert(0, "."); sys.path.insert(0, "./improvements_diag")
import numpy as np, pandas as pd, duckdb
import imp_common as C
import idea30_fit as F30, idea30_lib as L30

t = C.Tee("imp05_c7_s10_organic_outcomes")
P = pd.read_parquet(f"{C.PROJECT}/out/idea30/launch_panel.parquet")
A = pd.read_parquet(f"{C.OUT}/launch_outcomes_alt.parquet")
P = P.merge(A, on="mint", how="left")
for c in ["n_nc_buyers", "n_ind_buyers", "n_buys", "n_buys_nc", "n_buys_ind", "share_zero", "max_cbp", "agent_rows", "n_rows"]:
    P[c] = P[c].fillna(0)
t.p(f"panel {len(P):,} launches; with alt outcomes merged {int((P.n_rows > 0).sum()):,} have >=1 trade in their 6 h window")
P["dtg"] = (P.grad_time - P.t).dt.total_seconds()
g = P.grad6 == 1
P["inst1"] = (g & (P.dtg <= 1)).astype(int); P["inst60"] = (g & (P.dtg <= 60)).astype(int)
P["org_any"] = (g & (P.dtg > 60)).astype(int); P["org5"] = (g & (P.dtg > 60) & (P.n_ind_buyers >= 5)).astype(int)
P["reach10_ind"] = (P.n_ind_buyers >= 10).astype(int)
P["y_fee"] = np.log1p(100.0 * P.fee6_sol)
P["valid_o2n"] = P.valid_o23 & P.max_cbp.isin([0, 30]) & (P.share_zero == 0)
P["valid_o1_org"] = P.valid_o1
P = P.sort_values(["creator", "k"]).reset_index(drop=True)
cs, ce = P.t.min(), P.t.max()

# ---------------------------------------------------------------- A
t.p("\n" + "=" * 100 + "\nA. WHAT 'SUCCESS' IS MADE OF\n" + "=" * 100)
v = P[P.valid_o1]
rows = []
for name, s in [("non-mayhem", v[~v.mayhem]), ("mayhem", v[v.mayhem])]:
    gg = s[s.grad6 == 1]
    rows.append({"stratum": name, "launches": len(s), "grad6_rate": round(s.grad6.mean(), 5), "graduates": len(gg),
                 "share_within_1s": round((gg.dtg <= 1).mean(), 4), "share_within_60s": round((gg.dtg <= 60).mean(), 4), "share_gt60s": round((gg.dtg > 60).mean(), 4),
                 "organic5_of_graduates": round(((gg.dtg > 60) & (gg.n_ind_buyers >= 5)).mean(), 4), "grad_with_<=1_independent_buyer": round((gg.n_ind_buyers <= 1).mean(), 4),
                 "grad6_rate_if_organic5": round(s.org5.mean(), 5)})
t.df(pd.DataFrame(rows).set_index("stratum").T.reset_index().rename(columns={"index": "metric"}))
v3 = P[P.valid_o23]
rows = []
for name, s in [("non-mayhem", v3[~v3.mayhem]), ("mayhem", v3[v3.mayhem])]:
    r10 = s[s.reach10 == 1]
    rows.append({"stratum": name, "launches": len(s), "reach10_rate": round(s.reach10.mean(), 4), "reach10_ind_rate": round(s.reach10_ind.mean(), 4),
                 "of_reach10_<10_independent_buyers": round((r10.n_ind_buyers < 10).mean(), 4), "of_reach10_<=3_independent_buyers": round((r10.n_ind_buyers <= 3).mean(), 4),
                 "median_buys_among_reach10": r10.n_buys.median(), "median_ind_buyers_among_reach10": r10.n_ind_buyers.median(),
                 "agent_rows_share_of_reach10_launches": round((r10.agent_rows / r10.n_rows.clip(lower=1)).mean(), 4)})
t.df(pd.DataFrame(rows).set_index("stratum").T.reset_index().rename(columns={"index": "metric"}))
t.p("\ngraduation timing x mayhem x k-bin (valid_o1 launches, non-mayhem only): share of graduates that are instant (<=60 s) by operator launch index")
nm = v[~v.mayhem].copy(); nm["kbin"] = pd.cut(nm.k, [0, 5, 10, 20, 40, 100, 1e9], labels=["1-5", "6-10", "11-20", "21-40", "41-100", ">100"])
tab = nm.groupby("kbin", observed=True).apply(lambda s: pd.Series({"launches": len(s), "grad6": s.grad6.mean(), "inst60": s.inst60.mean(), "org_any": s.org_any.mean(), "org5": s.org5.mean(),
                                                                  "inst_share_of_grads": s.inst60.sum() / max(s.grad6.sum(), 1)}), include_groups=False)
t.df(tab.reset_index())
w = P[P.valid_o23].copy(); w["day"] = w.t.dt.strftime("%m-%d")
t.p("\nsanity: creator-fee outcome O2 -- share of launches with a non-default creator fee or a zero-reserve (non-SOL) window:")
t.p(f"  non-default fee (max_cbp not in {{0,30}}): {(~P[P.valid_o23].max_cbp.isin([0, 30])).mean():.3%}; zero-reserve window share>0: {(P[P.valid_o23].share_zero > 0).mean():.3%}; both removed -> valid_o2n launches {int(P.valid_o2n.sum()):,} of {int(P.valid_o23.sum()):,}")

# ---------------------------------------------------------------- B
t.p("\n" + "=" * 100 + "\nB. idea30 PRIMARY FIT re-run: TWFE(operator FE + calendar-day FE), x=log(k/20), entry K=20, G=7, J=10, burn-in 14 d; operator-clustered SEs\n" + "=" * 100)
d, keep = F30.build_sample(P, 7, 10, 20, 14, cs, ce)
t.p(f"analysis set: {len(keep):,} operators; analysis launches {len(d):,} (original log: 5,634 operators; 367,347 launches)")
OUTS = [("O1_grad6 (original)", "grad6", "valid_o1"), ("O1a instant_grad<=60s", "inst60", "valid_o1"), ("O1b organic_grad (>60s & >=5 independent buyers)", "org5", "valid_o1"),
        ("O1c graduated >60 s (any)", "org_any", "valid_o1"), ("O3_reach10 (original: >=10 buys, any wallet)", "reach10", "valid_o23"),
        ("O3b reach10_ind (>=10 independent non-creator buyers)", "reach10_ind", "valid_o23"), ("O2_log1p100fee6 (original)", "y_fee", "valid_o23"),
        ("O2n log1p100fee6, default-fee & SOL-quoted launches only", "y_fee", "valid_o2n")]
rows = []
for name, y, vc in OUTS:
    for mh in (False, True):
        s = d[(d.mayhem == mh) & d[vc]]
        r = L30.twfe(s[y].values, s[["x"]].values, s.creator.values, s.day.values, names=["log_k"]).iloc[0]
        rows.append(dict(outcome=name, stratum="mayhem" if mh else "non_mayhem", coef=r.coef, se=r.se, t=r.t, p=r.p, n=len(s), n_ops=s.creator.nunique(), mean_y=s[y].mean(),
                         effect_20_to_200=r.coef * np.log(10), rel_effect_pct=100 * r.coef * np.log(10) / s[y].mean() if s[y].mean() else np.nan))
R = pd.DataFrame(rows); R["q_BH"] = F30.bh(R.p.values)
t.df(R, 40)
t.p("\nreference (stored fit_primary.csv): O1 non-mayhem coef -0.00019131 se 0.00024501; O3 non-mayhem 0.0017127 se 0.0048559; O2 non-mayhem -0.014455 -> compare the '(original)' rows above (they must reproduce).")
ref = pd.read_csv(f"{C.PROJECT}/out/idea30/fit_primary.csv")
o1 = R[(R.outcome == "O1_grad6 (original)") & (R.stratum == "non_mayhem")].coef.iloc[0]
t.p(f"  reproduction check: O1 non-mayhem coef {o1:+.8f} vs stored {ref[(ref.outcome == 'O1_grad6') & (ref.stratum == 'non_mayhem')].coef.iloc[0]:+.8f}")
alt_sig = R[(R.q_BH < 0.05) & ~R.outcome.str.contains("original")]
t.p(f"  alternative outcomes with BH q < 0.05 across these {len(R)} tests: {len(alt_sig)}" + ("" if alt_sig.empty else "\n" + alt_sig[["outcome", "stratum", "coef", "p", "q_BH"]].to_string(index=False)))

# ---------------------------------------------------------------- C
t.p("\n" + "=" * 100 + "\nC. S10: the biggest change happens BEFORE launch 20 (outside the analysed range)\n" + "=" * 100)
opn = P.groupby("creator").agg(n_total=("k", "max"), t_first=("t", "min"))
ent = opn[opn.t_first >= cs + pd.Timedelta(days=14)]
Pe = P[P.creator.isin(ent.index) & ~P.mayhem & P.valid_o1].copy()
Pe["kbin"] = pd.cut(Pe.k, [0, 1, 3, 5, 10, 20, 40, 100, 1e9], labels=["1", "2-3", "4-5", "6-10", "11-20", "21-40", "41-100", ">100"])
t.p(f"entrants (first launch after the 14-day burn-in): {len(ent):,} operators; non-mayhem valid launches {len(Pe):,}")
tab = Pe.groupby("kbin", observed=True).apply(lambda s: pd.Series({"launches": len(s), "operators": s.creator.nunique(), "grad6_pct": 100 * s.grad6.mean(), "inst60_pct": 100 * s.inst60.mean(),
                                                                 "org5_pct": 100 * s.org5.mean(), "reach10_pct": 100 * s.reach10.mean(), "reach10_ind_pct": 100 * s.reach10_ind.mean()}), include_groups=False)
t.df(tab.reset_index())
first5 = Pe[Pe.k <= 5].grad6.mean(); after20 = Pe[Pe.k > 20].grad6.mean()
t.p(f"  grad6: launches 1-5 {100 * first5:.2f}% vs launches > 20 {100 * after20:.2f}%  -> ratio {first5 / after20:.1f}x  (log M4: 4.1-6.6% vs 0.25%, ~20x)")
t.p("  same ratio for the MARKET-RESPONSE outcome (organic grad >60 s with >=5 independent buyers): launches 1-5 {:.3f}% vs > 20 {:.3f}%".format(100 * Pe[Pe.k <= 5].org5.mean(), 100 * Pe[Pe.k > 20].org5.mean()))
t.p("  independent-buyer reach (>=10 independent buyers): launches 1-5 {:.2f}% vs > 20 {:.2f}%".format(100 * Pe[Pe.k <= 5].reach10_ind.mean(), 100 * Pe[Pe.k > 20].reach10_ind.mean()))
# within-operator profile for operators that reach >= 40 launches (removes survivor composition)
big = ent[ent.n_total >= 40].index
Pb = Pe[Pe.creator.isin(big)].copy(); Pb["kb"] = pd.cut(Pb.k, [0, 10, 20, 40, 1e9], labels=["1-10", "11-20", "21-40", ">40"])
t.p(f"\nwithin-operator profile, operators reaching >= 40 launches ({len(big):,} operators): same operators across stages")
tab = Pb.groupby("kb", observed=True).apply(lambda s: pd.Series({"launches": len(s), "grad6_pct": 100 * s.grad6.mean(), "inst60_pct": 100 * s.inst60.mean(), "org5_pct": 100 * s.org5.mean(), "reach10_ind_pct": 100 * s.reach10_ind.mean()}), include_groups=False)
t.df(tab.reset_index())
s_ = Pb[Pb.k <= 20]; r_ = L30.twfe(s_.grad6.values, np.log(s_[["k"]].values), s_.creator.values, ((s_.t - cs).dt.days).values, names=["log_k"]).iloc[0]
t.p(f"  TWFE on launches 1-20 of the >=40-launch operators (operator + day FE): grad6 coef on log(k) = {r_.coef:+.5f} (se {r_.se:.5f}, t {r_.t:+.2f}, n {int(r_.n):,}, {int(r_.n_clusters)} operators); mean grad6 {s_.grad6.mean():.4f}")

# ---------------------------------------------------------------- D
t.p("\n" + "=" * 100 + "\nD. S10: is a 'stop' just wallet rotation?  host-based test\n" + "=" * 100)
con = C.connect(mem="3GB", threads=3)
crf = C.files("create", "ALL")
H = con.execute(f"""SELECT creator, min(block_time) first_t, max(block_time) last_t, count(DISTINCT mint) n,
    mode(regexp_extract(uri, '^[a-z]+://([^/:]+)', 1)) host FROM read_parquet({crf!r}) GROUP BY creator""").fetchdf()
H = H[H.host.notna() & (H.host != "")]
hc = H.groupby("host").creator.nunique().rename("n_creators_on_host")
H = H.join(hc, on="host")
t.p(f"creators with a dominant metadata host: {len(H):,}; hosts {H.host.nunique():,}")
G = 7
stopped = H[(H.n >= 20) & (cs + pd.Timedelta(days=14) <= H.first_t) & ((ce - H.last_t) >= pd.Timedelta(days=G))]
t.p(f"stopped entrant operators (>=20 launches, first launch after burn-in, last launch >= {G} d before corpus end): {len(stopped):,}")
Hs = H.sort_values("first_t")
def rate(shift_days, max_creators_on_host):
    hits = 0; tested = 0
    by_host = {h: g_.first_t.values for h, g_ in Hs.groupby("host")}
    for _, r in stopped.iterrows():
        if r.n_creators_on_host > max_creators_on_host: continue
        tested += 1
        lo = np.datetime64((r.last_t + pd.Timedelta(days=shift_days)).tz_convert("UTC").tz_localize(None)); hi = lo + np.timedelta64(24, "h")
        ft = by_host[r.host]
        # other creators whose FIRST launch falls in (lo, hi]
        n_other = int(((ft > lo) & (ft <= hi)).sum())
        if n_other > 0: hits += 1
    return hits, tested
rows = []
for mx in (20, 100, 1000):
    h0, n0 = rate(0, mx)
    nulls = []
    for sh in [-30, -21, -14, -10, -7, 7, 10, 14, 21, 30]:
        h, n = rate(sh, mx); nulls.append(h / max(n, 1))
    rows.append({"host_used_by_<=_creators": mx, "stopped_ops_tested": n0, "rotation_candidates_within_24h": h0, "rate": round(h0 / max(n0, 1), 4), "time_shifted_null_mean": round(float(np.mean(nulls)), 4), "null_max": round(float(np.max(nulls)), 4)})
t.df(pd.DataFrame(rows))
t.p("  (a 'candidate' = another creator wallet on the same dominant metadata host makes its FIRST-ever launch within 24 h after the stopped operator's last launch; the null shifts the window by +-7..30 days)")

nm_ = R[(R.stratum == "non_mayhem")]
t.verdict("C7/S10", "SEE TABLES", "alternative outcomes: " + "; ".join(f"{r.outcome.split(' ')[0]} coef {r.coef:+.5f} (p={r.p:.2f})" for r in nm_.itertuples()) +
          f"; launches 1-5 grad6 {100 * first5:.2f}% vs >20 {100 * after20:.2f}%")
t.close()
