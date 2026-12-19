#!/usr/bin/env python3
"""
imp27_x18_o2_and_31v_clean.py -- improvements.md X18 (custom fees and curves confound #30's O2 and #31v's reserve controls), full re-run.
imp05 re-ran only ONE O2 variant (default-fee & SOL-quoted launches).  This run:
 PART A  (#30 O2, the pre-registered TWFE: operator FE + day FE, x = log(k/20), entry K=20, G=7, J=10, burn-in 14 d, operator-clustered SEs; non-mayhem and mayhem):
   A0 original O2 = log1p(100 x creator-fee SOL in 6 h)               [must reproduce the stored fit]
   A1 default-fee & SOL-quoted launches only                           [imp05's variant]
   A2 FEE-RATE-NORMALISED: log1p(100 x fee6_sol x 30 / max_cbp)         (revenue as if every launch charged the default 30 bps; launches with cbp = 0 dropped) -> removes the mechanical rate effect but keeps volume
   A3 drop every operator that ever launches with a non-default fee (adopters), then the original O2
   A4 original O2 + control 'operator has already launched a custom-fee mint' (adoption indicator, cumulative) in the TWFE
   A5 buy volume in 6 h (log1p(100 x buy_vol6_sol)) -- a fee-free volume outcome, as the unit-free alternative
 PART B  (#31v token-level comparison custom-fee vs default-fee launches, same sample/specs as idea31v_tokens.py, Tb / Tc / Td / standard-curve-only):
   B0 as published (re-run; must reproduce out/idea31v/tokens_results.csv)   B1 the same after removing launches with a zero-reserve (non-SOL-quoted) trade window  => are the reserve-bin controls unit controls?
Output: out/improvements/imp27_x18_o2_and_31v_clean.txt
"""
import sys, os, time
sys.path.insert(0, "."); sys.path.insert(0, "./improvements_diag")
import numpy as np, pandas as pd
import imp_common as C
import idea30_fit as F30, idea30_lib as L30
import idea31v_lib as L31
import idea31v_tokens as T31
from idea30_panel import window_flags

t = C.Tee("imp27_x18_o2_and_31v_clean")
os.chdir(C.PROJECT)
P = pd.read_parquet("out/idea30/launch_panel.parquet"); A = pd.read_parquet(f"{C.OUT}/launch_outcomes_alt.parquet")
P = P.merge(A, on="mint", how="left")
for c in ["share_zero", "max_cbp", "agent_rows", "n_rows"]: P[c] = P[c].fillna(0)
P["y_fee"] = np.log1p(100.0 * P.fee6_sol)
P["valid_o2n"] = P.valid_o23 & P.max_cbp.isin([0, 30]) & (P.share_zero == 0)
P["y_fee_norm"] = np.where(P.max_cbp > 0, np.log1p(100.0 * P.fee6_sol * 30.0 / P.max_cbp.clip(lower=1)), np.nan)
P["valid_norm"] = P.valid_o23 & (P.max_cbp > 0) & (P.share_zero == 0) & P.y_fee_norm.notna()
P["y_vol"] = np.log1p(100.0 * P.buy_vol6_sol)
P["custom_launch"] = (~P.max_cbp.isin([0, 30])) & (P.max_cbp > 0)
P = P.sort_values(["creator", "k"]).reset_index(drop=True)
P["adopted_before"] = P.groupby("creator").custom_launch.transform(lambda s: s.cumsum().shift(1).fillna(0) > 0).astype(float)
adopters = set(P[P.custom_launch].creator)
P["adopter"] = P.creator.isin(adopters)
P["valid_o2_nonadopter"] = P.valid_o23 & ~P.adopter
cs, ce = P.t.min(), P.t.max()
t.p(f"panel {len(P):,} launches; launches with a custom creator fee {int(P.custom_launch.sum()):,} ({P.custom_launch.mean():.2%}); operators that ever launch with a custom fee {len(adopters):,} of {P.creator.nunique():,}")
d, keep = F30.build_sample(P, 7, 10, 20, 14, cs, ce)
t.p(f"analysis set: {len(keep):,} operators; analysis launches {len(d):,}; adopters among analysed operators {d[d.adopter].creator.nunique():,}")
t.p("\n" + "=" * 100 + "\nPART A. #30 O2 under six treatments of the fee-rate / unit confound (TWFE coefficient on log(k/20); effect = coef x ln 10, relative to the mean outcome)\n" + "=" * 100)
SPEC = [("A0 original O2", "y_fee", "valid_o23", False), ("A1 default-fee & SOL-quoted only", "y_fee", "valid_o2n", False), ("A2 fee-rate-normalised (as if 30 bps), SOL-quoted", "y_fee_norm", "valid_norm", False),
        ("A3 non-adopter operators only", "y_fee", "valid_o2_nonadopter", False), ("A4 original + adoption control", "y_fee", "valid_o23", True), ("A5 buy volume (fee-free outcome)", "y_vol", "valid_o23", False)]
rows = []
for name, y, vc, ctrl in SPEC:
    for mh in (False, True):
        s = d[(d.mayhem == mh) & d[vc]]
        if len(s) < 1000: continue
        X = s[["x", "adopted_before"]].values if ctrl else s[["x"]].values; nm = ["log_k", "adopted"] if ctrl else ["log_k"]
        r = L30.twfe(s[y].values, X, s.creator.values, s.day.values, names=nm).iloc[0]
        rows.append(dict(spec=name, stratum="mayhem" if mh else "non_mayhem", coef=r.coef, se=r.se, t=r.t, p=r.p, n=len(s), n_ops=s.creator.nunique(), mean_y=s[y].mean(), effect_20_to_200=r.coef * np.log(10), rel_effect_pct=100 * r.coef * np.log(10) / s[y].mean() if s[y].mean() else np.nan))
R = pd.DataFrame(rows); R["q_BH"] = F30.bh(R.p.values); t.df(R, 30)
ref = pd.read_csv("out/idea30/fit_primary.csv")
for o_, nm_ in (("O2_log1p100fee6", "non_mayhem"), ("O2_log1p100fee6", "mayhem")):
    rr = ref[(ref.outcome == o_) & (ref.stratum == nm_)]
    if len(rr): t.p(f"  reproduction: stored O2 {nm_} coef {rr.coef.iloc[0]:+.6f} (se {rr.se.iloc[0]:.6f}) vs A0 {R[(R.spec == 'A0 original O2') & (R.stratum == nm_)].coef.iloc[0]:+.6f}")
nm0 = R[(R.stratum == "non_mayhem")].set_index("spec")
t.p("  non-mayhem: " + "; ".join(f"{k.split(' ')[0]} {v.coef:+.4f} (p={v.p:.3f})" for k, v in nm0.iterrows()))

t.p("\n" + "=" * 100 + "\nPART B. #31v token-level custom vs default fee: published specification vs the same after removing zero-reserve (non-SOL-quoted) launches\n" + "=" * 100)
M = pd.read_parquet("out/idea31v/mint_fee.parquet")
Pm = pd.read_parquet("out/idea30/launch_panel.parquet", columns=["mint", "t", "valid_launch", "valid_o1", "valid_o23", "reach10", "n_buys6", "grad_time"])
mk = pd.read_parquet("out/regime_scan_full/masks.parquet"); mk.index = pd.DatetimeIndex(mk.index).tz_convert("UTC"); grid0 = mk.index[0]
cum = {c: np.concatenate([[0], np.cumsum(mk[c].values.astype(int))]) for c in ["create", "graduate"]}
S = M[(~M.mayhem) & M.cfb.notna() & (M.t_create >= T31.T0) & (M.t_create <= T31.T1)].merge(Pm[["mint", "valid_launch", "valid_o23", "reach10", "n_buys6"]], on="mint", how="left")
S = S[S.cfb.isin([30]) | ~S.cfb.isin([0, 30])].copy(); S["custom"] = (S.cfb != 30).astype(float); S["cfb"] = S.cfb.astype(float)
h = np.floor((S.t_create - grid0).dt.total_seconds().values / 3600).astype(int); gmax = M.grad_time.max()
S["valid_g24"] = window_flags(h, cum["create"], 0) & window_flags(h, cum["graduate"], 24) & (S.t_create + pd.Timedelta(hours=24) <= gmax)
S["grad24"] = (S.grad_time.notna() & (S.grad_time <= S.t_create + pd.Timedelta(hours=24))).astype(float)
con = C.connect(mem="8GB", threads=8); con.register("S", S[["mint", "t_create"]])
alltr = [f for f in C.files("trade", "ALL")]
nb = con.execute(f"""select s.mint, count(distinct t.trade_user) n_buyers6 from read_parquet({alltr!r}) t join S s on t.mint = s.mint
    where t.is_buy and t.block_time >= TIMESTAMPTZ '{T31.T0}' - interval 1 minute and t.block_time >= s.t_create - interval 1 minute and t.block_time <= s.t_create + interval 6 hour group by s.mint""").df()
S = S.merge(nb, on="mint", how="left"); S["n_buyers6"] = S.n_buyers6.fillna(0); S["y1"] = S.reach10.astype(float); S["y2"] = S.grad24; S["y3"] = np.log1p(S.n_buyers6)
S["hour"] = np.floor((S.t_create - T31.T0).dt.total_seconds() / 3600).astype(int); S["rbin"] = T31.reserve_bin(S.v_sol0.values)
S = S.merge(A[["mint", "share_zero"]], on="mint", how="left"); S["share_zero"] = S.share_zero.fillna(0)
t.p(f"sample {len(S):,} (default {int((S.custom == 0).sum()):,}, custom {int(S.custom.sum()):,}); launches with a zero-reserve (non-SOL) window: {int((S.share_zero > 0).sum()):,} ({(S.share_zero > 0).mean():.2%}); among custom {(S[S.custom == 1].share_zero > 0).mean():.2%}, among default {(S[S.custom == 0].share_zero > 0).mean():.2%}")
ov = pd.crosstab(pd.Categorical([T31.BIN_NAMES[i] for i in S.rbin], T31.BIN_NAMES), np.where(S.share_zero > 0, "zero-reserve (non-SOL)", "SOL-quoted")); t.p("reserve bin x quote class (counts) -- are the 'unusual' bins the non-SOL curves?"); t.df(ov.reset_index())
def run(Ssub, label):
    res = []
    if Ssub.custom.sum() < 200 or (Ssub.custom == 0).sum() < 200:
        t.p(f"  [{label}] skipped: custom launches {int(Ssub.custom.sum())}, default launches {int((Ssub.custom == 0).sum())} (< 200 in a group) -- the design has no overlap"); return pd.DataFrame(columns=["sample", "outcome", "spec", "coef", "se", "p", "n", "mean_default"])
    for oname, y, v in [("Y1_reach10", "y1", "valid_o23"), ("Y2_grad24", "y2", "valid_g24"), ("Y3_log1p_buyers6", "y3", "valid_o23")]:
        s = Ssub[Ssub[v]]; yv, xv = s[y].values, s[["custom"]].values
        tb, _ = L31.fe_ols(yv, xv, [s.creator.values, s.hour.values], s.creator.values, ["custom"])
        D, dn = T31.bin_dummies(s.rbin.values); tc, _ = L31.fe_ols(yv, np.column_stack([xv, D]), [s.hour.values], s.creator.values, ["custom"] + dn)
        td_, _ = L31.fe_ols(yv, np.column_stack([xv, D]), [s.creator.values, s.hour.values], s.creator.values, ["custom"] + dn)
        ta, _ = L31.fe_ols(yv, xv, [s.hour.values], s.creator.values, ["custom"])
        for spec, tt in [("Ta_hourFE", ta), ("Tb_hour+creatorFE", tb), ("Tc_hourFE+reserveBins", tc), ("EXPL_Td_creatorFE+hourFE+reserveBins", td_)]:
            r = tt.loc["custom"]; res.append(dict(sample=label, outcome=oname, spec=spec, coef=r.coef, se=r.se, p=r.p, n=int(r.n), mean_default=float(s[s.custom == 0][y].mean())))
        ss = s[s.rbin == T31.STD]
        if ss.custom.sum() >= 20:
            tt, _ = L31.fe_ols(ss[y].values, ss[["custom"]].values, [ss.hour.values], ss.creator.values, ["custom"]); r = tt.loc["custom"]; res.append(dict(sample=label, outcome=oname, spec="SEC_standard_curve_only", coef=r.coef, se=r.se, p=r.p, n=int(r.n), mean_default=float(ss[ss.custom == 0][y].mean())))
    return pd.DataFrame(res)
B0 = run(S, "B0 as published")
B1 = run(S[S.share_zero == 0], "B1 SOL-quoted launches only (zero-reserve launches removed)")
B2 = run(S[S.share_zero > 0], "B2 NON-SOL-quoted (zero-reserve) launches only: custom vs default WITHIN the same quote class")
t.p(f"overlap: custom-fee launches that are SOL-quoted {int(((S.custom == 1) & (S.share_zero == 0)).sum())} of {int(S.custom.sum())}; default-fee launches that are non-SOL-quoted {int(((S.custom == 0) & (S.share_zero > 0)).sum()):,} of {int((S.custom == 0).sum()):,}")
Wc = B0.merge(B2, on=["outcome", "spec"], suffixes=("_B0", "_B2")); Wc["d_coef"] = Wc.coef_B2 - Wc.coef_B0
t.p("\nB0 (as published, pooled quote classes) vs B2 (within the non-SOL class):"); t.df(Wc[["outcome", "spec", "coef_B0", "se_B0", "p_B0", "n_B0", "coef_B2", "se_B2", "p_B2", "n_B2", "d_coef"]], 40)
W = Wc; flip = W[(np.sign(W.coef_B0) != np.sign(W.coef_B2)) | ((W.p_B0 < 0.05) != (W.p_B2 < 0.05))]
pub = pd.read_csv("out/idea31v/tokens_results.csv")
cmpr = pub.merge(B0, on=["outcome", "spec"], suffixes=("_stored", "_here")); t.p(f"\nreproduction of out/idea31v/tokens_results.csv: {len(cmpr)} matching rows; max |coef difference| = {np.abs(cmpr.coef_stored - cmpr.coef_here).max():.2e}")
pub_flip_note = ""
t.p(f"specifications whose sign or 5%-significance changes between the pooled sample and the within-non-SOL sample: {len(flip)} of {len(W)}")
if len(flip): t.df(flip[["outcome", "spec", "coef_B0", "p_B0", "coef_B2", "p_B2"]], 20)
a1 = nm0.loc["A1 default-fee & SOL-quoted only"]; a0 = nm0.loc["A0 original O2"]
t.verdict("X18", "SEE TABLES", f"O2 non-mayhem coef: original {a0.coef:+.4f} (p={a0.p:.2f}), default-fee SOL-only {a1.coef:+.4f} (p={a1.p:.3f}), fee-normalised {nm0.loc['A2 fee-rate-normalised (as if 30 bps), SOL-quoted'].coef:+.4f} (p={nm0.loc['A2 fee-rate-normalised (as if 30 bps), SOL-quoted'].p:.2f}); #31v: {100 * ((S.custom == 1) & (S.share_zero > 0)).sum() / S.custom.sum():.2f}% of custom-fee launches are non-SOL-quoted; specs changing sign/significance within the non-SOL class: {len(flip)} of {len(W)}")
t.close()
