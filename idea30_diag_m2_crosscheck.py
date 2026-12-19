# diagnostic: why do IRLS and statsmodels disagree on M2? (run: python -I idea30_diag_m2_crosscheck.py)
import sys, os, numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import idea30_survival as S
import statsmodels.api as sm
P = pd.read_parquet("out/idea30/launch_panel.parquet").sort_values(["creator", "k"]).reset_index(drop=True)
cs, ce = P.t.min(), P.t.max()
keep, hz = S.operator_table(P, cs, ce)
pdv = S.person_days(P, keep, hz, cs)
pdv["log_k_before"] = np.log(pdv.k_before.clip(lower=1)); pdv["log_age"] = np.log1p(pdv.age_days)
pdv["mayhem_dominant"] = (pdv.mayhem_class == "mayhem_dominant").astype(int); pdv["wk"] = (pdv.day // 7).astype(int)
pdv["trail_missing"] = pdv.trail_succ.isna().astype(int); pdv["trail_filled"] = pdv.trail_succ.fillna(pdv.trail_succ.mean())
print("events / person-days by calendar week index (day//7):")
print(pdv.groupby("wk").agg(rows=("event", "size"), events=("event", "sum")).assign(rate=lambda d: d.events / d.rows).to_string())
W = pd.get_dummies(pdv.wk, prefix="wk", drop_first=True).astype(float)
X = pd.concat([pd.Series(1.0, index=pdv.index, name="const"), pdv[["log_k_before", "trail_filled", "trail_missing", "log_age", "mayhem_dominant"]], W], axis=1)
r = S.logit_irls(X.values, pdv.event.values.astype(float), pdv.creator.values); r.index = X.columns
m = sm.Logit(pdv.event.values.astype(float), X.values).fit(disp=0, cov_type="cluster", cov_kwds={"groups": pdv.creator.values}, method="newton", maxiter=200)
cmp = pd.DataFrame({"irls": r.coef, "statsmodels": m.params, "irls_se": r.se, "sm_se": m.bse}); cmp["diff"] = cmp.irls - cmp.statsmodels
print(cmp.to_string(float_format=lambda v: f"{v:.5g}"))
print("statsmodels converged:", m.mle_retvals.get("converged"), " iterations:", m.mle_retvals.get("iterations"))
# alternative: drop week dummies with 0 events
