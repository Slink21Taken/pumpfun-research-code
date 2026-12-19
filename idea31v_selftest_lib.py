import sys, os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd, statsmodels.api as sm
import idea31v_lib as L
ok = []; t = lambda n, c: ok.append((n, bool(c)))
rng = np.random.default_rng(11); n = 3000
cl = rng.integers(0, 150, n); hr = rng.integers(0, 20, n)
x = rng.normal(size=n) + 0.3 * (hr % 3); d = rng.normal(size=n)
y = 1.5 * x - 0.7 * d + 0.4 * hr + rng.normal(size=n) + 0.2 * rng.normal(size=150)[cl]
tab, V = L.fe_ols(y, np.column_stack([x, d]), [hr], cl, ["x", "d"])
Xd = pd.get_dummies(hr, prefix="h", drop_first=True).astype(float); Xd.insert(0, "x", x); Xd.insert(1, "d", d)
m = sm.OLS(y, sm.add_constant(Xd)).fit(cov_type="cluster", cov_kwds={"groups": cl})
t("coef equals statsmodels with explicit dummies (1e-8)", abs(tab.coef["x"] - m.params["x"]) < 1e-8 and abs(tab.coef["d"] - m.params["d"]) < 1e-8)
t("clustered SE within 3% of statsmodels", abs(tab.se["x"] / m.bse["x"] - 1) < 0.03 and abs(tab.se["d"] / m.bse["d"] - 1) < 0.03)
# two FE (creator nested in cluster + hour)
cr = rng.integers(0, 300, n); cl2 = cr
y2 = 2.0 * x + 0.5 * (cr % 7) + 0.3 * hr + rng.normal(size=n)
tab2, V2 = L.fe_ols(y2, x, [cr, hr], cl2, ["x"])
Xc = pd.concat([pd.get_dummies(cr, prefix="c", drop_first=True), pd.get_dummies(hr, prefix="h", drop_first=True)], axis=1).astype(float); Xc.insert(0, "x", x)
m2 = sm.OLS(y2, sm.add_constant(Xc)).fit()
t("two-way FE coef equals explicit-dummy OLS (1e-7)", abs(tab2.coef["x"] - m2.params["x"]) < 1e-7)
chi2, df, p = L.wald(tab.coef.values, V, [0, 1])
t("wald equals t^2 for one coefficient", abs(L.wald(tab.coef.values, V, [0])[0] - tab.t["x"] ** 2) < 1e-8)
t("wald rejects a true effect (p<1e-6) and accepts a null coefficient", p < 1e-6 and L.wald(np.array([0.0, 0.0]), V, [0, 1])[2] > 0.99)
nn = sum(1 for _, k in ok if k); print(f"SELF-TEST idea31v_lib: {nn}/{len(ok)} passed")
for nm, k in ok: print(f"  [{'PASS' if k else 'FAIL'}] {nm}")
sys.exit(0 if nn == len(ok) else 1)
