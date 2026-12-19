#!/usr/bin/env python3
"""t4_fe.py -- test of fe.py against statsmodels with explicit dummies."""
from nlib import *; import fe, statsmodels.api as sm
P = L.Log(f"{PROJ}/out/newideas4/t4_fe.txt"); r = np.random.default_rng(1); n = 3000; a, g, cl = r.integers(0, 12, n), r.integers(0, 9, n), r.integers(0, 60, n); x = r.normal(size=(n, 2)) + (a % 3)[:, None] * .3; u = r.normal(size=60)[cl] * .2
y = .5 * x[:, 0] - .2 * x[:, 1] + a * .1 + g * .05 + u + r.normal(size=n); yp = r.poisson(np.exp(.3 * x[:, 0] - .1 * x[:, 1] + a * .05 - g * .03 + u)); D = np.column_stack([x, pd.get_dummies(a).to_numpy(float), pd.get_dummies(g, drop_first=True).to_numpy(float)])
b, s, _ = fe.ols(y, x, [a, g], cl); m = sm.OLS(y, D).fit(cov_type="cluster", cov_kwds={"groups": cl}); P("OLS ", b, m.params[:2], s, m.bse[:2]); ok = np.allclose(b, m.params[:2], atol=1e-6) and np.allclose(s, m.bse[:2], rtol=.02)
b, s, _ = fe.ppml(yp, x, [a, g], cl); m = sm.GLM(yp, D, family=sm.families.Poisson()).fit(cov_type="cluster", cov_kwds={"groups": cl}); P("PPML", b, m.params[:2], s, m.bse[:2]); ok &= np.allclose(b, m.params[:2], atol=1e-5) and np.allclose(s, m.bse[:2], rtol=.02); P("TEST", "PASS" if ok else "FAIL")
