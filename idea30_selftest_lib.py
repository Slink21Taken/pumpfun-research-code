import sys; sys.path.insert(0, '.')
import numpy as np, pandas as pd
import idea30_lib as L
import statsmodels.api as sm
ok=[]; t=lambda n,c: ok.append((n,bool(c)))
rng=np.random.default_rng(7)
# unbalanced panel with known slope; compare twfe against statsmodels OLS with explicit dummies
n_op, n_day = 60, 12
rows=[]
for i in range(n_op):
    days=rng.choice(n_day, size=rng.integers(5,12), replace=False)
    a=rng.normal()
    for dday in days: rows.append((i,dday,rng.normal()))
d=pd.DataFrame(rows,columns=['op','day','x']); 
d['y']=2.0*d.x + np.random.default_rng(1).normal(size=len(d)) + d.op*0.3 + d.day*0.5
r=L.twfe(d.y.values,d[['x']].values,d.op.values,d.day.values,names=['x']).iloc[0]
X=pd.get_dummies(d[['op','day']].astype(str)).astype(float); X['x']=d.x.values; X=X.drop(columns=[X.columns[0]])  # drop one op dummy (collinearity w/ day dummies handled by pinv)
m=sm.OLS(d.y.values, sm.add_constant(X)).fit()
t("twfe slope == statsmodels OLS with full dummies (1e-6)", abs(r.coef - m.params['x'])<1e-6)
mc=sm.OLS(d.y.values, sm.add_constant(X)).fit(cov_type='cluster', cov_kwds={'groups':d.op.values})
t("twfe cluster SE within 15% of statsmodels cluster SE", abs(r.se/mc.bse['x']-1)<0.15)
t("twfe recovers true slope 2.0 within 3 SE", abs(r.coef-2.0)<3*r.se)
# demeaning idempotent
Z=L.demean_groups(np.column_stack([d.y.values,d.x.values]),[L._group_codes(d.op),L._group_codes(d.day)])
Z2=L.demean_groups(Z,[L._group_codes(d.op),L._group_codes(d.day)])
t("demeaning is idempotent", np.max(np.abs(Z-Z2))<1e-7)
# simulator determinism and truth plumbing
s1=L.simulate(np.random.default_rng(3), n_ops=200); s2=L.simulate(np.random.default_rng(3), n_ops=200)
t("simulate deterministic given seed", s1.equals(s2) and len(s1)>1000)
sA=L.simulate(np.random.default_rng(4), n_ops=300, b=0.05); a=L.analysis_sample(sA)
t("analysis_sample: only k>20 and operators with >=20 launches", (a.k>20).all() and (a.n_launch>=20).all() and a.x.min()>0)
tr=L.analysis_sample(sA,trim=5)
t("trim removes only stopped operators' last launches", len(tr)<len(a) and (tr[tr.stopped].k<=tr[tr.stopped].n_launch-5).all())
n=sum(1 for _,k in ok if k); print(f"SELF-TEST idea30_lib: {n}/{len(ok)} passed")
for nm,k in ok: print(f"  [{'PASS' if k else 'FAIL'}] {nm}")
sys.exit(0 if n==len(ok) else 1)
