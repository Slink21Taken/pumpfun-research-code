#!/usr/bin/env python3
"""idea31v_lib.py -- high-dimensional fixed-effects OLS with cluster-robust (CR1) covariance, used by idea31v_tokens.py / idea31v_event.py.
fe_ols(y, X, fe, cluster, names) -> (table, V): coef/se/t/p/CI and the full clustered covariance matrix (for joint Wald tests). Pure numpy/scipy (demeaning from idea30_lib)."""
import os, sys
import numpy as np, pandas as pd
from scipy import stats
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from idea30_lib import demean_groups, _group_codes


def fe_ols(y, X, fe, cluster, names=None):
    y = np.asarray(y, float); X = np.asarray(X, float)
    if X.ndim == 1: X = X[:, None]
    n, k = X.shape
    codes = [_group_codes(g) for g in fe]
    cl = _group_codes(cluster); G = cl.max() + 1
    Z = demean_groups(np.column_stack([y, X]), codes) if codes else np.column_stack([y, X - X.mean(0)])
    yt, Xt = Z[:, 0], Z[:, 1:]
    XtX = Xt.T @ Xt
    beta = np.linalg.solve(XtX, Xt.T @ yt); e = yt - Xt @ beta
    S = np.zeros((G, k)); np.add.at(S, cl, Xt * e[:, None])
    inv = np.linalg.inv(XtX)
    # absorbed parameters not nested in clusters count against the dof
    m = 0
    for c in codes:
        first_cluster = np.full(c.max() + 1, -1); first_cluster[c] = cl
        nested = np.all(first_cluster[c] == cl)
        m += 0 if nested else c.max()
    m += sum(0 for _ in codes)  # nested FE are absorbed by the cluster structure (CR1 convention of reghdfe)
    adj = (G / (G - 1.0)) * ((n - 1.0) / max(n - k - m, 1))
    V = adj * inv @ (S.T @ S) @ inv
    se = np.sqrt(np.diag(V)); t = beta / se
    p = 2 * stats.t.sf(np.abs(t), df=G - 1); crit = stats.t.ppf(0.975, G - 1)
    tab = pd.DataFrame({"coef": beta, "se": se, "t": t, "p": p, "ci_lo": beta - crit * se, "ci_hi": beta + crit * se}, index=names or [f"x{j}" for j in range(k)])
    tab["n"] = n; tab["n_clusters"] = G
    return tab, V


def wald(beta, V, idx):
    """Joint Wald test that beta[idx] = 0 using covariance V. Returns (chi2, df, p)."""
    b = np.asarray(beta)[idx]; Vi = V[np.ix_(idx, idx)]
    chi2 = float(b @ np.linalg.solve(Vi, b)); df = len(idx)
    return chi2, df, float(stats.chi2.sf(chi2, df))
