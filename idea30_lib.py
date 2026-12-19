#!/usr/bin/env python3
"""
idea30_lib.py -- estimators and synthetic generator for idea #30 (operator-level decay / survival).

twfe(): two-way fixed-effects (operator + calendar day) linear model via alternating-projection demeaning, operator-clustered robust SEs.
simulate(): synthetic operator panel with KNOWN truth: (b) decay in log launch index, (shock) calendar shock, (kappa) informative quitting after bad streaks,
            (c_age) decay in calendar age (a misattribution diagnostic). Used to test the estimator BEFORE it touches real data.
"""
import numpy as np
import pandas as pd
from scipy import stats


def _group_codes(x):
    _, inv = np.unique(np.asarray(x), return_inverse=True)
    return inv.astype(np.int64)


def demean_groups(M, groups, iters=500, tol=1e-9):
    """Alternating-projections residualization of the columns of M on several categorical FE (list of integer code arrays)."""
    X = np.array(M, dtype=float, copy=True)
    if X.ndim == 1:
        X = X[:, None]
    if len(groups) == 1:
        iters = 1
    cnts = [np.bincount(g) for g in groups]
    for it in range(iters):
        mx = 0.0
        for g, cnt in zip(groups, cnts):
            for j in range(X.shape[1]):
                m = np.bincount(g, weights=X[:, j], minlength=len(cnt)) / cnt
                d = m[g]
                X[:, j] -= d
                mx = max(mx, float(np.max(np.abs(d))))
        if mx < tol:
            break
    return X


def twfe(y, X, op, day, names=None):
    """y (n,), X (n,p) regressors, op & day arrays of group labels. Returns DataFrame(coef, se, t, p, ci_lo, ci_hi) with operator-clustered robust SEs."""
    y = np.asarray(y, float); X = np.asarray(X, float)
    if X.ndim == 1:
        X = X[:, None]
    o = _group_codes(op); d = _group_codes(day)
    Z = demean_groups(np.column_stack([y, X]), [o, d])
    yt, Xt = Z[:, 0], Z[:, 1:]
    XtX = Xt.T @ Xt
    beta = np.linalg.solve(XtX, Xt.T @ yt)
    e = yt - Xt @ beta
    G = o.max() + 1
    S = np.column_stack([np.bincount(o, weights=Xt[:, j] * e, minlength=G) for j in range(Xt.shape[1])])
    meat = S.T @ S
    inv = np.linalg.inv(XtX)
    n, k = len(y), X.shape[1]
    adj = (G / (G - 1.0)) * ((n - 1.0) / max(n - k - d.max() - 1, 1))
    V = adj * inv @ meat @ inv
    se = np.sqrt(np.diag(V))
    tval = beta / se
    p = 2 * stats.t.sf(np.abs(tval), df=G - 1)
    crit = stats.t.ppf(0.975, G - 1)
    return pd.DataFrame({"coef": beta, "se": se, "t": tval, "p": p, "ci_lo": beta - crit * se, "ci_hi": beta + crit * se, "n": n, "n_clusters": G},
                        index=names or [f"x{j}" for j in range(k)])


def simulate(rng, n_ops=2500, horizon=60.0, G=7, b=0.0, shock=0.0, shock_day=30.0, kappa=0.0, c_age=0.0, h0=0.017, entry_k=20, n_trailing=10):
    """One synthetic panel. Success probabilities are LINEAR so the true effect of log(k/entry_k) is exactly -b in probability units.
    p_ik = p_i - b*max(log(k/entry_k),0) + shock*1[day>=shock_day] - c_age*(day - first_day), clipped to [0.001,0.999].
    Quitting: after launch j the operator quits with prob h0*exp(-kappa*(trailing success - p_i))   (kappa>0 = informative quitting after bad streaks).
    Returns long DataFrame of launches (all k) with operator, k, t (days), day, y, stopped (operator-level), t_last."""
    rows = []
    for i in range(n_ops):
        t_enter = rng.uniform(0, 40.0)
        lam = float(np.clip(rng.lognormal(np.log(3.0), 1.1), 0.3, 40.0))
        n_pot = int(min(rng.poisson(lam * (horizon - t_enter)), 4000))
        if n_pot < 1:
            continue
        t = t_enter + np.cumsum(rng.exponential(1.0 / lam, n_pot))
        t = t[t < horizon]
        n_pot = len(t)
        if n_pot < 1:
            continue
        k = np.arange(1, n_pot + 1)
        p_i = rng.beta(2, 18)
        day = np.floor(t)
        p = p_i - b * np.maximum(np.log(k / entry_k), 0.0) + shock * (day >= shock_day) - c_age * (day - np.floor(t[0]))
        y = (rng.uniform(size=n_pot) < np.clip(p, 0.001, 0.999)).astype(float)
        if kappa > 0:
            cs = np.concatenate([[0.0], np.cumsum(y)])
            lo = np.maximum(np.arange(n_pot) + 1 - n_trailing, 0)
            r = (cs[np.arange(n_pot) + 1] - cs[lo]) / (np.arange(n_pot) + 1 - lo)
            hz = np.clip(h0 * np.exp(-kappa * (r - p_i)), 0, 1)
        else:
            hz = np.full(n_pot, h0)
        quit_at = np.flatnonzero(rng.uniform(size=n_pot) < hz)
        m = (quit_at[0] + 1) if len(quit_at) else n_pot
        t, k, day, y = t[:m], k[:m], day[:m], y[:m]
        stopped = (horizon - t[-1]) >= G
        rows.append(pd.DataFrame({"op": i, "k": k, "t": t, "day": day, "y": y, "stopped": stopped, "n_launch": m}))
    return pd.concat(rows, ignore_index=True)


def analysis_sample(df, entry_k=20, trim=0):
    """Operators reaching launch `entry_k`, launches k > entry_k; for STOPPED operators optionally drop the last `trim` launches."""
    d = df[df.n_launch >= entry_k].copy()
    d = d[d.k > entry_k]
    if trim > 0:
        d = d[~(d.stopped & (d.k > d.n_launch - trim))]
    d["x"] = np.log(d.k / entry_k)
    return d


def estimate_decay(d, outcome="y"):
    r = twfe(d[outcome].values, d[["x"]].values, d["op"].values, d["day"].values, names=["log_k"])
    return r.iloc[0]
