"""fe.py -- fixed-effect OLS and Poisson (PPML) with cluster-robust standard errors; numpy only. Tested against statsmodels dummies in t4_fe.py."""
import numpy as np, pandas as pd
def _codes(fes): return [pd.factorize(np.asarray(f))[0] for f in fes]
def demean(M, codes, w=None, tol=1e-9, it=500):
    M = M.astype(float).copy(); w = np.ones(len(M)) if w is None else w; sw = [np.bincount(c, w) for c in codes]
    for k in range(it):
        mx = 0.0
        for c, s in zip(codes, sw):
            for j in range(M.shape[1]): d = np.bincount(c, w * M[:, j]) / s; M[:, j] -= d[c]; mx = max(mx, np.abs(d).max())
        if len(codes) == 1 or mx < tol: break
    return M
def _clse(X, e, w, cl, XXi, k):
    g = pd.factorize(np.asarray(cl))[0]; G = g.max() + 1; S = np.column_stack([np.bincount(g, w * X[:, j] * e, G) for j in range(X.shape[1])]); n = len(e); V = XXi @ (S.T @ S) @ XXi * G / (G - 1) * (n - 1) / max(n - k, 1); return np.sqrt(np.diag(V))
def ols(y, X, fes, cl, w=None):
    """returns (b, se, n). Singletons are harmless (demeaned to zero)."""
    X = np.atleast_2d(np.asarray(X, float)); X = X.T if X.shape[0] != len(y) else X; w = np.ones(len(y)) if w is None else np.asarray(w, float); D = demean(np.column_stack([np.asarray(y, float), X]), _codes(fes), w); Y, Z = D[:, 0], D[:, 1:]; XXi = np.linalg.pinv((Z * w[:, None]).T @ Z); b = XXi @ (Z.T @ (w * Y)); return b, _clse(Z, Y - Z @ b, w, cl, XXi, Z.shape[1]), len(Y)
def ppml(y, X, fes, cl, it=60, tol=1e-8):
    """Poisson pseudo-maximum-likelihood with absorbed effects (IRLS, weighted demeaning); cells whose outcome is always zero are dropped."""
    y = np.asarray(y, float); X = np.atleast_2d(np.asarray(X, float)); X = X.T if X.shape[0] != len(y) else X; keep = np.ones(len(y), bool)
    while True:
        bad = np.zeros(len(y), bool)
        for f in fes: c = pd.factorize(np.asarray(f))[0]; bad |= np.bincount(c, np.where(keep, y, 0))[c] <= 0
        if not (bad & keep).any(): break
        keep &= ~bad
    y, X, cl, codes = y[keep], X[keep], np.asarray(cl)[keep], _codes([np.asarray(f)[keep] for f in fes]); mu = (y + y.mean()) / 2; eta = np.log(mu); b0 = np.full(X.shape[1], 9.0)
    for _ in range(it):
        z = eta + (y - mu) / mu; D = demean(np.column_stack([z, X]), codes, mu, 1e-8, 200); Z = D[:, 1:]; XXi = np.linalg.pinv((Z * mu[:, None]).T @ Z); b = XXi @ (Z.T @ (mu * D[:, 0])); eta = z - (D[:, 0] - Z @ b); eta = np.clip(eta, -30, 30); mu = np.exp(eta)
        if np.abs(b - b0).max() < tol: break
        b0 = b
    return b, _clse(Z, (y - mu) / mu, mu, cl, XXi, X.shape[1]), len(y)
