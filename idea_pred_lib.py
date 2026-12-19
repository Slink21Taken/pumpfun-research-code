#!/usr/bin/env python3
"""
idea_pred_lib.py -- Part 3 modelling library (pre-registered in out/idea_pred/PREREG.md): ridge logistic (IRLS), numpy histogram gradient boosting (Newton, level-wise),
tie-aware weighted metrics (AUC, AP, log-loss, Brier, top-fraction precision), cluster bootstrap, and the feature builder.   Usage: python idea_pred_lib.py --self-test
No dependency beyond numpy/pandas/scipy (statsmodels only inside the self-test as an independent check).
"""
import argparse, sys, time
import numpy as np, pandas as pd
from scipy import special


def sigmoid(z): return special.expit(z)


# ------------------------------------------------------------------ ridge logistic
def ridge_logit(X, y, lam, w=None, max_iter=80, tol=1e-9):
    """Minimise  sum_i w_i [log(1+exp(eta_i)) - y_i eta_i] + 0.5 * lam * ||beta||^2  (intercept unpenalised) by Newton / IRLS with step halving. Returns beta (intercept first)."""
    n, p = X.shape; Xa = np.c_[np.ones(n), X]; wv = np.ones(n) if w is None else np.asarray(w, dtype=float); pen = np.r_[0.0, np.full(p, float(lam))]
    m = np.clip(np.average(y, weights=wv), 1e-6, 1 - 1e-6); beta = np.zeros(p + 1); beta[0] = np.log(m / (1 - m))
    def obj(b):
        e = Xa @ b; return float(np.sum(wv * (np.logaddexp(0, e) - y * e)) + 0.5 * np.sum(pen * b * b))
    f = obj(beta)
    for it in range(max_iter):
        pr = sigmoid(Xa @ beta); W = wv * pr * (1 - pr); grad = Xa.T @ (wv * (y - pr)) - pen * beta
        Hm = (Xa * W[:, None]).T @ Xa + np.diag(pen + 1e-10); step = np.linalg.solve(Hm, grad); t = 1.0
        while t > 1e-8:
            fn = obj(beta + t * step)
            if fn <= f + 1e-12: break
            t /= 2
        if t <= 1e-8: break
        beta = beta + t * step; done = abs(f - fn) < tol * (1 + abs(f)); f = fn
        if done: break
    return beta


def ridge_predict(beta, X): return sigmoid(beta[0] + X @ beta[1:])


# ------------------------------------------------------------------ gradient boosting (histogram, Newton, level-wise)
def make_bins(X, nb=64):
    edges = []
    for j in range(X.shape[1]):
        q = np.unique(np.quantile(X[:, j], np.linspace(0, 1, nb + 1)[1:-1])); edges.append(q)
    return edges


def apply_bins(X, edges):
    Xb = np.empty(X.shape, dtype=np.uint8)
    for j, e in enumerate(edges): Xb[:, j] = np.searchsorted(e, X[:, j], side="right")
    return Xb


class GBDT:
    def __init__(self, depth=3, lr=0.1, n_trees=300, patience=20, min_hess=50.0, l2=1.0, nb=64):
        self.depth, self.lr, self.n_trees, self.patience, self.min_hess, self.l2, self.nb = depth, lr, n_trees, patience, min_hess, l2, nb

    def _grow(self, XT, g, h, n):
        node = np.zeros(n, dtype=np.int64); feats, thrs = [], []; nb = self.nb; F = XT.shape[0]
        for lev in range(self.depth):
            nn = 2 ** lev; best_gain = np.full(nn, -np.inf); best_f = np.full(nn, -1, dtype=np.int64); best_b = np.zeros(nn, dtype=np.int64)
            Gt = np.bincount(node, weights=g, minlength=nn); Ht = np.bincount(node, weights=h, minlength=nn); base = Gt ** 2 / (Ht + self.l2)
            for f in range(F):
                key = node * nb + XT[f]; G = np.bincount(key, weights=g, minlength=nn * nb).reshape(nn, nb); Hh = np.bincount(key, weights=h, minlength=nn * nb).reshape(nn, nb)
                GL = np.cumsum(G, axis=1)[:, :-1]; HL = np.cumsum(Hh, axis=1)[:, :-1]; GR = Gt[:, None] - GL; HR = Ht[:, None] - HL
                gain = GL ** 2 / (HL + self.l2) + GR ** 2 / (HR + self.l2) - base[:, None]; gain[(HL < self.min_hess) | (HR < self.min_hess)] = -np.inf
                bi = np.argmax(gain, axis=1); bg = gain[np.arange(nn), bi]; upd = bg > best_gain; best_gain[upd] = bg[upd]; best_f[upd] = f; best_b[upd] = bi[upd]
            best_f[best_gain <= 1e-7] = -1; feats.append(best_f); thrs.append(best_b)
            fb = XT[np.maximum(best_f[node], 0), np.arange(n)]; right = (fb > best_b[node]) & (best_f[node] >= 0); node = 2 * node + right
        nl = 2 ** self.depth; G = np.bincount(node, weights=g, minlength=nl); H = np.bincount(node, weights=h, minlength=nl)
        return feats, thrs, -G / (H + self.l2) * self.lr, node

    @staticmethod
    def _tree_pred(tree, Xb):
        feats, thrs, leaf = tree; n = Xb.shape[0]; node = np.zeros(n, dtype=np.int64); rows = np.arange(n)
        for f, b in zip(feats, thrs):
            fb = Xb[rows, np.maximum(f[node], 0)]; node = 2 * node + ((fb > b[node]) & (f[node] >= 0))
        return leaf[node]

    def fit(self, Xb, y, Xbv=None, yv=None, verbose=False):
        n = len(y); XT = np.ascontiguousarray(Xb.T); y = y.astype(float); m = np.clip(y.mean(), 1e-6, 1 - 1e-6); self.f0 = np.log(m / (1 - m)); Fs = np.full(n, self.f0); self.trees = []
        if Xbv is not None: Fv = np.full(len(yv), self.f0); best, best_it, hist = np.inf, 0, []
        for it in range(self.n_trees):
            p = sigmoid(Fs); g = p - y; h = p * (1 - p); feats, thrs, leaf, node = self._grow(XT, g, h, n); tree = (feats, thrs, leaf); self.trees.append(tree); Fs += leaf[node]
            if Xbv is not None:
                Fv += self._tree_pred(tree, Xbv); ll = float(np.mean(np.logaddexp(0, Fv) - yv * Fv)); hist.append(ll)
                if ll < best - 1e-9: best, best_it = ll, it + 1
                if it + 1 - best_it >= self.patience: break
        if Xbv is not None: self.best_n = best_it; self.val_hist = hist; self.trees = self.trees[:best_it]
        else: self.best_n = len(self.trees)
        return self

    def predict_score(self, Xb, n_trees=None):
        s = np.full(Xb.shape[0], self.f0)
        for tr in self.trees[:n_trees]: s += self._tree_pred(tr, Xb)
        return s

    def predict(self, Xb, n_trees=None): return sigmoid(self.predict_score(Xb, n_trees))

    def importance(self, F):
        """Number of splits per feature (a simple, honest importance)."""
        c = np.zeros(F)
        for feats, _, _ in self.trees:
            for f in feats: c += np.bincount(f[f >= 0], minlength=F)
        return c


# ------------------------------------------------------------------ metrics (tie-aware, weighted)
class Ev:
    """Sort once by score (descending); every statistic takes weights in the ORIGINAL row order (cluster-bootstrap multiplicities)."""
    def __init__(self, s, y):
        self.o = np.argsort(-s, kind="stable"); ss = s[self.o]; self.y = np.asarray(y, dtype=float)[self.o]
        self.grp = np.r_[0, np.cumsum(ss[1:] != ss[:-1])]; self.ng = int(self.grp[-1]) + 1
    def _g(self, w):
        w = np.asarray(w, dtype=float)[self.o]; return np.bincount(self.grp, w * self.y, self.ng), np.bincount(self.grp, w * (1 - self.y), self.ng)
    def auc(self, w):
        gp, gn = self._g(w); neg_after = gn.sum() - np.cumsum(gn); return float((gp * (neg_after + 0.5 * gn)).sum() / (gp.sum() * gn.sum()))
    def ap(self, w):
        gp, gn = self._g(w); tp = np.cumsum(gp); fp = np.cumsum(gn); den = tp + fp; prec = np.divide(tp, den, out=np.zeros_like(tp), where=den > 0)      # groups with zero total weight (resampled-away creators) contribute 0, not NaN
        return float(((gp / gp.sum()) * prec).sum())
    def top_prec(self, w, q):
        """Precision among the top fraction q of the weighted population (the boundary tie group is included proportionally)."""
        gp, gn = self._g(w); m = gp + gn; cm = np.cumsum(m); tot = cm[-1]; target = q * tot; k = int(np.searchsorted(cm, target, side="left")); k = min(k, len(m) - 1)
        before_m = cm[k] - m[k]; before_p = np.cumsum(gp)[k] - gp[k]; frac = (target - before_m) / m[k] if m[k] > 0 else 0.0
        inc_p = before_p + frac * gp[k]; inc_m = before_m + frac * m[k]; return float(inc_p / inc_m)


def logloss(p, y, w): p = np.clip(p, 1e-12, 1 - 1e-12); return float(np.sum(w * -(y * np.log(p) + (1 - y) * np.log(1 - p))) / np.sum(w))
def brier(p, y, w): return float(np.sum(w * (p - y) ** 2) / np.sum(w))


def calibration(p, y, w=None):
    """Logistic recalibration y ~ a + b * logit(p). Returns (intercept a, slope b)."""
    z = np.log(np.clip(p, 1e-9, 1 - 1e-9) / (1 - np.clip(p, 1e-9, 1 - 1e-9))); beta = ridge_logit(z[:, None], np.asarray(y, dtype=float), 0.0, w=w); return float(beta[0]), float(beta[1])


def cluster_weights(codes, nclust, rng):
    """One cluster-bootstrap replicate: resample clusters with replacement; returns the multiplicity of every row."""
    d = rng.integers(0, nclust, size=nclust); return np.bincount(d, minlength=nclust)[codes].astype(float)


# ------------------------------------------------------------------ feature builder (pre-registered feature list; fit on the training rows only)
STATIC = ["f_token22", "f_log_vsol0", "f_log_vtok0", "f_namelen", "f_symlen"]; MARKET = ["m_log_launches", "m_log_buys", "m_log_grads"]
HIST = ["h_n_prev", "h_n_prev_24h", "h_first", "h_hours_since_last", "h_prev_grad_rate", "h_prev_reach_rate", "h_prev_mayhem_share"]
EARLY = ["e_has_trade", "e_log_trades", "e_log_buys", "e_log_sells", "e_log_traders", "e_log_buy_sol", "e_log_sell_sol", "e_log_dev_buy_sol", "e_n_nc_buyers", "e_top1_buy_share", "e_same_slot_share", "e_price_ratio", "e_real_sol", "e_first_delay", "e_cfb"]
HOURS = [4, 8, 12, 16, 20]       # one-hot bucket starts; bucket 0..3 is the reference


class FeatureBuilder:
    def fit(self, tr):
        self.base_g = float(tr.loc[tr.valid_o1, "grad6"].mean()); self.base_r = float(tr.loc[tr.valid_o23, "reach10"].mean()); self.base_m = float(tr.mayhem.mean())
        self.hosts = list(tr.host.value_counts().head(10).index); raw = self._raw(tr); self.cols = list(raw.columns)
        self.binary = [c for c in self.cols if set(np.unique(raw[c].values[:5000])) <= {0.0, 1.0}]; self.cont = [c for c in self.cols if c not in self.binary]
        self.mu = raw[self.cont].mean(); sd = raw[self.cont].std(); self.sd = sd.where(sd > 1e-9, 1.0); return self                      # near-constant column (float sd ~1e-16): leave unscaled -> standardises to 0, not to noise
    def _raw(self, d):
        f = pd.DataFrame(index=d.index); hr = (d.t.dt.hour.values // 4) * 4
        f["f_token22"] = d.token22.astype(float); f["f_log_vsol0"] = np.log(d.vsol0 / 1e9); f["f_log_vtok0"] = np.log(d.vtok0.astype(float)); f["f_namelen"] = d.namelen.astype(float); f["f_symlen"] = d.symlen.astype(float)
        for h in self.hosts if hasattr(self, "hosts") else []: f[f"f_host_{h}"] = (d.host == h).astype(float)
        for b in HOURS: f[f"f_hour_{b}"] = (hr == b).astype(float)
        f["f_mayhem"] = d.mayhem.astype(float)
        f["h_n_prev"] = np.log1p(d.n_prev); f["h_n_prev_24h"] = np.log1p(d.n_prev_24h); f["h_first"] = (d.n_prev == 0).astype(float); f["h_hours_since_last"] = np.log1p(d.hrs_since_last.fillna(1440.0))
        f["h_prev_grad_rate"] = (d.sg + self.base_g) / (d.nk1 + 1); f["h_prev_reach_rate"] = (d.sr + self.base_r) / (d.nk2 + 1); f["h_prev_mayhem_share"] = (d.sm + self.base_m) / (d.n_prev + 1)
        f["e_has_trade"] = (d.n_tr > 0).astype(float); f["e_log_trades"] = np.log1p(d.n_tr); f["e_log_buys"] = np.log1p(d.n_buy); f["e_log_sells"] = np.log1p(d.n_sell); f["e_log_traders"] = np.log1p(d.n_traders)
        f["e_log_buy_sol"] = np.log1p(d.buy_sol); f["e_log_sell_sol"] = np.log1p(d.sell_sol); f["e_log_dev_buy_sol"] = np.log1p(d.dev_buy_sol); f["e_n_nc_buyers"] = np.log1p(d.n_nc_buyers)
        f["e_top1_buy_share"] = d.top1_share; f["e_same_slot_share"] = d.same_slot_share; f["e_price_ratio"] = d.price_ratio_ln; f["e_real_sol"] = d.real_sol; f["e_first_delay"] = d.first_delay.astype(float); f["e_cfb"] = d.first_cfb / 100.0
        f["m_log_launches"] = np.log1p(d.m_launches); f["m_log_buys"] = np.log1p(d.m_buys); f["m_log_grads"] = np.log1p(d.m_grads)
        return f
    def transform(self, d, names):
        raw = self._raw(d)[self.cols].copy(); raw[self.cont] = (raw[self.cont] - self.mu) / self.sd; return raw[names].values.astype(np.float64)
    def names(self, kind, pooled=False):
        host = [c for c in self.cols if c.startswith("f_host_")]; hour = [c for c in self.cols if c.startswith("f_hour_")]; static = STATIC + host + hour + (["f_mayhem"] if pooled else [])
        b1 = static + MARKET; b2 = b1 + ["e_has_trade", "e_log_buys"]; b3 = b2 + ["e_log_traders", "e_log_buy_sol", "e_real_sol", "e_price_ratio"] + HIST
        if kind == "BM": return ["f_mayhem"]
        if kind == "B1": return b1
        if kind == "B2": return b2
        if kind == "B3": return b3
        if kind == "FULL": return static + MARKET + HIST + EARLY
        raise ValueError(kind)


# ------------------------------------------------------------------ self-test
def self_test():
    ok = []; t = lambda nm, c: ok.append((nm, bool(c)))
    import statsmodels.api as sm
    rng = np.random.default_rng(1); n = 3000; X = rng.normal(size=(n, 4)); beta_true = np.array([-1.0, 0.8, -0.5, 0.0, 0.3]); y = (rng.random(n) < sigmoid(beta_true[0] + X @ beta_true[1:])).astype(float)
    b0 = ridge_logit(X, y, 0.0); smf = sm.Logit(y, sm.add_constant(X)).fit(disp=0)
    t("ridge_logit with lambda=0 reproduces statsmodels Logit coefficients (max abs diff < 1e-5)", np.abs(b0 - smf.params).max() < 1e-5)
    lam = 50.0; b = ridge_logit(X, y, lam); pr = sigmoid(b[0] + X @ b[1:]); Xa = np.c_[np.ones(n), X]; grad = Xa.T @ (y - pr) - np.r_[0, lam * b[1:]]
    def pobj(bb): e = Xa @ bb; return np.sum(np.logaddexp(0, e) - y * e) + 0.5 * lam * np.sum(bb[1:] ** 2)
    pert = [pobj(b + 1e-3 * rng.normal(size=5)) for _ in range(30)]
    t("penalised solution: gradient ~ 0 (|g| < 1e-6) and objective below 30 random perturbations; shrinks coefficients vs lambda=0", np.abs(grad).max() < 1e-6 and all(pobj(b) < q for q in pert) and np.linalg.norm(b[1:]) < np.linalg.norm(b0[1:]))
    w = rng.integers(1, 4, size=n).astype(float); bw = ridge_logit(X, y, 5.0, w=w); bd = ridge_logit(np.repeat(X, w.astype(int), axis=0), np.repeat(y, w.astype(int)), 5.0)
    t("integer weights == duplicated rows (max abs diff < 1e-6)", np.abs(bw - bd).max() < 1e-6)
    r_sep = np.random.default_rng(11); xs = r_sep.normal(size=(200, 2)); ys = (xs[:, 0] > 0).astype(float); bs = ridge_logit(xs, ys, 1.0)
    asep = Ev(ridge_predict(bs, xs), ys).auc(np.ones(200)); t(f"perfectly separable data with lambda > 0 stays finite, puts the weight on the separating feature (|b1| > 20 |b2|) and ranks almost perfectly (AUC {asep:.4f} > 0.99)", np.isfinite(bs).all() and abs(bs[1]) > 20 * abs(bs[2]) and asep > 0.99)
    # ---- metrics against brute force
    n = 300; s = np.round(rng.normal(size=n), 1); yy = (rng.random(n) < sigmoid(s)).astype(float)
    pos = np.flatnonzero(yy == 1); neg = np.flatnonzero(yy == 0); brute = np.mean([(s[i] > s[j]) + 0.5 * (s[i] == s[j]) for i in pos for j in neg]); ev = Ev(s, yy)
    t("tie-aware AUC == O(n^2) brute force on 300 points with many ties", abs(ev.auc(np.ones(n)) - brute) < 1e-12)
    order = np.argsort(-s, kind="stable"); ap_brute = 0.0; us = np.unique(s)[::-1]; tp_prev = 0; P = yy.sum()
    for v in us:
        tp = yy[s >= v].sum(); fp = (1 - yy)[s >= v].sum(); ap_brute += (tp - tp_prev) / P * tp / (tp + fp); tp_prev = tp
    t("AP == step-function average precision over distinct thresholds", abs(ev.ap(np.ones(n)) - ap_brute) < 1e-12)
    wi = rng.integers(0, 4, size=n).astype(float); rep = np.repeat(np.arange(n), wi.astype(int)); ev2 = Ev(s[rep], yy[rep])
    t("weighted AUC/AP/top-precision with integer weights == the same statistics on duplicated rows", abs(ev.auc(wi) - ev2.auc(np.ones(len(rep)))) < 1e-12 and abs(ev.ap(wi) - ev2.ap(np.ones(len(rep)))) < 1e-12 and abs(ev.top_prec(wi, 0.1) - ev2.top_prec(np.ones(len(rep)), 0.1)) < 1e-12)
    wz = np.ones(n); wz[np.argsort(-s, kind="stable")[:25]] = 0.0; keep = wz > 0; evk = Ev(s[keep], yy[keep])
    t("zero-weight rows at the very top of the ranking (a bootstrap replicate that drops them) give a finite AP / AUC / top-precision equal to the statistics on the remaining rows only", np.isfinite(ev.ap(wz)) and abs(ev.ap(wz) - evk.ap(np.ones(int(keep.sum())))) < 1e-12 and abs(ev.auc(wz) - evk.auc(np.ones(int(keep.sum())))) < 1e-12 and abs(ev.top_prec(wz, 0.1) - evk.top_prec(np.ones(int(keep.sum())), 0.1)) < 1e-12)
    s3 = np.array([0.9, 0.9, 0.5, 0.1, 0.1, 0.1]); y3 = np.array([1, 0, 1, 0, 0, 1.0]); e3 = Ev(s3, y3)
    t("top-fraction precision by hand: top 1/3 = the two tied 0.9 rows -> 0.5; top 1/2 = those two + the 0.5 row -> 2/3; constant score -> base rate", abs(e3.top_prec(np.ones(6), 1 / 3) - 0.5) < 1e-12 and abs(e3.top_prec(np.ones(6), 0.5) - 2 / 3) < 1e-12 and abs(Ev(np.zeros(6), y3).top_prec(np.ones(6), 0.2) - 0.5) < 1e-12)
    p3 = np.array([0.2, 0.8]); y4 = np.array([0.0, 1.0]); t("log-loss and Brier by hand", abs(logloss(p3, y4, np.ones(2)) + np.log(0.8)) < 1e-12 and abs(brier(p3, y4, np.ones(2)) - 0.04) < 1e-12)
    pc = rng.random(20000) * 0.9 + 0.05; yc = (rng.random(20000) < pc).astype(float); a_, b_ = calibration(pc, yc); t("calibration of a perfectly calibrated score: intercept ~ 0, slope ~ 1", abs(a_) < 0.08 and abs(b_ - 1) < 0.06)
    # ---- boosting
    def mk(n, kind):
        X = rng.uniform(-1, 1, size=(n, 6)); z = {"xor": 3 * np.sign(X[:, 0]) * np.sign(X[:, 1]), "add": 2 * X[:, 0] - 1.5 * X[:, 1] ** 2 + 1.0 * X[:, 2], "null": np.zeros(n)}[kind]; return X, (rng.random(n) < sigmoid(z)).astype(float), sigmoid(z)
    for kind, lo in (("xor", 0.85), ("add", 0.70)):
        X, yv_, pt = mk(30000, kind); Xt, yt, ptt = mk(20000, kind); ed = make_bins(X, 32); m = GBDT(depth=3, n_trees=150, patience=15, min_hess=20, nb=32).fit(apply_bins(X, ed), yv_, apply_bins(Xt[:8000], ed), yt[:8000])
        sc = m.predict(apply_bins(Xt[8000:], ed)); a = Ev(sc, yt[8000:]).auc(np.ones(12000)); orc = Ev(ptt[8000:], yt[8000:]).auc(np.ones(12000)); bl = ridge_logit(X, yv_, 1.0); al = Ev(ridge_predict(bl, Xt[8000:]), yt[8000:]).auc(np.ones(12000))
        if kind == "xor": t(f"GBDT learns XOR (holdout AUC {a:.3f} >= {lo}, oracle {orc:.3f}) while the logistic model cannot ({al:.3f} < 0.56)", a >= lo and al < 0.56)
        else: t(f"GBDT on a non-linear additive truth: holdout AUC {a:.3f} within 0.02 of the oracle {orc:.3f}", orc - a < 0.02)
    X, yv_, _ = mk(30000, "null"); Xt, yt, _ = mk(30000, "null"); ed = make_bins(X, 32); m = GBDT(depth=3, n_trees=150, patience=10, min_hess=20, nb=32).fit(apply_bins(X, ed), yv_, apply_bins(Xt[:15000], ed), yt[:15000])
    an = Ev(m.predict(apply_bins(Xt[15000:], ed)), yt[15000:]).auc(np.ones(15000)); t(f"null data: early stopping keeps few trees ({m.best_n}) and holdout AUC is {an:.3f} (0.5 +/- 0.02)", m.best_n <= 40 and abs(an - 0.5) < 0.02)
    # ---- cluster bootstrap coverage on a small simulation
    cover = 0; nsim = 40; true_auc = None
    for sim in range(nsim):
        r = np.random.default_rng(100 + sim); C = 120; per = 6; cl = np.repeat(np.arange(C), per); ceff = np.repeat(r.normal(size=C), per); sc = ceff + r.normal(size=C * per); yy2 = (r.random(C * per) < sigmoid(0.8 * sc - 0.5)).astype(float)
        if yy2.sum() < 5: continue
        e = Ev(sc, yy2); est = e.auc(np.ones(len(sc))); bs = [e.auc(cluster_weights(cl, C, r)) for _ in range(120)]; lo_, hi_ = np.percentile(bs, [2.5, 97.5])
        if true_auc is None: rr = np.random.default_rng(5); scb = rr.normal(size=400000) + np.repeat(rr.normal(size=400000 // 6 + 1), 6)[:400000]; yb = (rr.random(400000) < sigmoid(0.8 * scb - 0.5)).astype(float); true_auc = Ev(scb, yb).auc(np.ones(400000))
        cover += lo_ <= true_auc <= hi_
    t(f"cluster-bootstrap CI covers a large-sample reference AUC ({true_auc:.3f}) in {cover}/{nsim} small simulations (>= 30)", cover >= 30)
    # ---- feature builder on a synthetic frame
    r = np.random.default_rng(9); n = 4000; d = pd.DataFrame({"t": pd.date_range("2026-09-01", periods=n, freq="7min", tz="UTC"), "mayhem": r.random(n) < 0.2, "token22": r.random(n) < 0.1, "vsol0": 30e9, "vtok0": 1.07e15, "namelen": r.integers(2, 30, n), "symlen": r.integers(2, 8, n),
                      "host": r.choice(["a", "b", "c", "d"], n), "n_prev": r.integers(0, 50, n), "n_prev_24h": r.integers(0, 5, n), "hrs_since_last": np.where(r.random(n) < 0.2, np.nan, r.random(n) * 100), "sg": r.integers(0, 2, n), "nk1": 3, "sr": r.integers(0, 3, n), "nk2": 4, "sm": r.integers(0, 3, n),
                      "n_tr": r.integers(0, 50, n), "n_buy": r.integers(0, 30, n), "n_sell": r.integers(0, 20, n), "n_traders": r.integers(0, 20, n), "buy_sol": r.random(n) * 10, "sell_sol": r.random(n), "dev_buy_sol": r.random(n),
                      "n_nc_buyers": r.integers(0, 15, n), "top1_share": r.random(n), "same_slot_share": r.random(n), "price_ratio_ln": r.normal(size=n) * 0.1, "real_sol": r.random(n) * 3, "first_delay": r.integers(0, 60, n), "first_cfb": r.choice([30, 100, 300], n),
                      "m_launches": r.integers(100, 900, n), "m_buys": r.integers(1000, 9000, n), "m_grads": r.integers(0, 40, n), "valid_o1": True, "valid_o23": True, "grad6": (r.random(n) < 0.03).astype(int), "reach10": (r.random(n) < 0.4).astype(int)})
    fb = FeatureBuilder(); fb.hosts = []; fb.base_g = fb.base_r = fb.base_m = 0.0; fb.fit(d.iloc[:2000]); Xtr = fb.transform(d.iloc[:2000], fb.names("FULL")); Xte = fb.transform(d.iloc[2000:], fb.names("FULL"))
    nmF = fb.names("FULL"); const = [c for c in fb.cont if c in nmF and fb._raw(d.iloc[:2000])[c].std() < 1e-9]; cidx = [nmF.index(c) for c in fb.cont if c in nmF and c not in const]; kidx = [nmF.index(c) for c in const]
    t(f"FeatureBuilder: non-constant continuous columns standardised on the training rows (mean ~ 0, sd ~ 1); test rows use the TRAIN statistics (mean not forced to 0); constant columns {const} map to exactly 0 (no noise blow-up)",
      np.abs(Xtr[:, cidx].mean(0)).max() < 1e-9 and np.abs(Xtr[:, cidx].std(0, ddof=1) - 1).max() < 1e-9 and np.abs(Xte[:, cidx].mean(0)).max() > 1e-4 and len(kidx) == 2 and np.abs(Xtr[:, kidx]).max() < 1e-9 and np.abs(Xte[:, kidx]).max() < 1e-9)
    t("FeatureBuilder: B1 < B2 < B3 < FULL feature sets are nested", set(fb.names("B1")) < set(fb.names("B2")) < set(fb.names("B3")) < set(fb.names("FULL")))
    nn = sum(1 for _, k in ok if k); print(f"SELF-TEST idea_pred_lib: {nn}/{len(ok)} passed")
    for nm, k in ok: print(f"  [{'PASS' if k else 'FAIL'}] {nm}")
    sys.exit(0 if nn == len(ok) else 1)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--self-test", action="store_true"); a = ap.parse_args()
    if a.self_test: self_test()
