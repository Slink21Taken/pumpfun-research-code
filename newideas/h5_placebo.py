#!/usr/bin/env python3
"""h5_placebo.py -- POST HOC for the #2 validity gate: the shuffled-label test of s4_i2 (T1) repeated 20 times per block. Is the estimator biased, or did single draws with a shared reference group (Axiom) give several intervals off zero at once?"""
from nlib import *; import fe
P = L.Log(f"{PROJ}/out/newideas4/h5_placebo.txt"); c = con("3GB", 2); APPS = ["Pump App", "Terminal", "GMGN", "DFlow", "Jupiter", "Trojan", "Photon", "Bloom", "own program", "direct", "direct + other"]
for b in ("B08", "B09", "B11"):
    d = c.execute(f"SELECT mid, slot, app, ln(sol) ls, 100 * ln(p60 / paid) m60, 100 * least(greatest((cash + mk - coalesce(txc, 0)) / buy, -1), 3) net, hash(mid, wid) hh FROM '{BASE}/ap_{b}.parquet' WHERE pe > 0 AND p60 > 0 AND p300 > 0 AND sol > 0 QUALIFY min(app) OVER (PARTITION BY mid, slot) <> max(app) OVER (PARTITION BY mid, slot) ORDER BY mid, seq").df()
    cell = pd.factorize(d.mid.to_numpy() * 10 ** 9 + d.slot.to_numpy())[0]; order0 = np.argsort(cell, kind="stable"); A = d.app.to_numpy(); cl = d.mid.to_numpy(); X = np.column_stack([d.ls, d.ls ** 2]); E = {"m60": [], "net": []}; T = {"m60": [], "net": []}
    for k in range(20):
        u = np.random.default_rng(1000 + k).random(len(d)); p = np.empty(len(d), object); p[order0] = A[np.lexsort((u, cell))]; D = np.column_stack([(p == a) * 1.0 for a in APPS])
        for y in E: e, s, _ = fe.ols(d[y].to_numpy(float), np.column_stack([D, X]), [cell], cl); E[y].append(e[:len(APPS)]); T[y].append(e[:len(APPS)] / s[:len(APPS)])
    for y in E: e, t = np.array(E[y]), np.array(T[y]); ex = (np.abs(t) > 1.96).sum(1); P(f"{b} {y}: {len(d):,} buys; mean placebo effect over 20 shuffles per label {dict(zip(APPS, e.mean(0).round(3)))}; sd of t {t.std():.2f}; share |t| > 1.96 {(np.abs(t) > 1.96).mean():.3f}; labels off zero per shuffle: {sorted(ex.tolist())}")
P("# FINISHED")
