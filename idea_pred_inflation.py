#!/usr/bin/env python3
"""
idea_pred_inflation.py -- INFLATION CHECKS INF1-INF4 and flags F1-F4 declared in out/idea_pred/PREREG.md ("SENSITIVITY t0 = 30 s AND 180 s, AND INFLATION CHECKS", section B).
Uses the saved one-shot test predictions (nothing is refit).  Cells: primary, mayhem; t0 in {30, 60, 180}.   Usage: python idea_pred_inflation.py --self-test | --run [--nboot 200]
"""
import argparse, os, sys, time
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import idea_pred_lib as L

OUT = "out/idea_pred"; T0S = [30, 60, 180]; CELLS = ["primary", "mayhem"]; MODELS = ["B3", "FULL", "BR"]
STRATA = [("no real SOL (0)", 0.0, 1e-12), ("(0, 1) SOL", 1e-12, 1.0), ("[1, 10) SOL", 1.0, 10.0), ("[10, 40) SOL", 10.0, 40.0), ("[40, inf) SOL", 40.0, np.inf)]


def sfx(t0, tag=""): return ("" if t0 == 60 else f"_t0_{t0}") + tag


def stratum_of(real_sol):
    """Index into STRATA for each value: 0 for real_sol <= 0 (no real SOL), then [lo, hi) bins."""
    x = np.asarray(real_sol, dtype=float); out = np.full(len(x), -1)
    for i, (_, lo, hi) in enumerate(STRATA): out[(x >= lo) & (x < hi)] = i
    out[x <= 0] = 0; return out


def metrics(sub, models, nboot, seed):
    """AUC (+ cluster-bootstrap CI over creators) and AP for each model on a subset; None if too few positives or negatives."""
    y = sub.y.values.astype(float); n1 = int(y.sum())
    if n1 < 20 or len(y) - n1 < 20: return dict(n=len(y), npos=n1, ok=False)
    codes = pd.factorize(sub.creator)[0]; C = int(codes.max()) + 1; rng = np.random.default_rng(seed); res = dict(n=len(y), npos=n1, base=float(y.mean()), ok=True)
    evs = {m: L.Ev(sub[m].values, y) for m in models}; one = np.ones(len(y))
    boots = {m: [] for m in models}
    for _ in range(nboot):
        w = L.cluster_weights(codes, C, rng)
        if (w * y).sum() < 1 or (w * (1 - y)).sum() < 1: continue
        for m in models: boots[m].append(evs[m].auc(w))
    for m in models:
        lo, hi = np.percentile(boots[m], [2.5, 97.5]) if len(boots[m]) > 10 else (np.nan, np.nan); res[m] = dict(auc=evs[m].auc(one), lo=lo, hi=hi, ap=evs[m].ap(one))
    return res


def flags(own_auc, common_auc, active_auc, strata, first_auc, all_auc):
    """strata: list of (npos, auc_full, auc_br). Returns dict of booleans (None where the input is missing)."""
    f = {}
    f["F1_population_driven"] = None if common_auc is None else abs(own_auc - common_auc) > 0.01
    f["F2_easy_negatives"] = None if active_auc is None else active_auc < 0.80
    big = [a for npos, a, _ in strata if npos >= 100 and a is not None and not np.isnan(a)]
    f["F3_progress_only_AS_DECLARED_uninformative"] = None if not big else all(a < 0.65 for a in big)
    bigd = [a - b for npos, a, b in strata if npos >= 100 and a is not None and b is not None and not np.isnan(a) and not np.isnan(b)]
    f["F3b_no_info_beyond_progress"] = None if not bigd else all(d <= 0.02 for d in bigd)
    f["F4_history_driven"] = None if first_auc is None else (all_auc - first_auc) > 0.02
    return f


def load(t0, cell, tag="", feat_cache={}):
    """Predictions and features of the variant `tag` ("" = v1); the 'graduated by 180 s' flag always comes from the v1 t0 = 180 table (graduation does not depend on the variant)."""
    P = pd.read_parquet(f"{OUT}/test_predictions_{cell}{sfx(t0, tag)}.parquet"); key = (t0, tag)
    if key not in feat_cache: feat_cache[key] = pd.read_parquet(f"{OUT}/features_t0_{t0}{tag}.parquet", columns=["mint", "creator", "real_sol", "n_nc_buyers", "n_prev", "grad_by_t0"])
    d = P.merge(feat_cache[key][["mint", "creator", "real_sol", "n_nc_buyers", "n_prev"]], on="mint", how="left"); assert d.creator.notna().all(), "unmatched mints"
    if (180, "") not in feat_cache: feat_cache[(180, "")] = pd.read_parquet(f"{OUT}/features_t0_180.parquet", columns=["mint", "creator", "real_sol", "n_nc_buyers", "n_prev", "grad_by_t0"])
    g = feat_cache[(180, "")].set_index("mint").grad_by_t0; d["late_grad"] = d.mint.map(g).fillna(True).astype(bool)        # graduated by 180 s (so not in the common population)
    return d


def fmt(r, m):
    x = r[m]; return f"{x['auc']:.4f} [{x['lo']:.4f},{x['hi']:.4f}]"


def analyse(d, nboot, seed, out, label):
    """All INF checks for one (cell, t0) frame; returns the flags dict."""
    out(f"\n  --- {label}: {len(d):,} test launches, {int(d.y.sum()):,} positives (base {d.y.mean():.5f})")
    own = metrics(d, MODELS, nboot, seed); out(f"  OWN POPULATION           n {own['n']:>8,} pos {own['npos']:>5,}   AUC B3 {fmt(own, 'B3')}   FULL {fmt(own, 'FULL')}   BR {fmt(own, 'BR')}   AP B3 {own['B3']['ap']:.4f} FULL {own['FULL']['ap']:.4f} BR {own['BR']['ap']:.4f}")
    com = metrics(d[~d.late_grad], MODELS, nboot, seed + 1); cauc = None
    if com["ok"]: cauc = com["FULL"]["auc"]; out(f"  INF1 COMMON POPULATION   n {com['n']:>8,} pos {com['npos']:>5,}   AUC B3 {fmt(com, 'B3')}   FULL {fmt(com, 'FULL')}   BR {fmt(com, 'BR')}   (launches not graduated by 180 s)")
    act = metrics(d[d.n_nc_buyers >= 3], MODELS, nboot, seed + 2); aauc = None
    if act["ok"]: aauc = act["FULL"]["auc"]; out(f"  INF3 ACTIVE (>=3 buyers) n {act['n']:>8,} pos {act['npos']:>5,}   AUC B3 {fmt(act, 'B3')}   FULL {fmt(act, 'FULL')}   BR {fmt(act, 'BR')}   share of positives {act['npos'] / own['npos']:.3f}")
    fst = metrics(d[d.n_prev == 0], MODELS, nboot, seed + 3); fauc = None
    if fst["ok"]: fauc = fst["FULL"]["auc"]; out(f"  INF4 FIRST-LAUNCH CREATORS n {fst['n']:>6,} pos {fst['npos']:>5,}   AUC B3 {fmt(fst, 'B3')}   FULL {fmt(fst, 'FULL')}   BR {fmt(fst, 'BR')}")
    else: out(f"  INF4 FIRST-LAUNCH CREATORS n {fst['n']:,} positives {fst['npos']}: too few for an AUC")
    sidx = stratum_of(d.real_sol.values); st = []; out("  INF2 PROGRESS STRATA (real SOL on the curve at t0):")
    for i, (name, _, _) in enumerate(STRATA):
        sub = d[sidx == i]; r = metrics(sub, MODELS, max(nboot // 2, 50), seed + 10 + i)
        if r["ok"]: out(f"       {name:<16} n {r['n']:>8,} pos {r['npos']:>5,} base {r['base']:.4f}   AUC B3 {fmt(r, 'B3')}   FULL {fmt(r, 'FULL')}   BR {fmt(r, 'BR')}"); st.append((r["npos"], r["FULL"]["auc"], r["BR"]["auc"]))
        else: out(f"       {name:<16} n {r['n']:>8,} pos {r['npos']:>5,}   (too few positives or negatives for an AUC)"); st.append((r["npos"], None, None))
    fl = flags(own["FULL"]["auc"], cauc, aauc, st, fauc, own["FULL"]["auc"])
    out("  FLAGS: " + "; ".join(f"{k} {'RAISED' if v else ('not raised' if v is False else 'n/a')}" for k, v in fl.items())); return fl


def toy_frame(world, n=60000, seed=0):
    r = np.random.default_rng(seed); real = np.where(r.random(n) < 0.3, 0.0, np.exp(r.normal(1.5, 1.6, n))); nc = np.where(real == 0, 0, r.integers(0, 40, n)); extra = r.normal(size=n)
    if world == "progress_only": z = -9 + 2.0 * np.log1p(real) * 2.2 - 0.0                  # outcome is a function of progress alone
    elif world == "weak": z = -4.0 + 0.55 * np.log1p(real)                                   # weak progress signal (headline AUC well below 1) so a population effect can show
    elif world == "extra_info": z = -9 + 2.0 * np.log1p(real) * 2.2 + 1.6 * extra                 # outcome has information beyond progress
    y = (r.random(n) < L.sigmoid(z)).astype(int); d = pd.DataFrame({"mint": [f"m{i}" for i in range(n)], "creator": [f"c{i}" for i in r.integers(0, n // 5, n)], "real_sol": real, "n_nc_buyers": nc, "n_prev": r.integers(0, 3, n), "y": y, "late_grad": False})
    d["BR"] = np.log1p(real) + 1e-6 * r.normal(size=n); d["B3"] = d.BR; d["FULL"] = d.BR + (1.6 * extra / 2.0 if world == "extra_info" else 0.0)
    return d


def self_test():
    ok = []; t = lambda nm, c: ok.append((nm, bool(c)))
    t("stratum_of: boundaries (0 -> no real SOL; 1e-9 -> (0,1); 1.0 -> [1,10); 9.99 -> [1,10); 10 -> [10,40); 40 -> [40,inf); negative -> 0)", stratum_of([0.0, 1e-9, 1.0, 9.99, 10.0, 39.99, 40.0, 100.0, -3.0]).tolist() == [0, 1, 2, 2, 3, 3, 4, 4, 0])
    r = np.random.default_rng(1); n = 400; sc = np.round(r.normal(size=n), 1); y = (r.random(n) < L.sigmoid(sc - 1)).astype(int); sub = pd.DataFrame({"y": y, "creator": [f"c{i % 80}" for i in range(n)], "B3": sc, "FULL": sc, "BR": -sc})
    pos, neg = np.flatnonzero(y == 1), np.flatnonzero(y == 0); brute = np.mean([(sc[i] > sc[j]) + 0.5 * (sc[i] == sc[j]) for i in pos for j in neg]); m = metrics(sub, MODELS, 60, 3)
    t("metrics(): AUC equals the O(n^2) brute force; the reversed score has AUC 1 - AUC; the bootstrap CI contains the point estimate", abs(m["B3"]["auc"] - brute) < 1e-12 and abs(m["BR"]["auc"] - (1 - brute)) < 1e-12 and m["B3"]["lo"] <= m["B3"]["auc"] <= m["B3"]["hi"])
    t("metrics(): fewer than 20 positives -> not ok (no AUC reported)", not metrics(sub.assign(y=0).assign(y=lambda x: (np.arange(len(x)) < 5).astype(int)), MODELS, 20, 1)["ok"])
    lines = []; d = toy_frame("progress_only"); fl = analyse(d, 40, 5, lines.append, "toy progress-only")
    own = metrics(d, MODELS, 20, 1)["FULL"]["auc"]
    t(f"planted PROGRESS-ONLY world: headline AUC high ({own:.3f}); F3b NO-INFO-BEYOND-PROGRESS is RAISED, while F3 as declared is NOT raised (it cannot tell: the documented mis-specification)", own > 0.85 and fl["F3b_no_info_beyond_progress"] is True and fl["F3_progress_only_AS_DECLARED_uninformative"] is False)
    lines = []; d2 = toy_frame("extra_info"); fl2 = analyse(d2, 40, 5, lines.append, "toy extra-info")
    t("planted EXTRA-INFORMATION world: F3b is NOT raised (FULL beats the progress-only baseline by > 0.02 in some stratum)", fl2["F3b_no_info_beyond_progress"] is False)
    # F1 population: add easy positives that graduate late (flagged late_grad) -> own AUC inflated vs common
    d3 = toy_frame("weak", seed=2); easy = d3.sample(2500, random_state=1).copy(); easy["y"] = 1; easy["BR"] = easy["B3"] = easy["FULL"] = 20.0; easy["late_grad"] = True; easy["mint"] = "e" + easy.mint; d3 = pd.concat([d3, easy], ignore_index=True)
    lines = []; fl3 = analyse(d3, 40, 5, lines.append, "toy population")
    t("planted EXTRA EASY POSITIVES that graduate before 180 s: own-population AUC exceeds the common-population AUC and F1 POPULATION-DRIVEN is RAISED", fl3["F1_population_driven"] is True)
    t("flags(): F2 raised iff ACTIVE FULL AUC < 0.80; F4 raised iff all - first > 0.02; F3 ignores strata with < 100 positives; missing inputs -> None",
      flags(0.95, 0.95, 0.79, [(200, 0.9, 0.9)], 0.95, 0.95)["F2_easy_negatives"] is True and flags(0.95, 0.95, 0.81, [(200, 0.9, 0.9)], 0.95, 0.95)["F2_easy_negatives"] is False and flags(0.95, 0.95, 0.9, [(200, 0.9, 0.9)], 0.92, 0.95)["F4_history_driven"] is True
      and flags(0.95, 0.95, 0.9, [(200, 0.9, 0.9)], 0.94, 0.95)["F4_history_driven"] is False and flags(0.95, 0.95, 0.9, [(50, 0.5, 0.5), (300, 0.7, 0.66)], 0.95, 0.95)["F3b_no_info_beyond_progress"] is False
      and flags(0.95, 0.95, 0.9, [(50, 0.9, 0.5)], 0.95, 0.95)["F3b_no_info_beyond_progress"] is None and flags(0.95, 0.95, 0.9, [(300, 0.7, 0.69)], 0.95, 0.95)["F3b_no_info_beyond_progress"] is True and flags(0.95, None, None, [], None, 0.95)["F1_population_driven"] is None)
    t("sfx(): t0 = 60 -> '' / '_v2'; t0 = 30 -> '_t0_30'; t0 = 180 with tag -> '_t0_180_v3' (variant files can never overwrite the pre-registered ones)", sfx(60) == "" and sfx(60, "_v2") == "_v2" and sfx(30) == "_t0_30" and sfx(180, "_v3") == "_t0_180_v3")
    nn = sum(1 for _, k in ok if k); print(f"SELF-TEST idea_pred_inflation: {nn}/{len(ok)} passed")
    for nm, k in ok: print(f"  [{'PASS' if k else 'FAIL'}] {nm}")
    sys.exit(0 if nn == len(ok) else 1)


def run(nboot, tag=""):
    t00 = time.time(); lines = []; t0s = T0S if tag == "" else [60]
    def out(s=""): print(s, flush=True); lines.append(str(s))
    out(f"INFLATION CHECKS INF1-INF4 / FLAGS F1-F4 (declared in out/idea_pred/PREREG.md before the t0 = 30/180 runs); saved one-shot test predictions, nothing refit; cluster bootstrap {nboot} replicates over creators (strata: {max(nboot // 2, 50)})")
    allfl = {}
    for cell in CELLS:
        out(f"\n==================== CELL {cell} ====================")
        for t0 in t0s:
            if not os.path.exists(f"{OUT}/test_predictions_{cell}{sfx(t0, tag)}.parquet"): out(f"  t0 = {t0}: predictions missing"); continue
            allfl[(cell, t0)] = analyse(load(t0, cell, tag), nboot, 7, out, f"{cell}, t0 = {t0} s{', variant ' + tag[1:] if tag else ''}")
    out("\n==================== SUMMARY OF FLAGS ====================")
    for (cell, t0), fl in allfl.items(): out(f"  {cell:<8} t0 {t0:>3}: " + "; ".join(f"{k.split('_')[0]} {'RAISED' if v else ('no' if v is False else 'n/a')}" for k, v in fl.items()))
    out(f"[done] {time.time() - t00:.0f}s"); open(f"{OUT}/inflation_checks_output{tag}.txt", "w").write("\n".join(lines) + "\n")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--self-test", action="store_true"); ap.add_argument("--run", action="store_true"); ap.add_argument("--nboot", type=int, default=200); ap.add_argument("--variant", default="v1", choices=["v1", "v2", "v3"]); a = ap.parse_args()
    if a.self_test: self_test()
    if a.run: run(a.nboot, "" if a.variant == "v1" else f"_{a.variant}")
