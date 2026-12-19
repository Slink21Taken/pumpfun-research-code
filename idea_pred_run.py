#!/usr/bin/env python3
"""
idea_pred_run.py -- Part 3 pipeline (pre-registered in out/idea_pred/PREREG.md, incl. CORRECTION 1 and implementation details I1-I10).
STAGE 'val'  : loads ONLY launches before the TEST start, fits baselines/ridge/trees on TRAIN, chooses hyper-parameters on VALIDATION, writes the FROZEN choices to chosen_<cell>.json. The test rows are never loaded.
STAGE 'final': reads the frozen choices, refits on embargoed TRAIN+VALIDATION, scores TEST once, runs negative controls, bootstrap CIs and the pre-registered verdict.
Cells: primary (non-mayhem, Y_grad) | reach (non-mayhem, Y_reach) | mayhem (mayhem only, Y_grad) | pooled (all, Y_grad, mayhem feature, extra baseline BM).
Usage: python idea_pred_run.py --self-test | --stage val|final --cell primary [--nboot 400] [--t0 60]
"""
import argparse, json, os, sys, time
import numpy as np, pandas as pd
from scipy import stats
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import idea_pred_lib as L

OUT = "out/idea_pred"
CUT_TRAIN = pd.Timestamp("2026-09-17", tz="UTC"); CUT_TEST = pd.Timestamp("2026-09-27", tz="UTC"); EMB = pd.Timedelta(hours=6)
CFG = dict(lams=[1.0, 10.0, 100.0, 1e3, 1e4], depths=[3, 5], lr=0.1, n_trees=300, patience=20, min_hess=50.0, l2=1.0, nb=64, nsample=400_000, seed=7)
T0 = 60      # prediction time in seconds; set from --t0 in __main__.  Artifacts of t0 != 60 get the suffix _t0_<T0> so the t0 = 60 files are never overwritten


TAG = ""     # feature variant tag ("" = pre-registered pipeline v1, "_v2", "_v3"); set from --variant


def sfx(): return ("" if T0 == 60 else f"_t0_{T0}") + TAG


CELLS = {"primary": dict(target="y_grad", mayhem=False), "reach": dict(target="y_reach", mayhem=False), "mayhem": dict(target="y_grad", mayhem=True), "pooled": dict(target="y_grad", mayhem=None)}


def split_masks(t):
    return (t < CUT_TRAIN - EMB).values, ((t >= CUT_TRAIN) & (t < CUT_TEST - EMB)).values, (t >= CUT_TEST).values


REAL_CUT_TEST = CUT_TEST


def cell_frame(df, cell, stage, rehearsal=False):
    c = CELLS[cell]; m = ~df.grad_by_t0.astype(bool)
    if c["mayhem"] is not None: m &= (df.mayhem.astype(bool) == c["mayhem"])
    d = df[m].copy()
    if stage == "val": d = d[d.t < CUT_TEST]                    # the test rows are not even loaded in stage val
    if rehearsal: d = d[d.t < REAL_CUT_TEST]                    # rehearsal: the REAL test rows are never loaded in either stage
    return d.reset_index(drop=True)


# ------------------------------------------------------------------ stage val: choose and freeze
def stage_val(d, cell, cfg, out, outdir=OUT):
    c = CELLS[cell]; pooled = c["mayhem"] is None; trm, vam, _ = split_masks(d.t); tr, va = d[trm], d[vam]; ytr, yva = tr[c["target"]].values.astype(float), va[c["target"]].values.astype(float); one = np.ones(len(va))
    out(f"[VAL] cell {cell}: target {c['target']}; TRAIN {len(tr):,} launches ({int(ytr.sum()):,} positives, rate {ytr.mean():.5f}); VALIDATION {len(va):,} ({int(yva.sum()):,} positives, rate {yva.mean():.5f})")
    fb = L.FeatureBuilder().fit(tr); chosen = {"cell": cell, "ridge": {}, "val_logloss": {}, "n_train": len(tr), "n_val": len(va)}
    p0 = np.full(len(va), ytr.mean()); chosen["val_logloss"]["B0"] = L.logloss(p0, yva, one); out(f"  B0 constant: val log-loss {chosen['val_logloss']['B0']:.5f}  val AUC 0.5")
    kinds = ["B1", "B2", "B3", "FULL"] + (["BM"] if pooled else [])
    for kind in kinds:
        names = fb.names(kind, pooled); Xtr, Xva = fb.transform(tr, names), fb.transform(va, names); best = None; row = []
        for lam in cfg["lams"]:
            b = L.ridge_logit(Xtr, ytr, lam); p = L.ridge_predict(b, Xva); ll = L.logloss(p, yva, one); row.append(f"lam {lam:g}: {ll:.5f}")
            if best is None or ll < best[0]: best = (ll, lam, L.Ev(p, yva).auc(one))
        chosen["ridge"][kind] = best[1]; chosen["val_logloss"][f"ridge_{kind}"] = best[0]; out(f"  ridge {kind:<4} ({len(names)} features): " + "; ".join(row) + f"  -> lam {best[1]:g}, val log-loss {best[0]:.5f}, val AUC {best[2]:.4f}")
    names = fb.names("FULL", pooled); rng = np.random.default_rng(cfg["seed"]); idx = rng.choice(len(tr), size=min(cfg["nsample"], len(tr)), replace=False); Xs = fb.transform(tr.iloc[idx], names); ys = ytr[idx]; ed = L.make_bins(Xs, cfg["nb"]); Xb = L.apply_bins(Xs, ed); Xbv = L.apply_bins(fb.transform(va, names), ed)
    bestT = None
    for depth in cfg["depths"]:
        t00 = time.time(); m = L.GBDT(depth=depth, lr=cfg["lr"], n_trees=cfg["n_trees"], patience=cfg["patience"], min_hess=cfg["min_hess"], l2=cfg["l2"], nb=cfg["nb"]).fit(Xb, ys, Xbv, yva)
        ll = m.val_hist[m.best_n - 1]; auc = L.Ev(m.predict(Xbv, m.best_n), yva).auc(one); out(f"  trees depth {depth}: best n_trees {m.best_n} of {len(m.val_hist)} grown, val log-loss {ll:.5f}, val AUC {auc:.4f}  ({time.time() - t00:.0f}s)")
        chosen["val_logloss"][f"trees_d{depth}"] = ll
        if bestT is None or ll < bestT[0]: bestT = (ll, depth, m.best_n)
    chosen["trees"] = {"depth": bestT[1], "n_trees": bestT[2], "val_logloss": bestT[0]}; rl = chosen["val_logloss"]["ridge_FULL"]
    chosen["full_type"] = "trees" if bestT[0] < rl else "ridge"; chosen["val_logloss"]["FULL"] = min(bestT[0], rl)
    out(f"  FULL = {chosen['full_type']} (val log-loss trees {bestT[0]:.5f} vs ridge {rl:.5f}); B3 ridge val log-loss {chosen['val_logloss']['ridge_B3']:.5f}; B0 {chosen['val_logloss']['B0']:.5f}")
    os.makedirs(outdir, exist_ok=True); json.dump(chosen, open(f"{outdir}/chosen_{cell}{sfx()}.json", "w"), indent=1); out(f"  frozen choices written to {outdir}/chosen_{cell}{sfx()}.json")
    return chosen


# ------------------------------------------------------------------ stage final helpers
def refit_predict(trva, te, chosen, cell, cfg, target):
    c = CELLS[cell]; pooled = c["mayhem"] is None; y = trva[target].values.astype(float); preds = {"B0": np.full(len(te), y.mean())}; fb = L.FeatureBuilder().fit(trva); coefs = {}
    kinds = ["B1", "B2", "B3"] + (["BM"] if pooled else []) + (["FULL"] if chosen["full_type"] == "ridge" or True else [])
    for kind in kinds:
        names = fb.names(kind, pooled); b = L.ridge_logit(fb.transform(trva, names), y, chosen["ridge"][kind]); preds[("ridge_FULL" if kind == "FULL" else kind)] = L.ridge_predict(b, fb.transform(te, names)); coefs[kind] = (names, b)
    nr = ["e_real_sol", "e_has_trade"]; preds["BR"] = L.ridge_predict(L.ridge_logit(fb.transform(trva, nr), y, 10.0), fb.transform(te, nr))      # POST-HOC DESCRIPTIVE baseline (declared before the test run): curve progress only; excluded from every decision rule
    names = fb.names("FULL", pooled); rng = np.random.default_rng(cfg["seed"]); idx = rng.choice(len(trva), size=min(cfg["nsample"], len(trva)), replace=False); Xs = fb.transform(trva.iloc[idx], names); ed = L.make_bins(Xs, cfg["nb"])
    m = L.GBDT(depth=chosen["trees"]["depth"], lr=cfg["lr"], n_trees=chosen["trees"]["n_trees"], patience=10**9, min_hess=cfg["min_hess"], l2=cfg["l2"], nb=cfg["nb"]).fit(L.apply_bins(Xs, ed), y[idx]); preds["trees_FULL"] = m.predict(L.apply_bins(fb.transform(te, names), ed))
    preds["FULL"] = preds["trees_FULL"] if chosen["full_type"] == "trees" else preds["ridge_FULL"]
    return preds, dict(fb=fb, coefs=coefs, gbdt=m, names=names)


def perm_null(score, y, day_codes, nperm, seed):
    rk = stats.rankdata(score); n1 = int(y.sum()); n0 = len(y) - n1; rng = np.random.default_rng(seed); order = np.argsort(day_codes, kind="stable"); dc = day_codes[order]; cuts = np.r_[0, np.flatnonzero(np.diff(dc)) + 1, len(dc)]; ys = y[order].astype(float); rks = rk[order]; res = []
    for _ in range(nperm):
        yp = ys.copy()
        for a, b in zip(cuts[:-1], cuts[1:]): yp[a:b] = yp[a:b][rng.permutation(b - a)]
        res.append((rks[yp == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))
    obs = (rks[ys == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0); return obs, np.array(res)


def evaluate(te, y, preds, models, nboot, seed, codes):
    """Point estimates and cluster-bootstrap (resampling creators, FIXED predictions) for every model."""
    n = len(y); one = np.ones(n); C = int(codes.max()) + 1; evs = {m: L.Ev(preds[m], y) for m in models}; base = y.mean(); P = {}
    for m in models:
        p = preds[m]; a, b = L.calibration(p, y); P[m] = dict(auc=evs[m].auc(one), ap=evs[m].ap(one), ll=L.logloss(p, y, one), brier=L.brier(p, y, one), cal_a=a, cal_b=b, **{f"prec{q}": evs[m].top_prec(one, q / 100) for q in (1, 5, 10)})
    loss = {m: -(y * np.log(np.clip(preds[m], 1e-12, 1)) + (1 - y) * np.log(np.clip(1 - preds[m], 1e-12, 1))) for m in models}; sq = {m: (preds[m] - y) ** 2 for m in models}
    rng = np.random.default_rng(seed); B = {m: {k: [] for k in ("auc", "ap", "ll", "brier", "prec1", "prec5", "prec10")} for m in models}; calB = []
    for r in range(nboot):
        w = L.cluster_weights(codes, C, rng); sw = w.sum()
        for m in models:
            e = evs[m]; B[m]["auc"].append(e.auc(w)); B[m]["ap"].append(e.ap(w)); B[m]["ll"].append(float(w @ loss[m] / sw)); B[m]["brier"].append(float(w @ sq[m] / sw))
            for q in (1, 5, 10): B[m][f"prec{q}"].append(e.top_prec(w, q / 100))
        if "FULL" in models: calB.append(L.calibration(preds["FULL"], y, w))
    CI = {m: {k: tuple(np.percentile(v, [2.5, 97.5])) for k, v in B[m].items()} for m in models}
    def diff(a, bm, k): d = np.array(B[a][k]) - np.array(B[bm][k]); return P[a][k] - P[bm][k], tuple(np.percentile(d, [2.5, 97.5]))
    D = {}
    for a, bm in (("FULL", "B3"), ("B3", "B2"), ("B2", "B0"), ("B3", "B0"), ("FULL", "BR"), ("B3", "BR")):
        if a in models and bm in models: D[f"{a}-{bm}"] = {k: diff(a, bm, k) for k in ("auc", "ap", "ll")}
    calCI = (tuple(np.percentile([c[0] for c in calB], [2.5, 97.5])), tuple(np.percentile([c[1] for c in calB], [2.5, 97.5]))) if calB else None
    return P, CI, D, calCI, base


def verdict(res):
    """res: dict with d1_diff, d1_lo, d2_hi, blocks_full_gt (list of bool), nc1_auc, nc2, nc4, npos, b3_b0_diff, b3_b0_lo, cal_slope."""
    d1 = res["d1_diff"] >= 0.02 and res["d1_lo"] > 0; d2 = res["d2_diff"] < 0 and res["d2_hi"] < 0; bl = res["blocks_full_gt"]; d3 = len(bl) >= 3 and (sum(bl) / len(bl)) >= 0.75
    d4 = abs(res["nc1_auc"] - 0.5) <= 0.01 and res["nc2"] and res["nc4"]; d5 = res["npos"] >= 1000; flags = dict(D1=d1, D2=d2, D3=d3, D4=d4, D5=d5)
    if not d4: lab = "INVALID RUN (negative control / integrity check failed)"
    elif d1 and d2 and d3 and d5: lab = "VALIDATED OUT-OF-TIME PREDICTIVE SIGNAL BEYOND SIMPLE BASELINES"
    elif not d5: lab = "NO OUT-OF-TIME SIGNAL ESTABLISHED (underpowered: fewer than 1,000 test positives)"
    elif res["b3_b0_diff"] >= 0.05 and res["b3_b0_lo"] > 0: lab = "PREDICTIVE, BUT NOT BEYOND THE SIMPLE BASELINE"
    elif res["b3_b0_diff"] < 0.02 or res["b3_b0_lo"] <= 0: lab = "NO OUT-OF-TIME SIGNAL ESTABLISHED"
    else: lab = "OUTSIDE THE PRE-REGISTERED RULE (AUC(B3)-AUC(B0) in [0.02, 0.05) with CI excluding 0): weak ranking signal, reported without a label"
    if lab.startswith(("VALIDATED", "PREDICTIVE")) and not (0.8 <= res["cal_slope"] <= 1.25): lab += "; RANKING ONLY, RECALIBRATION NEEDED"
    return lab, flags


def stage_final(d, cell, cfg, out, nboot, outdir=OUT, audit_ok=None, run_nc=True):
    c = CELLS[cell]; target = c["target"]; chosen = json.load(open(f"{outdir}/chosen_{cell}{sfx()}.json")); trm, vam, tem = split_masks(d.t); trva = d[trm | vam]; te = d[tem].reset_index(drop=True); y = te[target].values.astype(float)
    out(f"[FINAL] cell {cell}: target {target}; refit set TRAIN+VALIDATION {len(trva):,} ({int(trva[target].sum()):,} positives); TEST {len(te):,} launches, {int(y.sum()):,} positives (rate {y.mean():.5f}), creators {te.creator.nunique():,}; test t {te.t.min()} .. {te.t.max()}")
    out(f"  FROZEN choices: FULL = {chosen['full_type']}; trees depth {chosen['trees']['depth']}, {chosen['trees']['n_trees']} trees; ridge lambda {chosen['ridge']}")
    # NC4
    tr_only = d[trm]; va_only = d[vam]; nc4 = (tr_only.t.max() + pd.Timedelta(hours=6) <= va_only.t.min()) and (va_only.t.max() + pd.Timedelta(hours=6) <= te.t.min()) and not (set(tr_only.mint) & set(va_only.mint)) and not (set(trva.mint) & set(te.mint))
    out(f"  NC4 separation: max TRAIN t {tr_only.t.max()} + 6 h <= min VALIDATION t {va_only.t.min()}; max VALIDATION t {va_only.t.max()} + 6 h <= min TEST t {te.t.min()}; no shared launch ids -> {'PASS' if nc4 else 'FAIL'}")
    preds, art = refit_predict(trva, te, chosen, cell, cfg, target); models = ["B0", "B1", "B2", "B3", "FULL"] + (["BM"] if "BM" in preds else []) + (["BR"] if "BR" in preds else []); codes = pd.factorize(te.creator)[0]
    P, CI, D, calCI, base = evaluate(te, y, preds, models, nboot, cfg["seed"], codes)
    out(f"\n  TEST RESULTS ({nboot} cluster-bootstrap replicates over {int(codes.max()) + 1:,} creators, fixed predictions); base rate {base:.5f}")
    out(f"  {'model':<6} {'AUC':>7} {'[95% CI]':>17} {'AP':>8} {'logloss':>9} {'[95% CI]':>19} {'Brier*1e3':>10} {'cal.int':>8} {'cal.slope':>9} {'top1% prec (lift)':>19} {'top5% prec (lift)':>19} {'top10% prec (lift)':>19}")
    for m in models:
        r = P[m]; ci = CI[m]; out(f"  {m:<6} {r['auc']:7.4f} [{ci['auc'][0]:.4f},{ci['auc'][1]:.4f}] {r['ap']:8.5f} {r['ll']:9.5f} [{ci['ll'][0]:.5f},{ci['ll'][1]:.5f}] {r['brier'] * 1e3:10.4f} {r['cal_a']:8.3f} {r['cal_b']:9.3f} " + " ".join(f"{r[f'prec{q}']:9.5f} ({r[f'prec{q}'] / base:5.1f}x)" for q in (1, 5, 10)))
    if calCI: out(f"  FULL calibration CI: intercept [{calCI[0][0]:.3f}, {calCI[0][1]:.3f}], slope [{calCI[1][0]:.3f}, {calCI[1][1]:.3f}]")
    out("  paired differences (point; 95% cluster-bootstrap CI):")
    for k, v in D.items(): out(f"    {k:<9} AUC {v['auc'][0]:+.4f} [{v['auc'][1][0]:+.4f},{v['auc'][1][1]:+.4f}]   AP {v['ap'][0]:+.5f} [{v['ap'][1][0]:+.5f},{v['ap'][1][1]:+.5f}]   logloss {v['ll'][0]:+.5f} [{v['ll'][1][0]:+.5f},{v['ll'][1][1]:+.5f}]")
    # stability: blocks and weeks
    t = te.t; blocks = []; out("  STABILITY (point AUC, FULL vs B3):")
    for i in range(3):
        a, b = CUT_TEST + pd.Timedelta(hours=84 * i), CUT_TEST + pd.Timedelta(hours=84 * (i + 1)); mk = ((t >= a) & (t < b)).values; yy = y[mk]
        if yy.sum() < 5: blocks.append(None); out(f"    block {i + 1} [{a:%m-%d %H:%M}, {b:%m-%d %H:%M}): too few positives"); continue
        af = L.Ev(preds["FULL"][mk], yy).auc(np.ones(mk.sum())); ab = L.Ev(preds["B3"][mk], yy).auc(np.ones(mk.sum())); blocks.append(af > ab)
        out(f"    block {i + 1} [{a:%m-%d %H:%M}, {b:%m-%d %H:%M}): n {mk.sum():,}, positives {int(yy.sum())}: FULL {af:.4f} vs B3 {ab:.4f} (diff {af - ab:+.4f}) -> FULL higher: {af > ab}")
    for w, (a, b) in enumerate([(CUT_TEST, CUT_TEST + pd.Timedelta(days=7)), (CUT_TEST + pd.Timedelta(days=7), t.max() + pd.Timedelta(seconds=1))]):
        mk = ((t >= a) & (t < b)).values; yy = y[mk]
        if yy.sum() >= 5: af = L.Ev(preds["FULL"][mk], yy).auc(np.ones(mk.sum())); ab = L.Ev(preds["B3"][mk], yy).auc(np.ones(mk.sum())); out(f"    week {w + 1} [{a:%m-%d}, {b:%m-%d}): n {mk.sum():,}, positives {int(yy.sum())}: FULL {af:.4f} vs B3 {ab:.4f}")
    # NC1 placebo and NC3 permutation
    nc1_auc = np.nan
    if run_nc:
        trm_df = trva; pf = L.FeatureBuilder().fit(trva); names = pf.names("FULL", cell == "pooled"); Xtr = pf.transform(trva, names); yp = trva["y_placebo"].values.astype(float); lam = chosen["ridge"]["FULL"]
        bp = L.ridge_logit(Xtr, yp, lam); sp = L.ridge_predict(bp, pf.transform(te, names)); nc1_auc = L.Ev(sp, te["y_placebo"].values.astype(float)).auc(np.ones(len(te)))
        out(f"\n  NC1 placebo target (creation-slot parity), same ridge FULL pipeline: test AUC {nc1_auc:.4f} (must be within 0.5 +/- 0.01) -> {'PASS' if abs(nc1_auc - 0.5) <= 0.01 else 'FAIL'}")
        dcode = pd.factorize(te.t.dt.floor("D"))[0]; obs, null = perm_null(preds["FULL"], y.astype(int), dcode, 200, cfg["seed"]); pv = (1 + (null >= obs).sum()) / (1 + len(null))
        out(f"  NC3 label permutation within {int(dcode.max()) + 1} creation-day blocks (200): observed FULL AUC {obs:.4f}; null mean {null.mean():.4f} sd {null.std():.4f} max {null.max():.4f}; one-sided p = {pv:.4f}")
    if audit_ok is None:
        fs_ = [f"{outdir}/audit_run_output_t0_{T0}{TAG}.txt", f"{outdir}/audit_run_output_t0_{T0}{TAG}_seed8.txt"]; audit_ok = all(os.path.exists(f_) and "RESULT NC2: PASS" in open(f_).read() for f_ in fs_)       # both audit samples (seed 7 and seed 8) must pass
    out(f"  NC2 leakage audit (idea_pred_audit.py, 300 launches): {'PASS' if audit_ok else 'NOT PASSED / NOT FOUND'}")
    # verdict (primary rules; applied to every cell but only the primary one is a labelled result)
    res = dict(d1_diff=D["FULL-B3"]["auc"][0], d1_lo=D["FULL-B3"]["auc"][1][0], d2_diff=D["FULL-B3"]["ll"][0], d2_hi=D["FULL-B3"]["ll"][1][1], blocks_full_gt=[b for b in blocks if b is not None], nc1_auc=nc1_auc if run_nc else 0.5, nc2=bool(audit_ok), nc4=bool(nc4),
               npos=int(y.sum()), b3_b0_diff=D["B3-B0"]["auc"][0], b3_b0_lo=D["B3-B0"]["auc"][1][0], cal_slope=P["FULL"]["cal_b"])
    lab, flags = verdict(res); out(f"\n  DECISION INPUTS: {json.dumps({k: (round(v, 5) if isinstance(v, float) else v) for k, v in res.items()})}")
    out(f"  CONDITIONS: " + "; ".join(f"{k} {'met' if v else 'NOT met'}" for k, v in flags.items()))
    out(f"  VERDICT ({'PRE-REGISTERED PRIMARY CELL' if cell == 'primary' else 'SECONDARY CELL: the primary rule applied MECHANICALLY for description only; NOT a labelled result and not used to rescue the primary'}): {lab}")
    # E1 / E2 (primary only, descriptive)
    if cell == "primary":
        s = preds["FULL"]; top = s >= np.quantile(s, 0.95); ok = (te.n_tr > 0).values & te.last_price0.notna().values; chg = np.where(te.price_1h.notna(), np.log(te.price_1h.fillna(1) / te.last_price0.fillna(1)), 0.0)
        e1 = chg[ok & top].mean() - chg[ok & ~top].mean(); rng = np.random.default_rng(cfg["seed"]); bs = []; Cn = int(codes.max()) + 1
        for _ in range(min(nboot, 400)):
            w = L.cluster_weights(codes, Cn, rng); a_ = ok & top; b_ = ok & ~top; bs.append(np.sum(w[a_] * chg[a_]) / np.sum(w[a_]) - np.sum(w[b_] * chg[b_]) / np.sum(w[b_]))
        out(f"\n  E1 (EXPLORATORY, NOT A STRATEGY RETURN): mean log change of the marginal curve price from t0 to t0+1h, top 5% of FULL scores minus the rest: {e1:+.4f} (95% CI [{np.percentile(bs, 2.5):+.4f}, {np.percentile(bs, 97.5):+.4f}]); top5% n = {int((ok & top).sum()):,}")
        nm = art["names"]; bF = art["coefs"]["FULL"][1] if "FULL" in art["coefs"] else None
        if bF is not None:
            o = np.argsort(-np.abs(bF[1:]))[:12]; out("  E2 ridge FULL |standardised coef| top 12: " + ", ".join(f"{art['coefs']['FULL'][0][i]} {bF[1 + i]:+.3f}" for i in o))
        imp = art["gbdt"].importance(len(nm)); o = np.argsort(-imp)[:12]; out("  E2 trees split counts top 12: " + ", ".join(f"{nm[i]} {int(imp[i])}" for i in o))
    os.makedirs(outdir, exist_ok=True); pd.DataFrame({k: v for k, v in preds.items()} | {"y": y, "mint": te.mint.values, "t": te.t.values}).to_parquet(f"{outdir}/test_predictions_{cell}{sfx()}.parquet")
    return lab, res, flags, P, D


# ------------------------------------------------------------------ synthetic data for the end-to-end self-test
def synth(n, seed, signal):
    r = np.random.default_rng(seed); t = pd.Timestamp("2026-08-23", tz="UTC") + pd.to_timedelta(r.random(n) * (45.7 * 86400), unit="s"); C = max(n // 8, 50)
    d = pd.DataFrame({"mint": [f"m{i}" for i in range(n)], "creator": [f"c{i}" for i in r.integers(0, C, n)], "t": t, "mayhem": r.random(n) < 0.25, "token22": r.random(n) < 0.1, "vsol0": 30e9 + r.integers(0, 3, n) * 1e9, "vtok0": 1.07e15, "namelen": r.integers(2, 30, n),
                      "symlen": r.integers(2, 8, n), "host": r.choice(["a", "b", "c", "d"], n), "n_prev": r.integers(0, 50, n), "n_prev_24h": r.integers(0, 5, n), "hrs_since_last": np.where(r.random(n) < 0.2, np.nan, r.random(n) * 100),
                      "sg": r.integers(0, 2, n), "nk1": 3, "sr": r.integers(0, 3, n), "nk2": 4, "sm": r.integers(0, 3, n), "n_tr": r.integers(0, 60, n), "n_buy": r.integers(0, 30, n), "n_sell": r.integers(0, 20, n), "n_traders": r.integers(0, 20, n),
                      "buy_sol": r.random(n) * 10, "sell_sol": r.random(n), "dev_buy_sol": r.random(n), "n_nc_buyers": r.integers(0, 15, n), "top1_share": r.random(n), "same_slot_share": r.random(n), "price_ratio_ln": r.normal(size=n) * 0.2, "real_sol": r.random(n) * 3,
                      "first_delay": r.integers(0, 60, n), "first_cfb": r.choice([30, 100, 300], n), "m_launches": r.integers(100, 900, n), "m_buys": r.integers(1000, 9000, n), "m_grads": r.integers(0, 40, n), "valid_o1": True, "valid_o23": True,
                      "grad6": (r.random(n) < 0.03).astype(int), "reach10": (r.random(n) < 0.4).astype(int), "last_price0": np.exp(r.normal(size=n) * 0.1), "price_1h": np.where(r.random(n) < 0.3, np.nan, np.exp(r.normal(size=n) * 0.2)),
                      "grad_by_t0": False, "y_reach": 0})
    z = {"null": np.zeros(n), "b3": 1.1 * np.log1p(d.n_traders.values) - 2.2, "full": 2.6 * ((d.top1_share.values > 0.6) & (d.same_slot_share.values > 0.6)) - 0.5 * np.log1p(d.n_traders.values) * 0 + 0.0}[signal if signal != "leak" else "null"] - 3.0 * (signal != "b3")
    d["y_grad"] = (r.random(n) < L.sigmoid(z)).astype(int); d["y_placebo"] = (r.random(n) < 0.5).astype(int)
    if signal == "leak": d["y_placebo"] = (np.round(d.e_log_trades_proxy if False else np.log1p(d.n_tr)).astype(int) % 2)          # a feature (n_tr) that determines the placebo target: NC1 must catch this
    d["slot"] = np.arange(n); return d


def self_test():
    ok = []; t = lambda nm, c: ok.append((nm, bool(c)))
    base = dict(d1_diff=0.03, d1_lo=0.01, d2_diff=-0.002, d2_hi=-0.0005, blocks_full_gt=[True, True, True], nc1_auc=0.5003, nc2=True, nc4=True, npos=2500, b3_b0_diff=0.2, b3_b0_lo=0.19, cal_slope=1.0)
    t("verdict logic: all conditions met -> VALIDATED", verdict(base)[0].startswith("VALIDATED"))
    t("verdict logic: D1 lower bound <= 0 -> PREDICTIVE BUT NOT BEYOND; two of three blocks -> not VALIDATED; placebo AUC 0.53 -> INVALID RUN; 600 positives -> underpowered; B3-B0 0.01 -> NO SIGNAL; B3-B0 0.03 -> outside the rule",
      verdict(base | dict(d1_lo=-0.001))[0].startswith("PREDICTIVE, BUT NOT") and not verdict(base | dict(blocks_full_gt=[True, True, False]))[0].startswith("VALIDATED") and verdict(base | dict(nc1_auc=0.53))[0].startswith("INVALID")
      and "underpowered" in verdict(base | dict(npos=600))[0] and verdict(base | dict(d1_diff=0.0, d1_lo=-0.01, b3_b0_diff=0.01, b3_b0_lo=0.0))[0] == "NO OUT-OF-TIME SIGNAL ESTABLISHED" and verdict(base | dict(d1_lo=-0.01, b3_b0_diff=0.03, b3_b0_lo=0.02))[0].startswith("OUTSIDE"))
    t("verdict logic: a slope outside [0.8, 1.25] adds the RANKING ONLY qualifier", "RANKING ONLY" in verdict(base | dict(cal_slope=0.6))[0] and "RANKING ONLY" not in verdict(base)[0])
    tm = pd.Series(pd.to_datetime(["2026-09-16 17:59:59", "2026-09-16 18:00:00", "2026-09-17 00:00:00", "2026-09-26 17:59:59", "2026-09-26 18:00:00", "2026-09-27 00:00:00"], utc=True)); a, b, c = split_masks(tm)
    t("split + embargo at the boundaries: 09-16 17:59:59 TRAIN; 09-16 18:00 dropped; 09-17 00:00 VALIDATION; 09-26 17:59:59 VALIDATION; 09-26 18:00 dropped; 09-27 00:00 TEST", a.tolist() == [True, False, False, False, False, False] and b.tolist() == [False, False, True, True, False, False] and c.tolist() == [False] * 5 + [True])
    r = np.random.default_rng(2); sc = r.normal(size=5000); yy = (r.random(5000) < L.sigmoid(1.0 * sc - 2)).astype(int); day = r.integers(0, 10, 5000); obs, nl = perm_null(sc, yy, day, 100, 7)
    t(f"permutation null: observed AUC {obs:.3f} is far above the null (mean {nl.mean():.3f}, max {nl.max():.3f}); the null is centred at 0.5", obs > nl.max() + 0.03 and abs(nl.mean() - 0.5) < 0.01)
    tu = pd.Series(pd.date_range("2026-09-27 05:00", periods=72, freq="h", tz="UTC")); tu = tu.astype("datetime64[us, UTC]"); t("NC3 day blocks from microsecond-unit timestamps: 72 hourly rows starting 05:00 -> 4 blocks (19 + 24 + 24 + 5 rows)", pd.factorize(tu.dt.floor("D"))[0].max() + 1 == 4 and sorted(np.bincount(pd.factorize(tu.dt.floor("D"))[0]).tolist()) == [5, 19, 24, 24])
    cfg = dict(CFG, lams=[1.0, 100.0], depths=[3], n_trees=60, patience=8, min_hess=5.0, nsample=40_000, nb=32); import tempfile
    for sig, expect in (("full", "VALIDATED"), ("b3", "PREDICTIVE, BUT NOT"), ("null", "NO OUT-OF-TIME SIGNAL"), ("leak", "INVALID")):
        d = synth(160_000, 11, sig); d["y_grad"] = d["y_grad"].astype(int); tmp = tempfile.mkdtemp(); lines = []; dd = cell_frame(d, "primary", "val")
        assert dd.t.max() < CUT_TEST, "stage val loaded test rows"
        stage_val(dd, "primary", cfg, lines.append, outdir=tmp); df_ = cell_frame(d, "primary", "final"); lab, res, flags, P, D = stage_final(df_, "primary", cfg, lines.append, 40, outdir=tmp, audit_ok=True)
        t(f"end-to-end synthetic '{sig}' (160k launches, planted truth): verdict starts with '{expect}' -> got '{lab[:60]}' (FULL-B3 AUC {D['FULL-B3']['auc'][0]:+.3f}, B3-B0 {D['B3-B0']['auc'][0]:+.3f}, NC1 {res['nc1_auc']:.3f}, blocks {res['blocks_full_gt']})", lab.startswith(expect))
    nn = sum(1 for _, k in ok if k); print(f"SELF-TEST idea_pred_run: {nn}/{len(ok)} passed")
    for nm, k in ok: print(f"  [{'PASS' if k else 'FAIL'}] {nm}")
    sys.exit(0 if nn == len(ok) else 1)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--self-test", action="store_true"); ap.add_argument("--stage", choices=["val", "final"]); ap.add_argument("--cell", default="primary", choices=list(CELLS)); ap.add_argument("--nboot", type=int, default=400); ap.add_argument("--t0", type=int, default=60); ap.add_argument("--rehearsal", action="store_true"); ap.add_argument("--variant", default="v1", choices=["v1", "v2", "v3"]); a = ap.parse_args()
    T0 = a.t0; TAG = "" if a.variant == "v1" else f"_{a.variant}"
    if a.self_test: self_test()
    if a.stage:
        OUTD = OUT
        if a.rehearsal: CUT_TRAIN = pd.Timestamp("2026-09-07", tz="UTC"); CUT_TEST = pd.Timestamp("2026-09-17", tz="UTC"); OUTD = f"{OUT}/rehearsal"; os.makedirs(OUTD, exist_ok=True)
        lines = []
        def out(s=""): print(s, flush=True); lines.append(str(s))
        t00 = time.time(); df = pd.read_parquet(f"{OUT}/features_t0_{a.t0}{TAG}.parquet"); d = cell_frame(df, a.cell, a.stage, a.rehearsal); out(f"IDEA_PRED RUN  stage {a.stage}  cell {a.cell}  t0 {a.t0}s  rows {len(d):,}  nboot {a.nboot}  {'REHEARSAL (cut-offs 09-07 / 09-17; real test rows not loaded)' if a.rehearsal else ''}")
        if a.stage == "val": stage_val(d, a.cell, CFG, out, outdir=OUTD)
        else: stage_final(d, a.cell, CFG, out, a.nboot, outdir=OUTD, run_nc=True, audit_ok=(True if a.rehearsal else None))
        out(f"[done] {time.time() - t00:.0f}s"); open(f"{OUTD}/run_output_{a.stage}_{a.cell}_t0_{a.t0}{TAG}.txt", "w").write("\n".join(lines) + "\n")
