#!/usr/bin/env python3
"""
imp06_c8_pred_baselines.py -- improvements.md C8: is 'FULL beyond B3' model class, mis-scaled progress, or creator-history memorisation?
SCORES ONLY TRAIN -> VALIDATION (the TEST window, scored nine times already, is never loaded: rows with t >= 2026-09-27 are dropped at read time).
HF check: the public dataset has no date_dir after 2026-10_d01-12 (listing fetched 2026-12-08), so there is NO never-scored window to test on.
Models (same numpy ridge / histogram-GBDT code as the pre-registered pipeline, same tuning budget: depth in {3,5}, early stopping on validation log-loss, nsample 250k):
  B3-ridge            (the pre-registered baseline)           B3-trees          (same features, trees: isolates MODEL CLASS)
  FULL-ridge          FULL-trees (pre-registered FULL)        FULLnoH-trees     (FULL without creator-history features)
  B3s-ridge/trees     B3 with curve progress measured as the SHARE OF CURVE TOKENS SOLD (1 - real_token_reserves/793.1e12) instead of real SOL
  FULLs-trees         FULL + token-share progress             BR / BRs  progress-only ridge (real_sol / token share)
Evaluated on all eligible validation launches and on FIRST-LAUNCH creators only (n_prev = 0).  Paired creator-cluster bootstrap (fixed predictions) for differences.
Output: out/improvements/imp06_c8_pred_baselines.txt
"""
import sys, os, time, json
os.environ.setdefault("OMP_NUM_THREADS", "2"); os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")
sys.path.insert(0, "."); sys.path.insert(0, "./improvements_diag")
import numpy as np, pandas as pd
import imp_common as C
import idea_pred_lib as L
import idea_pred_run as R

t = C.Tee("imp06_c8_pred_baselines")
CUT_TEST = R.CUT_TEST
feat = f"{C.PROJECT}/out/idea_pred/features_t0_60.parquet"
df = pd.read_parquet(feat, filters=[("t", "<", CUT_TEST)])
t.p(f"features loaded (rows with t < {CUT_TEST.date()} only): {len(df):,}; the TEST window is not loaded")

# ---------------------------------------------------------------- token-share progress at t0 (chunked scan, cached)
cache = f"{C.OUT}/pred_tokshare_t0_60.parquet"
if os.path.exists(cache):
    TS = pd.read_parquet(cache)
else:
    con = C.connect(mem="3GB", threads=3); trf = C.files("trade", "ALL"); parts = []; t0 = time.time()
    tmin, tmax = pd.Timestamp(df.t.min()), pd.Timestamp(df.t.max())
    ch = pd.date_range(tmin.floor("D"), tmax.ceil("D") + pd.Timedelta(days=2), freq="2D")
    m = df[["mint", "t"]].copy()
    for a, b in zip(ch[:-1], ch[1:]):
        s = m[(m.t >= a) & (m.t < b)]
        if not len(s): continue
        con.register("s_py", s); con.execute("CREATE OR REPLACE TABLE P AS SELECT mint, t FROM s_py")
        d_ = con.execute(f"""SELECT p.mint, arg_max(CAST(tr.real_token_reserves AS DOUBLE), tr.slot * 1000000 + coalesce(tr.tx_index, 0)) rtr,
            arg_max(CAST(tr.virtual_sol_reserves AS DOUBLE), tr.slot * 1000000 + coalesce(tr.tx_index, 0)) vsr
            FROM (SELECT mint, block_time, slot, tx_index, real_token_reserves, virtual_sol_reserves FROM read_parquet({trf!r}) WHERE block_time >= TIMESTAMPTZ '{a}' AND block_time <= TIMESTAMPTZ '{b + pd.Timedelta(minutes=2)}') tr
            JOIN P p ON tr.mint = p.mint WHERE tr.block_time <= p.t + INTERVAL 60 SECOND GROUP BY p.mint""").fetchdf()
        parts.append(d_)
    TS = pd.concat(parts, ignore_index=True); TS.to_parquet(cache); t.p(f"token-share scan done in {time.time() - t0:.0f}s")
df = df.merge(TS, on="mint", how="left")
df["tok_share"] = np.where((df.vsr > 0) & df.rtr.notna(), 1.0 - df.rtr / 793.1e12, 0.0)
df["tok_share"] = df.tok_share.clip(0, 1).fillna(0.0)
t.p(f"token-share progress: launches with an observed (non-zero-reserve) state at t0: {(df.vsr > 0).mean():.1%}; mean share sold (non-mayhem) {df[~df.mayhem & (df.vsr > 0)].tok_share.mean():.4f}, (mayhem) {df[df.mayhem & (df.vsr > 0)].tok_share.mean():.4f}")
cfg = dict(R.CFG); cfg["nsample"] = 250_000

def run_cell(cell):
    c = R.CELLS[cell]; d = R.cell_frame(df, cell, "val")
    trm, vam, _ = R.split_masks(d.t); tr, va = d[trm].reset_index(drop=True), d[vam].reset_index(drop=True)
    target = c["target"]; ytr, yva = tr[target].values.astype(float), va[target].values.astype(float); one = np.ones(len(va))
    t.p(f"\n[{cell}] target {target}; TRAIN {len(tr):,} ({int(ytr.sum()):,} pos, {ytr.mean():.5f}); VALIDATION {len(va):,} ({int(yva.sum()):,} pos, {yva.mean():.5f}); first-launch validation rows {(va.n_prev == 0).sum():,} ({int(yva[(va.n_prev == 0).values].sum())} pos)")
    fb = L.FeatureBuilder().fit(tr)
    mu_s, sd_s = tr.tok_share.mean(), max(tr.tok_share.std(), 1e-9)
    ext = lambda dd: ((dd.tok_share.values - mu_s) / sd_s)[:, None]
    nm = {"B3": fb.names("B3"), "FULL": fb.names("FULL")}
    noreal = lambda names: [n for n in names if n != "e_real_sol"]
    nohist = lambda names: [n for n in names if not n.startswith("h_")]
    spec = {  # name -> (feature names, add token share?, model)
        "B3-ridge": (nm["B3"], False, "ridge"), "B3-trees": (nm["B3"], False, "trees"),
        "B3s-ridge": (noreal(nm["B3"]), True, "ridge"), "B3s-trees": (noreal(nm["B3"]), True, "trees"),
        "FULL-ridge": (nm["FULL"], False, "ridge"), "FULL-trees": (nm["FULL"], False, "trees"),
        "FULLnoH-trees": (nohist(nm["FULL"]), False, "trees"), "FULLs-trees": (nm["FULL"], True, "trees"),
        "BR-ridge(real_sol)": (["e_real_sol", "e_has_trade"], False, "ridge"), "BRs-ridge(tok_share)": (["e_has_trade"], True, "ridge")}
    preds = {}; info = {}
    for name, (names, add, kind) in spec.items():
        Xtr, Xva = fb.transform(tr, names), fb.transform(va, names)
        if add: Xtr, Xva = np.c_[Xtr, ext(tr)], np.c_[Xva, ext(va)]
        t0 = time.time()
        if kind == "ridge":
            best = None
            for lam in cfg["lams"]:
                b = L.ridge_logit(Xtr, ytr, lam); p = L.ridge_predict(b, Xva); ll = L.logloss(p, yva, one)
                if best is None or ll < best[0]: best = (ll, lam, p)
            preds[name] = best[2]; info[name] = f"lam {best[1]:g}"
        else:
            rng = np.random.default_rng(cfg["seed"]); idx = rng.choice(len(tr), size=min(cfg["nsample"], len(tr)), replace=False)
            ed = L.make_bins(Xtr[idx], cfg["nb"]); Xb, Xbv = L.apply_bins(Xtr[idx], ed), L.apply_bins(Xva, ed); best = None
            for depth in cfg["depths"]:
                m = L.GBDT(depth=depth, lr=cfg["lr"], n_trees=cfg["n_trees"], patience=cfg["patience"], min_hess=cfg["min_hess"], l2=cfg["l2"], nb=cfg["nb"]).fit(Xb, ytr[idx], Xbv, yva)
                ll = m.val_hist[m.best_n - 1]
                if best is None or ll < best[0]: best = (ll, depth, m.predict(Xbv, m.best_n), m.best_n)
            preds[name] = best[2]; info[name] = f"depth {best[1]}, {best[3]} trees"
        t.p(f"  fitted {name:<22} ({len(names) + int(add):>2} features; {info[name]}; {time.time() - t0:.0f}s)")
    first = (va.n_prev == 0).values
    creators = pd.factorize(va.creator)[0]; nC = int(creators.max()) + 1
    rows = []
    for name, p in preds.items():
        e = L.Ev(p, yva); e1 = L.Ev(p[first], yva[first]) if first.sum() and yva[first].sum() else None
        rows.append(dict(model=name, val_AUC=e.auc(one), val_AP=e.ap(one), val_logloss=L.logloss(p, yva, one),
                         AUC_first_launch_creators=(e1.auc(np.ones(first.sum())) if e1 else np.nan), logloss_first_launch=(L.logloss(p[first], yva[first], np.ones(first.sum())) if first.sum() else np.nan)))
    T = pd.DataFrame(rows); T["delta_logloss_vs_B3-ridge"] = T.val_logloss - T.loc[T.model == "B3-ridge", "val_logloss"].iloc[0]
    t.p(f"\n[{cell}] VALIDATION results (the stored pipeline's val log-loss: " + ", ".join(f"{k} {v:.5f}" for k, v in json.load(open(f'{C.PROJECT}/out/idea_pred/chosen_{cell}.json'))["val_logloss"].items() if k in ("ridge_B3", "ridge_FULL", "FULL")) + ")")
    t.df(T)
    pairs = [("FULL-trees", "B3-ridge", "the pre-registered contrast (model class + features)"), ("B3-trees", "B3-ridge", "MODEL CLASS ONLY (same features)"),
             ("FULL-trees", "B3-trees", "FEATURES ONLY (same model class: trees)"), ("FULL-ridge", "B3-ridge", "features only, ridge"),
             ("FULLnoH-trees", "B3-trees", "FULL minus creator history vs B3-trees"), ("FULL-trees", "FULLnoH-trees", "value of creator history inside FULL"),
             ("B3s-ridge", "B3-ridge", "token-share instead of real SOL (ridge)"), ("B3s-trees", "B3-trees", "token-share instead of real SOL (trees)"),
             ("FULLs-trees", "B3s-trees", "FULL vs B3 when both use token-share progress (trees)"), ("BRs-ridge(tok_share)", "BR-ridge(real_sol)", "progress-only: token share vs real SOL")]
    rng = np.random.default_rng(11); B = 150; evs = {k: L.Ev(v, yva) for k, v in preds.items()}; eff = {k: L.Ev(v[first], yva[first]) for k, v in preds.items()} if yva[first].sum() > 0 else None
    cw = [L.cluster_weights(creators, nC, rng) for _ in range(B)]
    ll_vec = {k: -(yva * np.log(np.clip(v, 1e-12, 1)) + (1 - yva) * np.log(np.clip(1 - v, 1e-12, 1))) for k, v in preds.items()}
    out = []
    for a, b, desc in pairs:
        dA = [evs[a].auc(w) - evs[b].auc(w) for w in cw]; dL = [(w @ ll_vec[a] - w @ ll_vec[b]) / w.sum() for w in cw]
        out.append(dict(contrast=f"{a} - {b}", meaning=desc, dAUC=evs[a].auc(one) - evs[b].auc(one), AUC_lo=np.percentile(dA, 2.5), AUC_hi=np.percentile(dA, 97.5),
                        dLogLoss=L.logloss(preds[a], yva, one) - L.logloss(preds[b], yva, one), LL_lo=np.percentile(dL, 2.5), LL_hi=np.percentile(dL, 97.5)))
    O = pd.DataFrame(out); t.p(f"\n[{cell}] paired contrasts on VALIDATION (creator-cluster bootstrap {B} reps; negative dLogLoss = better)"); t.df(O)
    # strata (primary: the log said FULL is worse than progress-only inside >=10 SOL strata)
    va["pF"], va["pB"], va["pBR"] = preds["FULL-trees"], preds["B3-ridge"], preds["BRs-ridge(tok_share)"]
    return T, O, va, yva

res = {}
for cell in ("primary", "mayhem"):
    res[cell] = run_cell(cell)
Tm, Om = res["mayhem"][0], res["mayhem"][1]; Tp, Op = res["primary"][0], res["primary"][1]
def g(O, k): return O[O.contrast == k].iloc[0]
cl = g(Om, "B3-trees - B3-ridge"); ft = g(Om, "FULL-trees - B3-ridge"); fb_ = g(Om, "FULL-trees - B3-trees")
t.p(f"\nMAYHEM cell, VALIDATION: pre-registered contrast FULL-trees - B3-ridge dAUC {ft.dAUC:+.4f} dLogLoss {ft.dLogLoss:+.5f}; of which MODEL CLASS (B3-trees - B3-ridge) dAUC {cl.dAUC:+.4f} dLogLoss {cl.dLogLoss:+.5f}; FEATURES (FULL-trees - B3-trees) dAUC {fb_.dAUC:+.4f} dLogLoss {fb_.dLogLoss:+.5f}")
clp = g(Op, "B3-trees - B3-ridge"); ftp = g(Op, "FULL-trees - B3-ridge"); fbp = g(Op, "FULL-trees - B3-trees")
t.p(f"PRIMARY cell, VALIDATION: FULL-trees - B3-ridge dAUC {ftp.dAUC:+.4f} dLogLoss {ftp.dLogLoss:+.5f}; MODEL CLASS dAUC {clp.dAUC:+.4f} dLogLoss {clp.dLogLoss:+.5f}; FEATURES dAUC {fbp.dAUC:+.4f} dLogLoss {fbp.dLogLoss:+.5f}")
t.verdict("C8", "SEE TABLES", f"mayhem: model-class share of the FULL-B3 log-loss gain = {cl.dLogLoss / ft.dLogLoss:.0%}; primary: {clp.dLogLoss / ftp.dLogLoss:.0%}; no never-scored window exists on HF")
t.close()
