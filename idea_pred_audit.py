#!/usr/bin/env python3
"""
idea_pred_audit.py -- NC2 of out/idea_pred/PREREG.md: an INDEPENDENT brute-force recomputation of every event-derived feature, outcome and creator-history count for 300 random eligible launches,
using only events with block_time <= t0 for features (plain pandas loops; no code shared with idea_pred_features.py except the toy fixtures in the self-test).
Usage: python idea_pred_audit.py --self-test | --run [--t0 60] [--n 300]
"""
import argparse, glob, os, sys, time
import numpy as np, pandas as pd, duckdb

OUT = "out/idea_pred"; PANEL = "out/idea30/launch_panel.parquet"; WIN = pd.Timedelta(hours=6)
FIELDS = ["n_tr", "n_buy", "n_sell", "n_traders", "buy_sol", "sell_sol", "dev_buy_sol", "n_nc_buyers", "top1_share", "same_slot_share", "price_ratio_ln", "real_sol", "first_delay", "first_cfb",
          "n_buy_after", "y_grad", "grad_by_t0", "n_prev", "n_prev_24h", "hrs_since_last", "nk1", "sg", "nk2", "sr", "sm"]


def recompute(row, tr, gr_times, panel_creator, t0=60, extra_leak_s=0, variant="v1"):
    """row: one launch (Series with mint, creator, t, vsol0, vtok0); tr: DataFrame of ALL trades of this mint; gr_times: list of graduate block_times of this mint;
    panel_creator: the creator's launches from the panel (columns t, valid_o1, valid_o23, grad6, reach10, mayhem, pos)."""
    t = row.t; cut = t + pd.Timedelta(seconds=t0 + extra_leak_s); d = tr[(tr.block_time >= t) & (tr.block_time <= cut)].copy()
    if variant == "v3": d = d[(d.virtual_sol_reserves > 0) & (d.virtual_token_reserves > 0)].copy()          # v3: zero-reserve rows removed from every event feature
    d["buy"] = d.is_buy.fillna(False).astype(bool); d["ord"] = d.slot * 1_000_000 + d.tx_index.fillna(0).astype("int64"); d["ph"] = d.payload_hash.map(bytes)      # the pipeline's rule: missing tx_index sorts first in its slot; exact ties -> larger payload_hash is later
    out = {}; buys = d[d.buy]; sells = d[~d.buy]
    out["n_tr"], out["n_buy"], out["n_sell"], out["n_traders"] = len(d), len(buys), len(sells), d.trade_user.nunique()
    out["buy_sol"] = buys.sol_amount.sum() / 1e9; out["sell_sol"] = sells.sol_amount.sum() / 1e9; out["dev_buy_sol"] = buys[buys.trade_user == row.creator].sol_amount.sum() / 1e9
    out["n_nc_buyers"] = buys[buys.trade_user != row.creator].trade_user.nunique()
    if len(buys):
        per = buys.groupby("trade_user").sol_amount.sum(); out["top1_share"] = per.max() / per.sum() if per.sum() > 0 else 0.0; out["same_slot_share"] = buys.groupby("slot").size().max() / len(buys)
    else: out["top1_share"] = 0.0; out["same_slot_share"] = 0.0
    ok = d[(d.virtual_sol_reserves > 0) & (d.virtual_token_reserves > 0)]
    out["price_ratio_ln"] = float(np.log((ok.sort_values(["ord", "ph"]).iloc[-1].virtual_sol_reserves / ok.sort_values(["ord", "ph"]).iloc[-1].virtual_token_reserves) / (row.vsol0 / row.vtok0))) if len(ok) else 0.0
    if variant == "v1": out["real_sol"] = d.sort_values(["ord", "ph"]).iloc[-1].real_sol_reserves / 1e9 if len(d) else 0.0
    else: out["real_sol"] = ok.sort_values(["ord", "ph"]).iloc[-1].real_sol_reserves / 1e9 if len(ok) else 0.0          # v2 / v3: last trade WITH valid reserves
    nc = d[d.trade_user != row.creator]; out["first_delay"] = float((nc.block_time.min() - t).total_seconds()) if len(nc) else float(t0); out["first_cfb"] = float(d.sort_values(["ord", "ph"]).iloc[0].creator_fee_basis_points) if len(d) else 0.0
    after = tr[(tr.block_time > t + pd.Timedelta(seconds=t0)) & (tr.block_time <= t + WIN)]; out["n_buy_after"] = int(after.is_buy.fillna(False).astype(bool).sum())
    g = min(gr_times) if len(gr_times) else None; out["grad_by_t0"] = bool(g is not None and g <= t + pd.Timedelta(seconds=t0)); out["y_grad"] = bool(g is not None and t + pd.Timedelta(seconds=t0) < g <= t + WIN)
    pc = panel_creator; me = pc[pc.mint == row.mint].iloc[0]; prior = pc[(pc.t < me.t) | ((pc.t == me.t) & (pc.pos < me.pos))]
    out["n_prev"] = len(prior); out["n_prev_24h"] = int((prior.t > me.t - pd.Timedelta(hours=24)).sum()); out["hrs_since_last"] = float((me.t - prior.t.max()).total_seconds() / 3600) if len(prior) else np.nan
    kn = prior[prior.t + WIN <= me.t]; k1 = kn[kn.valid_o1]; k2 = kn[kn.valid_o23]
    out["nk1"], out["sg"], out["nk2"], out["sr"], out["sm"] = len(k1), int(k1.grad6.sum()), len(k2), int(k2.reach10.sum()), int(prior.mayhem.astype(int).sum())
    return out


def compare(feat_row, rec):
    bad = {}
    for f in FIELDS:
        a, b = feat_row[f], rec[f]
        if (pd.isna(a) and pd.isna(b)): continue
        if pd.isna(a) != pd.isna(b) or abs(float(a) - float(b)) > 1e-9 * max(1.0, abs(float(a))): bad[f] = (a, b)
    return bad


def audit(feat, panel, trades_by_mint, grads_by_mint, n=300, seed=7, t0=60, extra_leak_s=0, variant="v1"):
    rng = np.random.default_rng(seed); pool = feat[~feat.grad_by_t0.astype(bool)]; sel = pool.iloc[rng.choice(len(pool), size=min(n, len(pool)), replace=False)]
    by_creator = {c: g for c, g in panel.groupby("creator")}; mism = {}; nrows = 0
    for _, row in sel.iterrows():
        rec = recompute(row, trades_by_mint[row.mint], grads_by_mint.get(row.mint, []), by_creator[row.creator], t0, extra_leak_s, variant); bad = compare(row, rec); nrows += 1
        for f, v in bad.items(): mism.setdefault(f, []).append((row.mint, v))
    return nrows, mism


def toy_world(seed=3, zero_frac=0.0):
    """A small world made with the PIPELINE's own builders (idea_pred_features) to give the audit something to agree or disagree with."""
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import idea_pred_features as FE
    r = np.random.default_rng(seed); T0 = pd.Timestamp("2026-09-10 00:00:00", tz="UTC"); creators = [f"c{i}" for i in range(12)]; rows = []; trs = []; grs = []
    for i in range(60):
        cr = creators[r.integers(0, 12)]; t = T0 + pd.Timedelta(seconds=int(i * 700 + r.integers(0, 50))); mint = f"m{i}"; v0, k0 = 30_000_000_000, int(1.073e15)
        rows.append(dict(mint=mint, creator=cr, t=t, slot=1000 + i, mayhem=bool(r.random() < 0.3), vsol0=v0, vtok0=k0, token22=False, namelen=3, symlen=2, host="x", valid_o1=bool(r.random() < 0.9), valid_o23=bool(r.random() < 0.9)))
        vs, vk = v0, k0
        for j in range(int(r.integers(0, 14))):
            sec = int(r.choice([0, 1, 5, 20, 59, 60, 61, 62, 90, 400, 4000, 30000])); u = cr if r.random() < 0.2 else f"u{r.integers(0, 6)}"; buy = r.random() < 0.7; sol = float(r.random() * 3 + 0.01)
            vs += int(sol * 1e9 * (1 if buy else -1) * 0.5); vk -= int(sol * 1e12 * (1 if buy else -1)); trs.append(dict(block_time=t + pd.Timedelta(seconds=sec), slot=1000 + i + sec // 1, tx_index=None if r.random() < 0.15 else int(r.integers(0, 3)), payload_hash=(len(trs) + 1).to_bytes(4, "big"), mint=mint, trade_user=u, is_buy=True if buy else None,
                                  sol_amount=int(sol * 1e9), virtual_sol_reserves=vs, virtual_token_reserves=vk, real_sol_reserves=max(vs - v0, 0), creator_fee_basis_points=int(r.choice([30, 50, 100]))))
        if r.random() < 0.4: grs.append(dict(mint=mint, block_time=t + pd.Timedelta(seconds=int(r.choice([10, 59, 60, 61, 500, 20000, 25000])))))
    P = pd.DataFrame(rows); P["grad6"] = 0; P["reach10"] = 0; TRD = pd.DataFrame(trs); TRD["tx_index"] = TRD.tx_index.astype("Int64")
    if zero_frac > 0:
        z = np.random.default_rng(seed + 100).random(len(TRD)) < zero_frac; TRD.loc[z, ["sol_amount", "virtual_sol_reserves", "virtual_token_reserves", "real_sol_reserves"]] = 0          # zero-reserve rows as in the real table
    return FE, P, TRD, pd.DataFrame(grs)


def self_test():
    ok = []; t = lambda nm, c: ok.append((nm, bool(c)))
    FE, P, TR, GR = toy_world(); con = duckdb.connect(); con.execute("set TimeZone='UTC'"); con.register("P_df", P); con.register("tr_df", TR); con.register("gr_df", GR)
    con.execute("create temp table L as select mint, creator, t, slot, mayhem, token22, namelen, symlen, host, vsol0, vtok0 from P_df"); con.execute("create temp table trt as select * from tr_df"); con.execute("create temp table grt as select * from gr_df")
    FE.build_event_tables(con, "trt", "grt", 60); F = FE.assemble(con, 60)
    # outcomes for history: panel grad6/reach10 from the toy graduates / buys (6 h)
    gmap = GR.groupby("mint").block_time.min(); P["grad6"] = [int(m in gmap.index and gmap[m] <= t + WIN) for m, t in zip(P.mint, P.t)]; P["reach10"] = [int(((TR.mint == m) & TR.is_buy.fillna(False) & (TR.block_time <= t + WIN)).sum() >= 10) for m, t in zip(P.mint, P.t)]
    P["t_s"] = P.t.astype("datetime64[s, UTC]").astype("int64"); P["pos"] = np.arange(len(P)); H = FE.hist_features(P.creator.values, P.t_s.values, P.valid_o1.values, P.grad6.values, P.valid_o23.values, P.reach10.values, P.mayhem.astype(int).values); H["mint"] = P.mint.values
    F["y_grad"] = F.y_grad.fillna(False).astype(bool); F["grad_by_t0"] = F.grad_by_t0.fillna(False).astype(bool)      # the same post-processing idea_pred_features.run applies before saving
    feat = F.merge(H, on="mint"); tr_by = {m: g for m, g in TR.groupby("mint")}; gr_by = {m: list(g.block_time) for m, g in GR.groupby("mint")}
    for m in P.mint:
        tr_by.setdefault(m, TR.iloc[0:0])
    n, mism = audit(feat, P, tr_by, gr_by, n=45, seed=7)
    t(f"audit agrees with the pipeline on {n} toy launches (events at exactly t0 / t0+1 s, ties, creator trades, graduations at the boundary): mismatches {sorted(mism)}", n >= 40 and not mism)
    n2, mism2 = audit(feat, P, tr_by, gr_by, n=45, seed=7, extra_leak_s=2)
    t("PLANTED LEAK: an audit whose cut-off is 2 s too late reports mismatches in the event features (the audit can fail)", len(mism2) > 0 and any(k in mism2 for k in ("n_tr", "buy_sol", "n_buy", "real_sol")))
    bad = feat.copy(); elig_idx = list(bad.index[~bad.grad_by_t0]); bad.loc[elig_idx[5], "n_buy"] += 1; bad.loc[elig_idx[9], "n_prev"] += 1; n3, mism3 = audit(bad, P, tr_by, gr_by, n=len(bad), seed=7)
    t("PLANTED CORRUPTION: altering one n_buy and one n_prev in the feature table is detected (both fields reported)", "n_buy" in mism3 and "n_prev" in mism3)
    # ---- variants: a toy world WITH zero-reserve rows; the pipeline variant and the audit variant must agree; a mismatched audit rule must fail
    FE, P2, TR2, GR2 = toy_world(seed=5, zero_frac=0.2); con2 = duckdb.connect(); con2.execute("set TimeZone='UTC'"); con2.register("P_df", P2); con2.register("tr_df", TR2); con2.register("gr_df", GR2)
    con2.execute("create temp table L as select mint, creator, t, slot, mayhem, token22, namelen, symlen, host, vsol0, vtok0 from P_df"); con2.execute("create temp table trt as select * from tr_df"); con2.execute("create temp table grt as select * from gr_df")
    P2["grad6"] = 0; P2["reach10"] = 0; P2["t_s"] = P2.t.astype("datetime64[s, UTC]").astype("int64"); P2["pos"] = np.arange(len(P2)); H2 = FE.hist_features(P2.creator.values, P2.t_s.values, P2.valid_o1.values, P2.grad6.values, P2.valid_o23.values, P2.reach10.values, P2.mayhem.astype(int).values); H2["mint"] = P2.mint.values
    trb = {m: g for m, g in TR2.groupby("mint")}; grb = {m: list(g.block_time) for m, g in GR2.groupby("mint")}
    for m in P2.mint: trb.setdefault(m, TR2.iloc[0:0])
    res = {}
    for v in ("v1", "v2", "v3"):
        FE.build_event_tables(con2, "trt", "grt", 60, v); Fv = FE.assemble(con2, 60); Fv["y_grad"] = Fv.y_grad.fillna(False).astype(bool); Fv["grad_by_t0"] = Fv.grad_by_t0.fillna(False).astype(bool); fv = Fv.merge(H2, on="mint"); res[v] = fv
        nv, mv = audit(fv, P2, trb, grb, n=45, seed=7, variant=v); t(f"variant {v}: audit with the {v} rule agrees with the pipeline on {nv} toy launches that contain zero-reserve rows: mismatches {sorted(mv)}", nv >= 40 and not mv)
    nx, mx = audit(res["v3"], P2, trb, grb, n=45, seed=7, variant="v1"); t("the audit CAN fail across variants: v3 features audited with the v1 rule are reported as mismatching (n_tr or real_sol)", len(mx) > 0 and any(k in mx for k in ("n_tr", "real_sol", "buy_sol")))
    t("the toy world really contains zero-reserve rows that change features: v1 and v3 differ in n_tr for some launch", bool((res["v1"].set_index("mint").n_tr != res["v3"].set_index("mint").n_tr).any()))
    nn = sum(1 for _, k in ok if k); print(f"SELF-TEST idea_pred_audit: {nn}/{len(ok)} passed")
    for nm, k in ok: print(f"  [{'PASS' if k else 'FAIL'}] {nm}")
    sys.exit(0 if nn == len(ok) else 1)


def run(t0, n, seed=7, variant="v1"):
    tag = "" if variant == "v1" else f"_{variant}"
    t00 = time.time(); lines = []
    def out(s=""): print(s, flush=True); lines.append(str(s))
    feat = pd.read_parquet(f"{OUT}/features_t0_{t0}{tag}.parquet"); P = pd.read_parquet(PANEL)[["mint", "creator", "t", "valid_o1", "valid_o23", "grad6", "reach10", "mayhem"]]; P["pos"] = np.arange(len(P))
    rng = np.random.default_rng(seed); pool = feat[~feat.grad_by_t0]; sel = pool.iloc[rng.choice(len(pool), size=n, replace=False)]; mints = list(sel.mint)
    R = glob.glob("hf_cache/datasets--Slinky21--Pumpfun_v2_dataset/snapshots/*/p01_2026-08_to_2026-11")[0]; con = duckdb.connect(); con.execute("set TimeZone='UTC'; set threads=4; set memory_limit='6GB'"); con.register("mm", pd.DataFrame({"mint": mints}))
    out(f"NC2 LEAKAGE AUDIT  t0 = {t0}s; variant {variant}; {n} random eligible launches (seed {seed}) recomputed by plain pandas from the raw parquet; panel row order is the tie-break")
    trd = con.execute(f"select * from read_parquet('{R}/*/trade/*.parquet') where mint in (select mint from mm)").df(); grd = con.execute(f"select mint, block_time from read_parquet('{R}/*/graduate/*.parquet') where mint in (select mint from mm)").df()
    out(f"  raw trades read for the sample: {len(trd):,}; graduate rows {len(grd):,}  ({time.time() - t00:.0f}s)")
    tr_by = {m: g for m, g in trd.groupby("mint")}
    for m in mints: tr_by.setdefault(m, trd.iloc[0:0])
    gr_by = {m: list(g.block_time) for m, g in grd.groupby("mint")}; Pc = P[P.creator.isin(set(sel.creator))]
    nrows, mism = audit(feat, Pc, tr_by, gr_by, n=n, seed=seed, t0=t0, variant=variant)
    out(f"  launches audited {nrows}; fields compared per launch {len(FIELDS)}; fields with any mismatch: {sorted(mism)}")
    for f, v in mism.items(): out(f"    {f}: {len(v)} mismatches, first: {v[:3]}")
    out(f"  RESULT NC2: {'PASS (all fields identical within 1e-9)' if not mism else 'FAIL'}   [{time.time() - t00:.0f}s]"); open(f"{OUT}/audit_run_output_t0_{t0}{tag}" + ("" if seed == 7 else f"_seed{seed}") + ".txt", "w").write("\n".join(lines) + "\n")
    sys.exit(0 if not mism else 1)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--self-test", action="store_true"); ap.add_argument("--run", action="store_true"); ap.add_argument("--t0", type=int, default=60); ap.add_argument("--n", type=int, default=300); ap.add_argument("--seed", type=int, default=7); ap.add_argument("--variant", default="v1", choices=["v1", "v2", "v3"]); a = ap.parse_args()
    if a.self_test: self_test()
    if a.run: run(a.t0, a.n, a.seed, a.variant)
