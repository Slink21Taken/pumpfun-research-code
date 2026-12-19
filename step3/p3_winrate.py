#!/usr/bin/env python3
"""step3/p3_winrate.py -- Round 5 step 3, PICK 3 (amendment A3): independent re-implementation of the raw win-rate / no-edge null (val02 / N4 / S4-X5) in numpy (no DuckDB), window by window.
Definition (PREREG Part A / val02 text; I had read val02's SQL, so this is an independent CODE PATH of a known definition):
  rows = trade rows of the files overlapping [W0, W1] with block_time >= W0, ix_name buy% or sell, virtual_sol_reserves > 0 and virtual_token_reserves > 0, one row per payload_hash;
  order within a mint = (slot, coalesce(tx_index, 0), payload_hash);  price = vsr / vtr;  forward price = first row of the same mint with block_time >= t + 300 s (may lie past W1);  scored = rows with W0 <= t <= W1 and a forward price;
  r = forward / entry - 1; excess = r - median over the mint's scored rows (per entry type); win = excess > 0 (buy) / < 0 (sell); ties excluded; SUM = buy win rate + sell win rate.
  entries: POST = the row's price; PRE = previous row's price (stored reserves); PRE_CP = constant-product reconstruction (vs - dir*sol_amount) / (vt + dir*token_amount), dir = +1 buy / -1 sell.
Variants (A3 explanation order): (i) c1g-masked bins removed before everything; (ii) zero-reserve / non-positive-reserve rows excluded (counted); (iii) fee-adjusted entry (buy x (1 + f), sell x (1 - f), f = (fee_bps + creator_fee_bps)/1e4);
  (iv) leave-one-day-out of the scored rows and dropping the top 1% of mints by scored rows; (v) mint-cluster bootstrap (2,000, seed 20261208) for PRE and POST sums -> two-sided p vs 1 (PRE) and vs the SEP value (POST).
Usage: p3_winrate.py SEP B01 ... (windows); output out/step3/p3/<window>.json (+ per-mint win counts .npz for the bootstrap), log out/step3/p3_winrate.txt (appended)."""
import sys, json, time, os
import numpy as np, pandas as pd, pyarrow as pa, pyarrow.parquet as pq, pyarrow.compute as pc
sys.path.insert(0, "./step3"); import common as C
OD = f"{C.OUT}/p3"; os.makedirs(OD, exist_ok=True); H = 300_000_000   # 300 s in microseconds
LOG = open(f"{C.OUT}/p3_winrate.txt", "a")
def P(*a):
    s = " ".join(str(x) for x in a); print(s, flush=True); LOG.write(s + "\n"); LOG.flush()
MASK = np.array(sorted(pd.read_parquet(f"{C.PROJ}/out/coverage/d1_mask_bins.parquet").bin), dtype=np.int64)
COLS = ["block_time", "slot", "tx_index", "payload_hash", "mint", "ix_name", "virtual_sol_reserves", "virtual_token_reserves", "sol_amount", "token_amount", "fee_basis_points", "creator_fee_basis_points"]
def load(W0, W1):
    gcode = {}; parts = []; n_raw = n_curve = n_badres = 0
    for f in C.files("trade", W0, W1):
        t = pq.read_table(f, columns=COLS, filters=pc.field("block_time") >= pa.scalar(W0.to_pydatetime(), pa.timestamp("us", tz="UTC")))
        n_raw += t.num_rows
        curve = pc.or_(pc.starts_with(t["ix_name"], "buy"), pc.equal(t["ix_name"], "sell")); t = t.filter(pc.fill_null(curve, False)); n_curve += t.num_rows
        good = pc.and_(pc.greater(t["virtual_sol_reserves"], 0), pc.greater(t["virtual_token_reserves"], 0)); n_badres += t.num_rows - pc.sum(pc.cast(pc.fill_null(good, False), pa.int64())).as_py()
        t = t.filter(pc.fill_null(good, False))
        de = pc.dictionary_encode(t["mint"]).combine_chunks(); dic = de.dictionary.to_pylist()
        look = np.array([gcode.setdefault(m, len(gcode)) for m in dic], dtype=np.int32); idx = de.indices.to_numpy(zero_copy_only=False)
        ph = pc.binary_slice(t["payload_hash"], 0, 8).combine_chunks().cast(pa.binary(8)); ph64 = np.frombuffer(ph.buffers()[1], dtype=np.uint64)[ph.offset:ph.offset + len(ph)].copy()
        parts.append({"m": look[idx], "t": t["block_time"].cast(pa.int64()).to_numpy(), "s": t["slot"].to_numpy(), "x": pc.fill_null(t["tx_index"], 0).to_numpy().astype(np.int64), "h": ph64,
                      "d": np.where(pc.fill_null(pc.starts_with(t["ix_name"], "buy"), False).to_numpy(zero_copy_only=False), 1, -1).astype(np.int8),
                      "vs": t["virtual_sol_reserves"].to_numpy().astype(np.float64), "vt": t["virtual_token_reserves"].to_numpy().astype(np.float64),
                      "sa": pc.fill_null(t["sol_amount"], 0).to_numpy().astype(np.float64), "ta": pc.fill_null(t["token_amount"], 0).to_numpy().astype(np.float64),
                      "fee": (pc.fill_null(t["fee_basis_points"], 0).to_numpy().astype(np.float64) + pc.fill_null(t["creator_fee_basis_points"], 0).to_numpy().astype(np.float64)) / 1e4})
    A = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
    _, first = np.unique(A["h"], return_index=True); keep = np.sort(first); n_before = len(A["h"]); A = {k: v[keep] for k, v in A.items()}
    o = np.lexsort((A["h"], A["x"], A["s"], A["m"])); A = {k: v[o] for k, v in A.items()}
    return A, {"rows_raw_from_W0": n_raw, "curve_rows": n_curve, "nonpositive_reserve_rows": n_badres, "rows_before_dedup": n_before, "rows_after_dedup": len(A["h"]), "mints": len(gcode)}
def score(A, W0us, W1us, fee_adj=False):
    m = A["m"]; t = A["t"]; n = len(m); price = A["vs"] / A["vt"]
    same_prev = np.r_[False, m[1:] == m[:-1]]; pre = np.where(same_prev, np.r_[np.nan, price[:-1]], np.nan)
    pre_cp = (A["vs"] - A["d"] * A["sa"]) / (A["vt"] + A["d"] * A["ta"]); pre_cp = np.where(pre_cp > 0, pre_cp, np.nan)
    key = m.astype(np.int64) * (1 << 42) + (t - t.min())   # times fit in 42 bits (< 50 days in us)
    o2 = np.lexsort((A["h"], A["x"], A["s"], t, m)); ks = key[o2]; j = np.searchsorted(ks, key + H, side="left")   # first row of the mint (time order) with t >= t_i + 300 s
    ok = j < n; jj = o2[np.where(ok, j, 0)]; ok &= m[jj] == m; fwd = np.where(ok, price[jj], np.nan)
    sc = ok & (t >= W0us) & (t <= W1us)
    out = {}
    f = np.where(A["d"] == 1, 1 + A["fee"], 1 - A["fee"]) if fee_adj else 1.0
    for name, entry in (("post", price), ("pre", pre), ("pre_cp", pre_cp)):
        e = entry * f; r = fwd / e - 1; v = sc & np.isfinite(r)
        mm = m[v]; rr = r[v]; dd = A["d"][v]
        med = pd.Series(rr).groupby(mm).transform("median").to_numpy(); ex = rr - med; nt = ex != 0
        win = np.where(dd == 1, ex > 0, ex < 0)
        b = nt & (dd == 1); s = nt & (dd == -1)
        out[name] = {"n_scored": int(v.sum()), "buy_wr": float(win[b].mean()), "sell_wr": float(win[s].mean()), "sum": float(win[b].mean() + win[s].mean()), "ties": int((~nt).sum())}
        if name in ("pre", "post"):   # per-mint and per-day counts for the bootstrap / LOO / top-mint variants
            day = (A["t"][v] // 86_400_000_000)
            out[name]["_pm"] = pd.DataFrame({"m": mm[nt], "day": day[nt], "buy": dd[nt] == 1, "win": win[nt]})
    return out
def sums_from(pm):
    b = pm[pm.buy]; s = pm[~pm.buy]; return b.win.mean() + s.win.mean()
if __name__ == "__main__":
    SEPV = {"pre": 0.99720, "post": 0.91696}
    for lab in sys.argv[1:]:
        t0 = time.time(); W0, W1 = (C.SEP if lab == "SEP" else (C.BLOCKS[lab][0], C.BLOCKS[lab][1] - pd.Timedelta(seconds=1)))
        A, meta = load(W0, W1); W0us = int(W0.value // 1000); W1us = int(W1.value // 1000)
        R = {"window": lab, "W0": str(W0), "W1": str(W1), **meta}
        base = score(A, W0us, W1us); R["base"] = {k: {kk: vv for kk, vv in v.items() if kk != "_pm"} for k, v in base.items()}
        R["fee_adj"] = {k: {kk: vv for kk, vv in v.items() if kk != "_pm"} for k, v in score(A, W0us, W1us, fee_adj=True).items()}
        keepm = ~np.isin(A["s"] // 150, MASK); Am = {k: v[keepm] for k, v in A.items()}; R["masked_rows_removed"] = int((~keepm).sum())
        R["masked"] = {k: {kk: vv for kk, vv in v.items() if kk != "_pm"} for k, v in score(Am, W0us, W1us).items()}; del Am
        for name in ("pre", "post"):
            pm = base[name]["_pm"]; days = sorted(pm.day.unique())
            R[f"loo_{name}"] = {str(pd.Timestamp(d * 86_400_000_000_000, tz="UTC").date()): float(sums_from(pm[pm.day != d])) for d in days}
            cnt = pm.m.value_counts(); top = set(cnt.index[:max(1, int(len(cnt) * 0.01))]); R[f"drop_top1pct_{name}"] = float(sums_from(pm[~pm.m.isin(top)])); R[f"top1pct_share_{name}"] = float(cnt.iloc[:len(top)].sum() / cnt.sum())
            gi = pd.Index(np.unique(pm.m.to_numpy()))
            bw = pm[pm.buy].groupby("m").win.agg(["sum", "size"]).reindex(gi, fill_value=0); sw = pm[~pm.buy].groupby("m").win.agg(["sum", "size"]).reindex(gi, fill_value=0)
            np.savez_compressed(f"{OD}/{lab}_{name}_permint.npz", bws=bw["sum"].to_numpy(), bn=bw["size"].to_numpy(), sws=sw["sum"].to_numpy(), sn=sw["size"].to_numpy())
            rng = np.random.default_rng(20261208); M = len(gi); bs = np.empty(2000)
            BW, BN, SW, SN = (bw["sum"].to_numpy(float), bw["size"].to_numpy(float), sw["sum"].to_numpy(float), sw["size"].to_numpy(float))
            for k in range(2000):
                c = np.bincount(rng.integers(0, M, M), minlength=M).astype(float); bs[k] = (c @ BW) / (c @ BN) + (c @ SW) / (c @ SN)
            ref = 1.0 if name == "pre" else SEPV["post"]; p = float(min(1.0, 2 * min((bs <= ref).mean(), (bs >= ref).mean())))
            R[f"boot_{name}"] = {"ci_lo": float(np.percentile(bs, 2.5)), "ci_hi": float(np.percentile(bs, 97.5)), "ref": ref, "p_two_sided": p}
        json.dump(R, open(f"{OD}/{lab}.json", "w"), indent=1, default=float)
        b = R["base"]; P(f"{lab}: rows {meta['rows_after_dedup']:,} (dedup removed {meta['rows_before_dedup'] - meta['rows_after_dedup']:,}; non-positive reserves {meta['nonpositive_reserve_rows']:,}); scored post {b['post']['n_scored']:,}"
          f" | SUM post {b['post']['sum']:.5f} pre {b['pre']['sum']:.5f} pre_cp {b['pre_cp']['sum']:.5f} | fee-adj pre {R['fee_adj']['pre']['sum']:.5f} | masked pre {R['masked']['pre']['sum']:.5f} post {R['masked']['post']['sum']:.5f}"
          f" | drop top1% pre {R['drop_top1pct_pre']:.5f} | boot pre [{R['boot_pre']['ci_lo']:.4f}, {R['boot_pre']['ci_hi']:.4f}] p {R['boot_pre']['p_two_sided']:.4f} | {time.time() - t0:.0f}s")
        del A, base
    LOG.close()
