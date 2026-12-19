#!/usr/bin/env python3
"""panel12_breaks.py -- Round 5, section 15 step 4 (amendment A2: 'optional set of <= 8 cheap metrics ... ONLY to localize break dates of claims that DRIFTED; it keeps the frozen 6.8(iii) rule').
SERIES: the ORIGINAL scripts on 12-hour UTC bins H001..H120 (2026-08-09 00:00 -> 10-08 00:00; claims_suite/run_blocks.py with SUITE_GRID=12h, SUITE_OUT_ROOT=out/suite_panel12):
  val01 (pair mode, 60 runs): zero_reserve_launch_share_all (B-02), grad6_mayhem (B-05), fee_bps_0_row_share (B-07), launches_per_day (B-08), instant_share_of_normal_grads (B-01);
  val10 (one run, 120 labels): 'launches with a creator self-trade (share of launches)' (#14, G-02), 'graduate signatures with ANY trade in the same signature (share)' (#18, G-04 / NEW-03).
  A2's eighth metric, #30 shape, is NOT computable on 12-h bins (a creator's launch index restarts in every window) -> dropped, stated.
VALIDITY (frozen 6.2): a bin is VALID iff create, trade and graduate each cover >= 90% of it (hole manifest).  SENSITIVITY (post hoc, 2026-12-09): also require < 10% of the bin's 150-slot bins in the c1g dropout mask.
EVENTS GUARD (6.3): share metrics with an event count < 5 in a bin are dropped from that metric's series (#18 ANY: events = share x graduate signatures per day x 0.5; val01 grad6_mayhem: share x mayhem launches in the 6-h cohort is
  not printed by val01 -> no guard, stated).
BREAK RULE (frozen 6.8(iii)): series x_1..x_n of the valid bins in time order; for every split k with >= 8 points on each side, T_k = |mean(x[k:]) - mean(x[:k])| * sqrt(k (n - k) / n) (single mean-shift statistic);
  best split k* = argmax T_k;  FLAG iff |shift| exceeds the claim's rule band AND a circular-shift permutation test (2,000 random rotations of the series, seed 20261208, statistic max_k T_k) gives p < 0.01.
  Bands: val01 metrics are judged by val01's own 25% relative rule -> band = 0.25 x |SEP value| (SEP = the reference label of the same run); #14 share -> 0.05 absolute; #18 ratio rule -> factor 2 (|ln(mean_after / mean_before)| > ln 2).
  The break time is reported as the boundary between bins k*-1 and k*, with the distance to known events: custom creator fee 09-09 19:00, > 100 bps 09-12 17:00, bundled-buy cranker stop 09-29 16:15, new crank wallets 10-01 ~08:50,
  the file holes (create 09-02 21:48 -> 09-03 14:56, trade 09-05 03:24 -> 16:10, graduate 09-06 11:45 -> 09-07 16:28) and the c1g worst dropout days (09-06, 09-18).
Descriptive (no multiplicity correction: 7 metrics x 2 validity rules).  Output: out/suite_panel12/panel12_series.csv, panel12_breaks.csv, panel12_breaks.txt."""
import glob, os, json
import numpy as np, pandas as pd
PROJ = "."; PO = f"{PROJ}/out/suite_panel12"; SEED = 20261208
LOG = open(f"{PO}/panel12_breaks.txt", "w")
def P(*a):
    s = " ".join(str(x) for x in a); print(s, flush=True); LOG.write(s + "\n")
T0 = pd.Timestamp("2026-08-09", tz="UTC"); BINS = {f"H{i+1:03d}": (T0 + pd.Timedelta(hours=12 * i), T0 + pd.Timedelta(hours=12 * (i + 1))) for i in range(120)}
# validity (manifest)
man = pd.read_csv(f"{PROJ}/out/improvements/coverage_manifest.csv", parse_dates=["tmin", "tmax"])
def cov(table, a, b):
    iv = sorted((max(x, a), min(y, b)) for x, y in zip(man[man.table == table].tmin, man[man.table == table].tmax) if min(y, b) > max(x, a)); tot = pd.Timedelta(0); cur = None
    for x, y in iv:
        if cur is None: cur = [x, y]
        elif x <= cur[1]: cur[1] = max(cur[1], y)
        else: tot += cur[1] - cur[0]; cur = [x, y]
    if cur: tot += cur[1] - cur[0]
    return tot / (b - a)
G = pd.read_parquet(f"{PROJ}/out/coverage/c1g_bins.parquet"); MB = set(pd.read_parquet(f"{PROJ}/out/coverage/d1_mask_bins.parquet").bin)
G["masked"] = G.bin.isin(MB)
V = []
for h, (a, b) in BINS.items():
    g = G[(G.t_est >= a) & (G.t_est < b)]
    V.append({"bin": h, "start": a, "cov_min": min(cov(t, a, b) for t in ("create", "trade", "graduate")), "masked_share": g.masked.mean() if len(g) else 1.0})
V = pd.DataFrame(V); V["valid"] = V.cov_min >= 0.90; V["valid_sens"] = V.valid & (V.masked_share < 0.10)
P(f"# panel12_breaks {pd.Timestamp.now(tz='UTC'):%Y-%m-%d %H:%M:%S} UTC: bins 120; valid (manifest) {int(V.valid.sum())}; valid (manifest + c1g mask < 10%) {int(V.valid_sens.sum())}")
P("invalid by manifest: " + ", ".join(f"{r.bin}({r.start:%m-%d %H}h cov {r.cov_min:.2f})" for r in V[~V.valid].itertuples()))
# series
S = {}; SEPV = {}
f10 = f"{PO}/blocks/val10_timing_grad_nonswap/val10_timing_grad_nonswap.csv"; d10 = pd.read_csv(f10)
def row10(key): r = d10[d10.metric.str.contains(key, regex=False)]; assert len(r) == 1, key; return r.iloc[0]
for key, nm in (("launches with a creator self-trade", "#14 launches with a creator self-trade (share)"), ("graduate signatures with ANY trade", "#18 graduate signatures with ANY trade (share)")):
    r = row10(key); S[nm] = {h: r.get(f"val_{h}") for h in BINS}; SEPV[nm] = r.val_SEP
gs = row10("graduate signatures per day"); GSIG = {h: gs.get(f"val_{h}") for h in BINS}
v01 = {}
for f in sorted(glob.glob(f"{PO}/blocks_pair/val01_base_rates/H*_H*/val01_base_rates.csv")):
    x, y = os.path.basename(os.path.dirname(f)).split("_"); d = pd.read_csv(f)
    for r in d.itertuples(): v01.setdefault(r.metric, {}).update({x: r.AUG, y: r.OCT}); SEPV.setdefault(r.metric, r.SEP)
for m in ("zero_reserve_launch_share_all", "grad6_mayhem", "fee_bps_0_row_share", "launches_per_day", "instant_share_of_normal_grads"): S[m] = {h: v01.get(m, {}).get(h) for h in BINS}
RULE = {"#14 launches with a creator self-trade (share)": ("abs", 0.05), "#18 graduate signatures with ANY trade (share)": ("ratio", 2.0)}
CLAIM = {"zero_reserve_launch_share_all": "XWIN_B-02", "grad6_mayhem": "XWIN_B-05", "fee_bps_0_row_share": "XWIN_B-07", "launches_per_day": "XWIN_B-08", "instant_share_of_normal_grads": "XWIN_B-01",
         "#14 launches with a creator self-trade (share)": "XWIN_G-02", "#18 graduate signatures with ANY trade (share)": "XWIN_G-04 / NEW-03"}
EVENTS = {"custom creator fee 09-09 19:00": "2026-09-09 19:00", "> 100 bps 09-12 17:00": "2026-09-12 17:00", "cranker 6cRjc41W stop 09-29 16:15": "2026-09-29 16:15", "new crank wallets 10-01 08:50": "2026-10-01 08:50",
          "create hole 09-02 21:48": "2026-09-02 21:48", "trade hole 09-05 03:24": "2026-09-05 03:24", "graduate hole 09-06 11:45": "2026-09-06 11:45", "dropout day 09-18": "2026-09-18 12:00"}
rows = []
ser = []
for m, vals in S.items():
    for h in BINS: ser.append({"metric": m, "bin": h, "start": BINS[h][0], "value": vals.get(h), "sep": SEPV.get(m)})
SER = pd.DataFrame(ser).merge(V[["bin", "valid", "valid_sens", "cov_min", "masked_share"]], on="bin"); SER["gsig_per_day"] = SER.bin.map(GSIG)
SER["events"] = np.where(SER.metric.str.startswith("#18"), SER.value * SER.gsig_per_day * 0.5, np.nan); SER.to_csv(f"{PO}/panel12_series.csv", index=False)
def best_split(x):
    n = len(x); cs = np.cumsum(x); tot = cs[-1]; best = (-1, 0.0, 0.0)
    for k in range(8, n - 8 + 1):
        ml = cs[k - 1] / k; mr = (tot - cs[k - 1]) / (n - k); T = abs(mr - ml) * np.sqrt(k * (n - k) / n)
        if T > best[1]: best = (k, T, mr - ml)
    return best
def maxT(x):
    n = len(x); cs = np.cumsum(x); tot = cs[-1]; k = np.arange(8, n - 8 + 1); ml = cs[k - 1] / k; mr = (tot - cs[k - 1]) / (n - k)
    return float(np.max(np.abs(mr - ml) * np.sqrt(k * (n - k) / n)))
for vrule in ("valid", "valid_sens"):
    for m in S:
        g = SER[(SER.metric == m) & SER[vrule] & SER.value.notna()].sort_values("start")
        if m.startswith("#18"): g = g[g.events >= 5]
        x = g.value.to_numpy(dtype=float); n = len(x)
        if n < 16: rows.append({"validity": vrule, "metric": m, "claim": CLAIM[m], "n": n, "status": "UNDERPOWERED (< 16 valid bins)"}); continue
        k, T, d = best_split(x); ml, mr = x[:k].mean(), x[k:].mean(); sep = SEPV.get(m)
        kind, bd = RULE.get(m, ("rel", 0.25))
        if kind == "abs": exceed = abs(d) > bd; band = f"+-{bd}"
        elif kind == "ratio": exceed = (ml > 0 and mr > 0 and abs(np.log(mr / ml)) > np.log(bd)) or (ml == 0) != (mr == 0); band = "x0.5-2"
        else: exceed = abs(d) > bd * abs(sep); band = f"25% of SEP {sep:.4g}"
        rng = np.random.default_rng(SEED); obs = maxT(x); null = np.array([maxT(np.roll(x, int(rng.integers(1, n)))) for _ in range(2000)]); p = (1 + (null >= obs).sum()) / 2001
        brk = g.start.iloc[k]; near = min(EVENTS.items(), key=lambda kv: abs(pd.Timestamp(kv[1], tz="UTC") - brk)); dist = (brk - pd.Timestamp(near[1], tz="UTC")) / pd.Timedelta(hours=1)
        flag = bool(exceed and p < 0.01)
        rows.append({"validity": vrule, "metric": m, "claim": CLAIM[m], "n": n, "break_at": brk, "mean_before": ml, "mean_after": mr, "shift": d, "band": band, "exceeds_band": bool(exceed), "p_circular": p, "FLAG": flag,
                     "nearest_event": near[0], "hours_from_event": dist, "status": "BREAK FLAGGED" if flag else ("shift within band" if not exceed else "not significant (p >= 0.01)")})
B = pd.DataFrame(rows); B.to_csv(f"{PO}/panel12_breaks.csv", index=False)
with pd.option_context("display.width", 260, "display.max_colwidth", 50, "display.max_rows", 40):
    P("\nBREAK LOCALIZATION (frozen 6.8(iii)):"); P(B.to_string(index=False, float_format=lambda x: f"{x:.4g}"))
    P("\nSERIES (valid bins, manifest rule; value per 12-h bin):")
    W = SER[SER.valid].pivot_table(index="bin", columns="metric", values="value"); W.index = [f"{h} {BINS[h][0]:%m-%d %H}h" for h in W.index]; P(W.to_string(float_format=lambda x: f"{x:.4g}"))
LOG.close()
