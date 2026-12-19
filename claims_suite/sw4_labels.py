#!/usr/bin/env python3
"""sw4_labels.py -- labels of the swap suite (extended_validation.txt 19.1), written BEFORE any block value exists.  Rules: val_common2.verdict_for, A2 labels (same function as analyze_blocks.py), >= 90% table coverage, events guard 5, tie margin 1 pp.
Also gate G4: local megabuy pairs vs the remote scan of 2026-09_d13-24."""
import sys; PROJ = "."; sys.path[:0] = [f"{PROJ}/claims_suite", f"{PROJ}/validation_diag"]
import swap_lib as L, val_common2 as V2, pandas as pd, numpy as np
P = L.Log(f"{L.OUT}/sw4_labels.txt"); BL = L.BLOCKS; HOLD = BL[7:]; cov = pd.read_csv(f"{L.OUT}/sw0_coverage.csv").set_index("window"); NOV = ("n/a", "MASKED", "underpowered", "nan")
def valid(b, tabs): return all(cov.loc[b, f"cov_{t}"] >= .90 for t in tabs)
def label(blocks, vd):
    v = [(b, vd[b]) for b in blocks if not str(vd[b]).startswith(NOV)]
    if len(v) < 3: return "UNDERPOWERED", ""
    seq = [str(x).startswith("DRIFTED") for _, x in v]; out = [b for (b, _), s in zip(v, seq) if s]
    if not out: return "STAYED-CONTINUOUS", ""
    for i in range(len(seq)):
        if seq[i] and all(seq[i:]): return "DRIFTED", v[i][0]
    return "INTERMITTENT", ",".join(out)
# G4
loc = pd.concat([pd.read_parquet(f"{L.OUT}/sw2_pairs_{b}.parquet").assign(b=b) for b in BL]); pm = pd.concat([pd.read_parquet(f"{L.OUT}/sw2_permint_{b}.parquet") for b in BL]); pm["gt"] = pd.to_datetime(pm["gt"], utc=True)
rem = pd.read_parquet(f"{PROJ}/out/remote_megabuy/megabuy_pairs_d13_24.parquet"); rf = [r for f, r in L.ranges("swap").items() if "/2026-09_d13-24/" in f]; lo, hi = min(a for a, _ in rf), max(b for _, b in rf) - pd.Timedelta(minutes=5)
el = set(pm[pm.normal_seed & pm["gt"].between(lo, hi)].mint); A = set(map(tuple, loc[loc.mint.isin(el)][["mint", "trader"]].values)); B = set(map(tuple, rem[rem.mint.isin(el)][["mint", "trader"]].values))
P(f"GATE G4 (megabuy pairs, normal-seed graduates {lo} -> {hi}): local {len(A)}, remote scan {len(B)}, common {len(A & B)}, only local {len(A - B)}, only remote {len(B - A)} -> {'PASS' if A == B else 'DIFFERENT'}")
M = []
def add(src, claim, metric, kind, tabs, sep, vals, vd=None, ev=None, tie=False):
    out = {}; fl = []
    for b in BL:
        x = vals.get(b); e = None if ev is None else ev.get(b)
        if not valid(b, tabs): out[b] = "MASKED"; continue
        if ev is not None and (ev["SEP"] < 5 or e < 5): out[b] = "underpowered"; continue
        out[b] = vd[b] if vd else (("stayed" if abs(x - sep) <= .05 else "DRIFTED " + ("up" if x > sep else "down")) if kind == "abs0.05" else V2.verdict_for(kind, sep, x))
        if tie and abs(abs(x - sep) - .05) <= .01: fl.append(b)
    l, br = label(BL, out); h, _ = label(HOLD, out); M.append({"part": src, "claim": claim, "metric": metric, "rule": kind, "SEP": sep, **{b: vals.get(b) for b in BL}, **{f"v_{b}": out[b] for b in BL}, "label": l, "break_or_blocks": br, "holdout": h, "B08_verdict": out["B08"], "tie_sensitive": ",".join(fl)})
v = pd.read_csv(f"{L.OUT}/val11_blocks/val11_swap_graduation.csv")
for r in v.itertuples(index=False):
    r = r._asdict(); add("SW1", "XWIN_G-06" if str(r["idea"]) == "15" else "XWIN_G-05", r["metric"], r["rule"], ("graduate", "swap"), r["val_SEP"], {b: r[f"val_{b}"] for b in BL}, {b: r[f"verdict_{b}"] for b in BL}, tie="first-meaningful-swapper wallets" in r["metric"] or "first-swap wins" in r["metric"])
s = pd.read_csv(f"{L.OUT}/sw2_megabuy.csv").set_index("window"); ev = s.megabuy.to_dict(); e48 = s.pools_48h.to_dict()
for c, m, k, e in (("mega_share", "megabuy share of normal-seed graduates", "share", None), ("ge20_share", "price >= 20x seed within 5 slots (normal-seed)", "share", None), ("never_sold", "megabuy wallets that never sell on the pool within 48 h", "share", e48), ("closed5", "pools with |SOL out/in - 1| <= 5% (48 h)", "share", e48),
                   ("median_ratio", "median SOL out/in (48 h)", "abs0.05", e48), ("lt_half", "pools with out/in < 0.5 (48 h)", "share", e48), ("top_seller", "median share of the top single seller (48 h)", "share", e48)):
    add("SW2", "NEW-19" if c in ("closed5", "median_ratio", "lt_half") else "S5-13", m, k, ("graduate", "swap"), s.loc["SEP", c], s[c].to_dict(), ev=e)
x = pd.read_csv(f"{L.OUT}/sw3_x4.csv").set_index("window")
for c, m, k in (("open_in_grad", "open curve positions that sit in graduated mints", "share"), ("closed_on_ps", "... of those, closed on PumpSwap", "share"), ("spearman", "Spearman of wallet PnL, curve-only vs with PumpSwap", "corr"), ("top100_overlap", "top-100 leaderboard overlap", "share"),
                ("sign_change", "wallets whose PnL changes sign", "share"), ("gt0_with_ps", "graduated-mint positions with positive return incl. PumpSwap", "share"), ("top100_gain", "share of the added gain held by the top 100 wallets", "share")):
    add("SW3", "P1L-07 (X4)", m, k, ("create", "trade", "graduate", "swap"), x.loc["SEP", c], x[c].to_dict())
D = pd.DataFrame(M); D.to_csv(f"{L.OUT}/sw4_metric_labels.csv", index=False)
for p in ("SW1", "SW2", "SW3"):
    d = D[D.part == p]; P(f"\n=== {p}: values"); P(d[["claim", "metric", "SEP"] + BL].to_string(index=False, float_format=lambda z: f"{z:.3f}", max_colwidth=62)); P(f"=== {p}: labels"); P(d[["claim", "metric", "label", "break_or_blocks", "holdout", "B08_verdict", "tie_sensitive"]].to_string(index=False, max_colwidth=62))
W = {"STAYED-CONTINUOUS": 0, "UNDERPOWERED": 1, "INTERMITTENT": 2, "DRIFTED": 3}; P("\nCLAIM LEVEL (worst metric label):")
for c, d in D.groupby("claim", sort=False): P(f"  {c}: {max(d.label, key=W.get)}   ({dict(d.label.value_counts())})")
ok = [b for b in BL if valid(b, ("graduate", "swap"))]; P("NEW-19 statement 'NOT a closed system' (< 90% of pools within 5%): " + ", ".join(f"{b} {'holds' if s.loc[b, 'closed5'] < .9 else 'DOES NOT HOLD'} ({s.loc[b, 'closed5']:.1%}, n {s.loc[b, 'pools_48h']})" for b in ["SEP"] + ok))
ok = [b for b in BL if valid(b, ("create", "trade", "graduate", "swap"))]; P("X4 statement 'material' (closed on PumpSwap > 50% and top-100 overlap < 0.95): " + ", ".join(f"{b} {'holds' if (x.loc[b, 'closed_on_ps'] > .5 and x.loc[b, 'top100_overlap'] < .95) else 'DOES NOT HOLD'}" for b in ["SEP"] + ok)); P("FINISHED")
