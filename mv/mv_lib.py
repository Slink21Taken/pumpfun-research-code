import sys, os, itertools, time; sys.path.insert(0, "./claims_suite"); import swap_lib as L, pandas as pd, numpy as np
O = f"{L.PROJ}/out/mv"; AG = "BwWK17cbHxwWBKZkUYvzxLcNQ1YVyaFezduWbtm2de6s"; pd.set_option("display.width", 260); pd.set_option("display.max_columns", 60); pd.set_option("display.max_rows", 200)
MASK = np.array(sorted(pd.read_parquet(f"{L.PROJ}/out/coverage/d1_mask_bins.parquet").bin)); ANCH = {"SEP": L.ts("2026-09-07 16:30:00"), "B04": L.ts("2026-08-24"), "B08": L.ts("2026-09-13")}
LEN = {"12h": 12, "2.5d": 60, "5d": 120, "10d": 240}
def length(a, l): return pd.Timedelta(hours=LEN[l]) if not (a == "SEP" and l == "5d") else L.ts("2026-09-12 15:04:00") - ANCH["SEP"]
def label(s): return "ROBUST" if s >= .9 else "FRAGILE" if s >= .5 else "CHOICE-DEPENDENT"
def report(P, name, sentence, D, axes, thr, hold):
    """D: one row per specification with value v and n; hold(v, t, row) -> bool; thr = (strict, declared, loose)"""
    u = D[(D.n >= D.attrs.get("minn", 30)) & D.v.notna()].copy(); un = len(D) - len(u)
    for k, t in zip(("strict", "declared", "loose"), thr): u[k] = [bool(hold(v, t, r)) for v, r in zip(u.v, u.itertuples())]
    q = u.v.quantile([0, .05, .5, .95, 1]).round(4).tolist(); s = u.declared.mean()
    P(f"\n{name} '{sentence}'\n   specifications {len(u):,} (+{un:,} underpowered); curve min / 5% / median / 95% / max: {q}\n   holds in {s:.1%} at the declared threshold (strict {u.strict.mean():.1%}, loose {u.loose.mean():.1%}) -> {label(s)}")
    fl = []
    for a in axes:
        g = u.groupby(a, sort=False).declared.mean(); P(f"     {a:10s} " + "; ".join(f"{k} {v:.0%}" for k, v in g.items()))
        for k in g.index:
            r = u[u[a] != k].declared.mean()
            if g[k] <= r - .25: fl.append(f"{a}={k} ({g[k]:.0%} vs {r:.0%})")
    P("     flippers: " + ("; ".join(fl) or "none")); u.to_csv(f"{O}/spec_{name}.csv", index=False)
    return dict(claim=name, sentence=sentence, specs=len(u), underpowered=un, median=q[2], lo=q[1], hi=q[3], strict=u.strict.mean(), declared=s, loose=u.loose.mean(), label=label(s), flippers="; ".join(fl))
