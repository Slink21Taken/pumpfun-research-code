#!/usr/bin/env python3
"""q_tokenstats.py -- quick diagnostic (curiosity, user 2026-12-13): do launch-time token stats (name, symbol, metadata host, launch time) go with graduation, and is there a 5-way combination that graduates more often?
 Guard against data dredging: search all 5-feature combinations on the DISCOVERY blocks (B01-B05, B07) only; check the best cells on the CONFIRMATION blocks (B08-B12); the same search on outcomes shuffled within block gives the best lift luck alone produces;
 observed / expected given the creation-slot SOL band shows whether a cell is just a proxy for initial buying.
 Launches: normal, SOL curve, curve rows, no collector gap, full 24 h, SOL pool if graduated, NOT instant buyouts (operator-bought).  Outcome: graduated within 24 h; secondary 'good graduate' = graduated AND outsiders net positive (pnl_o > 0)."""
from nlib import *; from itertools import combinations
P = Log("q_tokenstats"); c = con("4GB", 4); MINN = 300; TOP = 20
c.execute(f"CREATE TABLE cp AS SELECT mid, row_number() OVER (PARTITION BY lower(trim(token_name)) ORDER BY ct, mid) > 1 copied FROM '{BASE}/la.parquet'")
d = c.execute(f"""SELECT l.lb, l.mid, (l.gt IS NOT NULL) grad, (l.gt IS NOT NULL AND l.pnl_o > 0) good, l.dev0 + l.slot0 cs, la.host, la.token_name nm, la.symbol sy, hour(make_timestamp(l.ct * 1000)) hr, isodow(make_timestamp(l.ct * 1000)) dw, cp.copied
    FROM read_parquet('{BASE}/lab_B*.parquet') l JOIN '{BASE}/la.parquet' la USING (mid) JOIN cp USING (mid)
    WHERE l.lb <> 'B06' AND NOT l.may AND NOT l.zr AND l.n_curve > 0 AND l.msk = 0 AND l.full24 AND (l.gt IS NULL OR l.qsol) AND NOT coalesce(l.gt - l.ct <= 1000, false) ORDER BY mid""").df()
nm = d.nm.fillna("").str.strip(); sy = d.sy.fillna("").str.strip(); ln_ = nm.str.len(); sl = sy.str.len()
F = pd.DataFrame({
    "host": d.host.map(lambda h: {"ipfs.io": "ipfs.io", "metadata.j7tracker.io": "j7tracker", "meta.uxento.io": "uxento", "m.rapidlaunch.io": "rapidlaunch"}.get(h, "other")),
    "name_len": pd.cut(ln_, [-1, 4, 8, 15, 999], labels=["<=4", "5-8", "9-15", ">15"]).astype(str),
    "name_case": np.where(nm == nm.str.upper(), "UPPER", np.where(nm == nm.str.lower(), "lower", "Mixed")),
    "name_nonascii": np.where(nm.map(lambda s: any(ord(ch) > 127 for ch in s)), "non-ascii", "ascii"),
    "name_digit": np.where(nm.str.contains(r"\d"), "digit", "no digit"),
    "name_words": pd.cut(nm.str.split().str.len().fillna(0), [-1, 1, 2, 999], labels=["1 word", "2 words", "3+ words"]).astype(str),
    "sym_len": pd.cut(sl, [-1, 3, 5, 8, 999], labels=["<=3", "4-5", "6-8", ">8"]).astype(str),
    "sym_is_name": np.where(sy.str.upper() == nm.str.replace(" ", "").str.upper(), "sym = name", "sym != name"),
    "copied_name": np.where(d.copied, "name used before", "new name"),
    "hour": pd.cut(d.hr, [-1, 5, 11, 17, 23], labels=["00-05", "06-11", "12-17", "18-23"]).astype(str),
    "weekend": np.where(d.dw >= 6, "weekend", "weekday")})
FE = list(F.columns); disc = ~d.lb.isin(CONF).to_numpy(); y = d.grad.to_numpy(int); g2 = d.good.to_numpy(int)
csb = pd.cut(d.cs, [-1, 0, .1, .5, 1, 2, 5, 10, 20, 1e9], labels=False).to_numpy()
exp = pd.Series(y).groupby([d.lb.to_numpy(), csb]).transform("mean").to_numpy()   # expected graduation given block and creation-slot SOL band
P(f"launches {len(d):,} (discovery {disc.sum():,}, confirmation {(~disc).sum():,}); graduation rate discovery {y[disc].mean():.4f}, confirmation {y[~disc].mean():.4f}; good graduates {g2.sum():,}")
P("\n1. ONE FEATURE AT A TIME (graduation %, discovery | confirmation; obs/exp = graduations against what the creation-slot SOL band predicts)")
for f in FE:
    t = pd.DataFrame({"v": F[f], "y": y, "g2": g2, "e": exp, "disc": disc}).groupby(["v", "disc"]).agg(n=("y", "size"), rate=("y", "mean"), good=("g2", "mean"), oe=("y", "sum"), e=("e", "sum")).reset_index(); t["oe"] = t.oe / t.e
    t = t.pivot(index="v", columns="disc", values=["n", "rate", "good", "oe"]); t.columns = [f"{a}_{'disc' if b else 'conf'}" for a, b in t.columns]
    P(f"\n  {f}\n" + (t[["n_disc", "rate_disc", "rate_conf", "oe_disc", "oe_conf", "good_disc", "good_conf"]] * [1, 100, 100, 1, 1, 100, 100]).round(3).to_string())
def search(yy, mask):
    """all 5-feature combinations; cells with >= MINN launches; rank by Wilson lower bound"""
    out = []; base = yy[mask].mean(); Fm = F[mask]; ym = yy[mask]
    for cb in combinations(FE, 5):
        g = pd.DataFrame({"y": ym}).groupby([Fm[k].to_numpy() for k in cb]).y.agg(["size", "sum"]); g = g[g["size"] >= MINN]
        for key, r in g.iterrows():
            lo, hi = wilson(r["sum"], r["size"]); out.append(dict(feats=cb, vals=key, n=int(r["size"]), k=int(r["sum"]), rate=r["sum"] / r["size"], lo=lo, lift=r["sum"] / r["size"] / base))
    return pd.DataFrame(out).sort_values("lo", ascending=False).reset_index(drop=True), base
t0 = time.time(); S, base = search(y, disc); P(f"\n2. 5-WAY SEARCH on discovery: {len(list(combinations(FE, 5)))} feature sets, {len(S):,} cells with >= {MINN} launches ({time.time() - t0:.0f}s); base rate {base:.4f}")
rng = np.random.default_rng(0); L_ = []
for i in range(3):
    ys = y.copy();
    for b in np.unique(d.lb[disc]): ix = np.where((d.lb == b).to_numpy())[0]; ys[ix] = rng.permutation(ys[ix])
    s, _ = search(ys, disc); L_.append(dict(draw=i, best_lo=s.lo.iloc[0], best_rate=s.rate.iloc[0], best_lift_top20=s.lift.head(TOP).max(), cells_lift_over_2=(s.lift > 2).sum(), cells_lo_over_2x_base=(s.lo > 2 * base).sum()))
P("   LUCK (outcomes shuffled within block, same search):\n" + pd.DataFrame(L_).round(4).to_string(index=False))
P(f"   REAL: best lower bound {S.lo.iloc[0]:.4f}, cells with lift > 2: {(S.lift > 2).sum():,}, cells whose lower bound > 2x base: {(S.lo > 2 * base).sum():,}")
R = []
for _, r in S.head(TOP).iterrows():
    m = np.ones(len(d), bool)
    for f_, v in zip(r.feats, r.vals): m &= (F[f_] == v).to_numpy()
    mc = m & ~disc; kc, nc = y[mc].sum(), mc.sum(); lo, hi = wilson(kc, nc)
    R.append(dict(cell=" & ".join(f"{f_}={v}" for f_, v in zip(r.feats, r.vals)), n_disc=r.n, rate_disc=round(100 * r.rate, 2), n_conf=int(nc), rate_conf=round(100 * kc / max(nc, 1), 2), conf_ci=f"[{100 * lo:.2f}, {100 * hi:.2f}]", lift_conf=round(kc / max(nc, 1) / y[~disc].mean(), 2),
              obs_exp_conf=round(kc / max(exp[mc].sum(), 1e-9), 2), good_conf=round(100 * g2[mc].mean(), 2), median_cs_sol=round(float(np.median(d.cs[m])), 2)))
R = pd.DataFrame(R); P(f"\n3. TOP {TOP} 5-WAY CELLS FROM DISCOVERY, CHECKED ON CONFIRMATION (confirmation base rate {100 * y[~disc].mean():.2f}%; obs/exp < or ~ 1 = just more initial buying)\n" + R.to_string(index=False))
P(f"\n   held up (confirmation CI lower bound above the confirmation base rate): {(R.conf_ci.str.extract(r'\[([\d.]+)')[0].astype(float) > 100 * y[~disc].mean()).sum()} of {TOP};  of these with obs/exp > 1.5: {((R.conf_ci.str.extract(r'\[([\d.]+)')[0].astype(float) > 100 * y[~disc].mean()) & (R.obs_exp_conf > 1.5)).sum()}")
P("\nNOTE: curiosity diagnostic, no rules fixed beforehand.  Discovery-only search, confirmation-only check; launch-time token stats only (no launcher history).  Graduation is not success for outsiders (F2, P13, addendum 38).")
P.done()
