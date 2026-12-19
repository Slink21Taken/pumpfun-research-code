#!/usr/bin/env python3
"""s4_i2.py <disc|conf> -- #2 does the trading app matter (rules: new_ideas_results.txt part IV, section 15). disc = B07, conf = B08..B12. Unit: first curve buy of a position of population N (ap_<b>); label = program that calls pump.fun. Reference app = Axiom (largest).
 Note: inside one token and one slot the future price is the same for everybody, so a 60-s comparison there can only measure the price paid (execution), and the 24-h comparison adds how the position is closed. Information is tested separately: price AFTER the slot of the trade (pe -> p60), between slots of the same token and minute."""
from nlib import *; import fe, json
mode = sys.argv[1]; BB = ["B07"] if mode == "disc" else CONF; P = L.Log(f"{PROJ}/out/newideas4/s4_i2_{mode}.txt"); c = con("4GB", 3); P(f"# s4_i2_{mode}", time.strftime("%Y-%m-%d %H:%M:%S UTC", time.gmtime())); rng = np.random.default_rng(0); ALLR = []
FEE = json.load(open(f"{PROJ}/out/newideas4/app_fees.json"))   # app fee per trade side, share of the trade (n4_names.py, discovery sample)
APPS = ["Pump App", "Terminal", "GMGN", "DFlow", "Jupiter", "Trojan", "Photon", "Bloom", "Maestro", "own program", "direct", "direct + other"]   # against Axiom
def get(b): return c.execute(f"""SELECT mid, wid, t, slot, ds, ks, nks, hold, role, app, sol, buy, ln(sol) ls, ln(paid) lpaid, rc, 100 * ln(p60 / paid) m60, 100 * ln(p300 / paid) m300, 100 * ln(p60 / pe) i60, 100 * ln(p300 / pe) i300, 100 * ln(pe / paid) e0, 100 * least(greatest((cash + mk) / buy, -1), 3) ret, 100 * least(greatest((cash + mk - coalesce(txc, 0)) / buy, -1), 3) net, (cash + mk - coalesce(txc, 0)) npnl, (sc + sp) / buy sellr, 1000 * txc / buy txp, w60::DOUBLE w60, w300::DOUBLE w300,
    CASE WHEN ds = 0 THEN 0 WHEN ds <= 2 THEN 1 WHEN ds <= 25 THEN 2 WHEN ds <= 200 THEN 3 WHEN ds <= 2000 THEN 4 ELSE 5 END ab, CASE WHEN sol < .1 THEN 0 WHEN sol < .5 THEN 1 WHEN sol < 2 THEN 2 ELSE 3 END sb, (t // 86400000)::INTEGER d FROM '{BASE}/ap_{b}.parquet' WHERE pe > 0 AND p60 > 0 AND p300 > 0 AND sol > 0 ORDER BY mid, seq""").df()
def eff(d, y, X, fes, cl, b, design, nm, apps=None):
    AP = apps or APPS
    ok = np.isfinite(d[y].to_numpy(float)); q = d[ok]; D = np.column_stack([(q.app == a) * 1.0 for a in AP] + ([X[ok]] if X is not None else [])); e, s, n = fe.ols(q[y].to_numpy(float), D, [f[ok] for f in fes], cl[ok])
    for i, a in enumerate(AP):
        if (q.app == a).sum() >= 1000: ALLR.append(dict(block=b, design=design, outcome=nm, app=a, est=e[i], lo=e[i] - 1.96 * s[i], hi=e[i] + 1.96 * s[i], se=s[i], n=int((q.app == a).sum())))
OUT = (("m60", "60 s result before costs (price paid -> 60 s later)"), ("ks", "place in the slot"), ("ret", "24 h result, curve fees in, app fee not in"), ("net", "24 h result, also network fee and tip"))
for b in BB:
    d = get(b); d["fee"] = d.app.map(FEE).fillna(0.0); d["aft"] = d.ret - 100 * d.fee * (1 + d.sellr.clip(upper=4)); d["cell"] = pd.factorize(d.mid.to_numpy() * 10 ** 9 + d.slot.to_numpy())[0]; mn = pd.factorize(d.mid.to_numpy() * 10 ** 8 + (d.t // 60000).to_numpy() % 10 ** 8)[0]; LS = np.column_stack([d.ls, d.ls ** 2])
    g = d.groupby("app"); P(f"\n================ {b}: {len(d):,} first buys\nWHO USES WHAT (customers, not a comparison of the apps)\n" + pd.DataFrame({"buys": g.size(), "share": g.size() / len(d), "wallets": g.wid.nunique(), "buys/wallet": g.size() / g.wid.nunique(), "create_slot": g.ds.apply(lambda x: (x == 0).mean()), "slots_1_25": g.ds.apply(lambda x: x.between(1, 25).mean()), "med_slots_after": g.ds.median(), "med_stake": g.buy.median(), "med_hold_s": g.hold.median(), "w300": g.w300.mean(), "m60_mean": g.m60.mean(), "m60_median": g.m60.median(), "pooled_24h_net": 100 * g.npnl.sum() / g.buy.sum(), "network_cost_permille": g.txp.median(), "sell/buy": g.sellr.mean()}).sort_values("buys", ascending=False).round(3).to_string())
    # T0 raw differences between customers: same day, entry age, stake class
    st = pd.factorize(d.d * 100 + d.ab * 10 + d.sb)[0]
    for y, nm in OUT: eff(d, y, None, [st], d.wid.to_numpy(), b, "T0 different wallets (same day, entry age, stake class)", nm)
    # T1 same token, same slot
    ok = d.groupby("cell").app.transform("nunique").to_numpy() >= 2; q = d[ok].reset_index(drop=True); X = LS[ok]; cl = q.mid.to_numpy(); P(f"T1 same token and slot: {q.cell.nunique():,} cells with two or more labels, {len(q):,} buys")
    for y, nm in OUT: eff(q, y, X, [q.cell.to_numpy()], cl, b, "T1 same token, same slot (stake held constant)", nm)
    perm = q.copy(); u = rng.random(len(q)); o = np.lexsort((u, q.cell.to_numpy())); perm["app"] = q.app.to_numpy()[o]; eff(perm, "m60", X, [q.cell.to_numpy()], cl, b, "T1 placebo: labels shuffled inside the cell", OUT[0][1]); eff(perm, "net", X, [q.cell.to_numpy()], cl, b, "T1 placebo: labels shuffled inside the cell", OUT[3][1])
    # T2 same wallet: wallet x entry age x stake class
    wa = pd.factorize(d.wid.to_numpy() * 100 + d.ab.to_numpy() * 10 + d.sb.to_numpy())[0]; ok = pd.Series(d.app).groupby(wa).transform("nunique").to_numpy() >= 2; q = d[ok].reset_index(drop=True); P(f"T2 same wallet: {q.wid.nunique():,} wallets use two or more labels within one entry-age and stake class, {len(q):,} buys"); w2 = wa[ok]
    for y, nm in OUT + (("w300", "share above the token's median buyer after 5 min"),): eff(q, y, None, [w2, q.d.to_numpy()], q.wid.to_numpy(), b, "T2 same wallet, same entry age and stake class", nm)
    for y, nm in OUT[:3]: eff(q, y, None, [pd.factorize(q.d * 100 + q.ab * 10 + q.sb)[0]], q.wid.to_numpy(), b, "T0m the wallets and buys of T2, but without comparing a wallet with itself", nm)
    DA = [a for a in ["Axiom"] + APPS if a != "direct"]
    for y, nm in (("ret", "24 h result before the app fee"), ("aft", "24 h result AFTER the app fee (both sides, sells assumed through the same app)")): eff(q, y, None, [w2, q.d.to_numpy()], q.wid.to_numpy(), b, "T4 against DIRECT trades of the same wallet", nm, DA)
    # T3 information: what happens after the slot of the buy, same token and minute
    X = np.column_stack([LS, np.log(d.nks), d.rc, d.rc ** 2])
    for y, nm in (("i60", "price move in the 60 s after the slot of the buy"), ("i300", "price move in the 300 s after the slot of the buy")): eff(d, y, X, [mn], d.mid.to_numpy(), b, "T3 information: same token, same minute", nm)
    ok = pd.Series(d.app).groupby(d.wid.to_numpy()).transform("nunique").to_numpy() >= 2; q = d[ok].reset_index(drop=True); eff(q, "i60", X[ok], [mn[ok], q.wid.to_numpy()], q.mid.to_numpy(), b, "T3w information: same token and minute, and same wallet", "price move in the 60 s after the slot of the buy")
    # T3s all trades (25% of tokens), signed: after buys and after sells
    f = c.execute(f"SELECT mid, slot, t, b, ln(sol) ls, rc, app, 100 * ln(p60 / pe) i60, 100 * ln(pe / pq) im FROM '{BASE}/fl_{b}.parquet' WHERE sol > 0.001 AND pe > 0 AND p60 > 0 ORDER BY mid, seq").df(); f["mn"] = pd.factorize(f.mid.to_numpy() * 10 ** 8 + (f.t // 60000).to_numpy() % 10 ** 8)[0]
    for side, nm in ((True, "price move in the 60 s after a BUY"), (False, "price move in the 60 s after a SELL")): q = f[f.b == side].reset_index(drop=True); eff(q, "i60", np.column_stack([q.ls, q.ls ** 2, q.rc, q.rc ** 2]), [q.mn.to_numpy()], q.mid.to_numpy(), b, "T3a all trades of 25% of the tokens: same token, same minute", nm)
    del f, d, q; gc.collect()
R = pd.DataFrame(ALLR); R["txt"] = [f"{a:+.2f} [{l:+.2f},{h:+.2f}]" for a, l, h in zip(R.est, R.lo, R.hi)]; R.to_csv(f"{PROJ}/out/newideas4/s4_i2_{mode}.csv", index=False)
P("\n\nDIFFERENCES FROM AXIOM, in T4 from DIRECT (percentage points; 'place in the slot' in places; 95% intervals, clustered by wallet in T0 / T2 and by token in T1 / T3)")
for (ds, nm), g in R.groupby(["design", "outcome"], sort=False): P(f"\n--- {ds} | {nm}\n" + g.pivot_table(index="app", columns="block", values="txt", aggfunc="first").reindex([a for a in ["Axiom"] + APPS if a in set(g.app)]).to_string())
P("\nHOW MUCH OF THE DIFFERENCE IS THE CUSTOMER?  spread of the app effects (standard deviation across labels incl. Axiom = 0, noise variance subtracted); only labels measured in T0, T0m, T1 and T2 alike"); o = []
for (b, nm), g in R[R.design.str[:3].isin(["T0 ", "T0m", "T1 ", "T2 "]) & ~R.design.str.contains("placebo")].groupby(["block", "outcome"], sort=False):
    if nm not in [x[1] for x in OUT[:3]]: continue
    n_ = g.groupby("app").design.nunique(); cm = n_.index[n_ == 4]; row = dict(block=b, outcome=nm, labels=len(cm) + 1)
    for ds, h in g[g.app.isin(cm)].groupby("design"): row[ds[:3].strip()] = np.sqrt(max(np.append(h.est.to_numpy(), 0).var(ddof=1) - (h.se ** 2).mean(), 0))
    o.append(row)
S = pd.DataFrame(o); S["T2/T0"] = S.T2 / S.T0; S["T2/T0m"] = S.T2 / S.T0m; P(S.round(2).to_string(index=False)); S.to_csv(f"{PROJ}/out/newideas4/s4_i2_spread_{mode}.csv", index=False); P("# FINISHED")
