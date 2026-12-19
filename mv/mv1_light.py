#!/usr/bin/env python3
"""mv1_light.py -- multiverse M1, M2, M3, M6a-c, M7, M7b, M8, M9 (extended_validation.txt 21.1)."""
from mv_lib import *
c = L.connect(); c.execute("SET memory_limit='4GB'"); P = L.Log(f"{O}/mv1_light.txt"); R = []; rng = np.random.default_rng(20261212); t0 = time.time()
P("daily rows total", c.execute(f"SELECT sum(n)::BIGINT FROM '{O}/day/*.parquet'").fetchall())
c.execute(f"""CREATE TABLE f AS SELECT mint, bool_and(z5) z5, bool_and(z60) z60, bool_and(z300) z300, min(so_any) so_any, min(so_buy) so_buy, min(so_any1h) so_1h, bool_or(same) same FROM '{O}/feat/*.parquet' GROUP BY 1""")
T = {}
for a, s in ANCH.items():
    d = c.execute(f"""SELECT l.mint, l.ct, l.cslot, hash(l.creator) cr, l.may, f.* EXCLUDE (mint), epoch(g.gt) - epoch(l.ct) tg, g.seed, g.trig FROM '{O}/launch.parquet' l LEFT JOIN f USING (mint) LEFT JOIN '{O}/grad.parquet' g USING (mint) WHERE l.ct >= TIMESTAMPTZ '{s}' AND l.ct < TIMESTAMPTZ '{s + pd.Timedelta(days=10)}'""").df()
    d["msk"] = np.isin(d.cslot // 150, MASK); d["z"] = d.z60.fillna(False).astype(bool); d["h"] = (d.ct - s) / pd.Timedelta(hours=1); T[a] = d; P(a, len(d), "launches in 10 d")
def win(a, l): d = T[a]; d = d[d.h < length(a, l) / pd.Timedelta(hours=1)].copy(); d["nl"] = d.groupby("cr").mint.transform("size"); d["first"] = ~d.sort_values("ct").duplicated("cr"); return d
W = {(a, l): win(a, l) for a in ANCH for l in LEN}
# gate: known 5-day values
d = W["SEP", "5d"]; x = d.so_any.dropna(); P(f"GATE SEP (block suite values: #14 offset 0 ~99.5%, zero-reserve 10.9%, instant ~74%): offset0 {(x == 0).mean():.4f}; zero-reserve {d[d.z60.notna()].z60.astype(bool).mean():.4f}; instant {(d[(~d.may) & (d.tg <= 21600)].tg <= 1).mean():.4f}")
# M1
rows = []
for (a, l), d in W.items():
    for fu, kind, pop, zr, mk, cre in itertools.product(("6h", "1h"), ("any", "buy"), ("all", "no mayhem", "mayhem"), ("in", "out"), ("off", "on"), ("all", "no >=20", "one each")):
        if fu == "1h" and kind == "buy": continue   # the buy-only offset was stored for 6 h only
        col = {"6hany": "so_any", "6hbuy": "so_buy", "1hany": "so_1h"}[fu + kind]; k = d[col].notna()
        if pop != "all": k &= d.may == (pop == "mayhem")
        if zr == "out": k &= ~d.z
        if mk == "on": k &= ~d.msk
        if cre == "no >=20": k &= d.nl < 20
        if cre == "one each": k &= d["first"]
        v = d.loc[k, col]; rows.append(dict(anchor=a, length=l, followup=fu, kind=kind, pop=pop, zero=zr, mask=mk, creators=cre, n=len(v), v=(v == 0).mean() if len(v) else np.nan))
R.append(report(P, "M1", "creators who trade their own token do so in the create slot", pd.DataFrame(rows), ["anchor", "length", "followup", "kind", "pop", "zero", "mask", "creators"], (.975, .95, .90), lambda v, t, r: v >= t))
# M2 M3
c.execute(f"CREATE TABLE gs AS SELECT signature, bool_or(ix_name = 'sell') sell FROM '{O}/gradsig/*.parquet' GROUP BY 1"); r2, r3 = [], []
for a, s in ANCH.items():
    for l in LEN:
        g = c.execute(f"SELECT g.gsig, any_value(g.gslot) gslot, any_value(g.seed) seed, any_value(l.may) may, any_value(gs.signature IS NOT NULL) anyt, any_value(coalesce(gs.sell, false)) sell FROM '{O}/grad.parquet' g LEFT JOIN '{O}/launch.parquet' l USING (mint) LEFT JOIN gs ON gs.signature = g.gsig WHERE g.gt >= TIMESTAMPTZ '{s}' AND g.gt < TIMESTAMPTZ '{s + length(a, l)}' GROUP BY 1").df(); g["msk"] = np.isin(g.gslot // 150, MASK)
        for mk, pop, sd in itertools.product(("off", "on"), ("all", "no mayhem"), ("all", "normal")):
            k = np.ones(len(g), bool)
            if mk == "on": k &= ~g.msk.to_numpy(dtype=bool)
            if pop == "no mayhem": k &= (g.may == False).fillna(False).to_numpy(dtype=bool)
            if sd == "normal": k &= g.seed.between(80, 90).to_numpy(dtype=bool)
            e = dict(anchor=a, length=l, mask=mk, pop=pop, seeds=sd, n=int(k.sum())); r2.append({**e, "v": g.sell[k].mean()}); r3.append({**e, "v": g.anyt[k].mean()})
ax = ["anchor", "length", "mask", "pop", "seeds"]; R.append(report(P, "M2", "nobody sells in the graduation transaction", pd.DataFrame(r2), ax, (.0005, .001, .002), lambda v, t, r: v <= t)); R.append(report(P, "M3", "any trade in the graduation transaction is rare", pd.DataFrame(r3), ax, (.01, .02, .04), lambda v, t, r: v <= t))
# M6
A, B_, C_ = [], [], []
for (a, l), d in W.items():
    for fu, band, mk in itertools.product((3600, 21600, 9e9), ((80, 90), (50, 120)), ("off", "on")):
        g = d[d.tg <= fu]; g = g[~g.msk] if mk == "on" else g; nm = g.seed.between(*band); e = dict(anchor=a, length=l, followup={3600: "1h", 21600: "6h", 9e9: "any"}[fu], band=f"{band[0]}-{band[1]}", mask=mk)
        m = g[g.may]; A.append({**e, "n": len(m), "v": nm[g.may].mean()}); B_.append({**e, "n": int(nm.sum()), "v": g.may[nm].mean()}); C_.append({**e, "n": len(m), "v": m.trig.value_counts(normalize=True).head(2).sum()})
ax = ["anchor", "length", "followup", "band", "mask"]
R.append(report(P, "M6a", "mayhem graduates never have a normal seed", pd.DataFrame(A), ax, (.005, .01, .02), lambda v, t, r: v <= t)); R.append(report(P, "M6b", "normal-seed graduates are never mayhem", pd.DataFrame(B_), ax, (.005, .01, .02), lambda v, t, r: v <= t)); R.append(report(P, "M6c", "two crank wallets trigger the mayhem graduations", pd.DataFrame(C_), ax, (.95, .9, .8), lambda v, t, r: v >= t))
# M8
rows = []
for (a, l), d in W.items():
    for th, fu, pop, zr, mk, cre in itertools.product((1, 5, 60), (3600, 21600, 9e9), ("normal seed", "non-mayhem"), ("in", "out"), ("off", "on"), ("all", "no >=20")):
        k = (~d.may) & (d.tg <= fu)
        if pop == "normal seed": k &= d.seed.between(80, 90)
        if zr == "out": k &= ~d.z
        if mk == "on": k &= ~d.msk
        if cre == "no >=20": k &= d.nl < 20
        rows.append(dict(anchor=a, length=l, instant=f"{th}s", followup={3600: "1h", 21600: "6h", 9e9: "any"}[fu], pop=pop, zero=zr, mask=mk, creators=cre, n=int(k.sum()), v=(d.tg[k] <= th).mean()))
R.append(report(P, "M8", "half or more of the normal graduations are instant", pd.DataFrame(rows), ["anchor", "length", "instant", "followup", "pop", "zero", "mask", "creators"], (.6, .5, .4), lambda v, t, r: v >= t))
# M9
rows = []
for (a, l), d in W.items():
    for z, pop, mk, cre in itertools.product(("z5", "z60", "z300"), ("all", "no mayhem"), ("off", "on"), ("all", "one each")):
        k = d[z].notna()
        if pop != "all": k &= ~d.may
        if mk == "on": k &= ~d.msk
        if cre == "one each": k &= d["first"]
        rows.append(dict(anchor=a, length=l, seconds=z[1:], pop=pop, mask=mk, creators=cre, n=int(k.sum()), v=d.loc[k, z].astype(bool).mean()))
R.append(report(P, "M9", "zero-reserve launches: >= 5% in SEP and B08, <= 5% in B04", pd.DataFrame(rows), ["anchor", "length", "seconds", "pop", "mask", "creators"], ((.07, .035), (.05, .05), (.04, .06)), lambda v, t, r: v <= t[1] if r.anchor == "B04" else v >= t[0]))
# M7
def stats(code, s):
    n, K = s.shape; acc = np.zeros((n, K)); np.add.at(acc, (np.repeat(np.arange(n), K), code.ravel()), s.ravel()); sh = acc / acc.sum(1, keepdims=True); return sh.max(1), (sh ** 2).sum(1)
r7, r7b = [], []
for a, s in ANCH.items():
    c.execute(f"CREATE OR REPLACE TABLE b AS SELECT b.mint, b.slot, b.txi, b.ph, b.u, b.sol, b.cr, b.ag, l.may FROM '{O}/buys50/*.parquet' b JOIN '{O}/launch.parquet' l USING (mint) WHERE l.ct >= TIMESTAMPTZ '{s}' AND l.ct < TIMESTAMPTZ '{s + pd.Timedelta(days=10)}'"); inf = T[a].set_index("mint")
    for grp, cr, K in itertools.product(("normal", "mayhem no agent"), ("in", "out"), (10, 20, 50)):
        q = c.execute(f"""WITH r AS (SELECT *, row_number() OVER (PARTITION BY mint ORDER BY slot, txi, ph) rn FROM (SELECT DISTINCT ON (mint, ph) * FROM b) WHERE {'NOT may' if grp == 'normal' else 'may AND NOT ag'} {'AND NOT cr' if cr == 'out' else ''}), k AS (SELECT mint FROM r GROUP BY 1 HAVING count(*) >= {K})
            SELECT mint, dense_rank() OVER (PARTITION BY mint ORDER BY u) - 1 code, sol FROM r JOIN k USING (mint) WHERE rn <= {K} ORDER BY mint, rn""").df()
        if not len(q): continue
        code = q.code.values.reshape(-1, K); S_ = q.sol.values.reshape(-1, K); m = inf.loc[q.mint.values[::K]]; o1, oh = stats(code, S_); h = m.h.values; zz = m.z.values; mm = m.msk.values
        for l, zr, mk in itertools.product(LEN, ("in", "out"), ("off", "on")):
            k = h < length(a, l) / pd.Timedelta(hours=1)
            if zr == "out": k = k & ~zz
            if mk == "on": k = k & ~mm
            n = int(k.sum())
            for nt in ("pool", "same rank"):
                v1 = vh = np.nan
                if n >= 200:
                    x = S_[k]; n1, nh = [], []
                    for _ in range(3):
                        y = rng.choice(x.ravel(), size=x.shape) if nt == "pool" else np.column_stack([rng.choice(x[:, j], size=n) for j in range(K)]); p, q_ = stats(code[k], y); n1.append(p.mean()); nh.append(q_.mean())
                    v1 = o1[k].mean() - np.mean(n1); vh = oh[k].mean() - np.mean(nh)
                for st, v in (("top-1", v1), ("HHI", vh)): (r7 if grp == "normal" else r7b).append(dict(anchor=a, length=l, first=f"{K}", stat=st, null=nt, creator_buys=cr, zero=zr, mask=mk, n=n, v=v))
ax = ["anchor", "length", "first", "stat", "null", "creator_buys", "zero", "mask"]
for nm, sn, r in (("M7", "normal launches have no excess buyer concentration", r7), ("M7b", "mayhem launches without the agent have no excess concentration", r7b)): D = pd.DataFrame(r); D.attrs["minn"] = 200; R.append(report(P, nm, sn, D, ax, (.015, .03, .06), lambda v, t, r: abs(v) <= t))
pd.DataFrame(R).to_csv(f"{O}/mv1_summary.csv", index=False); P("\n" + pd.DataFrame(R).drop(columns=["sentence", "flippers"]).round(4).to_string(index=False)); P(f"FINISHED {time.time() - t0:.0f}s")
