#!/usr/bin/env python3
"""p5_dispo.py <blocks...> -- P5: do traders hold on to losers? (rules out/lb5/rules.txt, section P5).
 Holder snapshots at token ages tau; outcome = first sale before the next tau; linear probability with wallet and token x tau fixed effects, two-way clustered (wallet, token).
 Holder rows cached in out/lb5/p5h_<b>.parquet."""
from nlib import *
OUT = f"{PROJ}/out/lb5"; TAU = [15, 30, 60, 120, 240, 480, 960, 1920, 3600, 7200]; CAP = 25_000_000
P = Log("p5_dispo_" + "_".join(sys.argv[1:]))

def build(b):
    f = f"{OUT}/p5h_{b}.parquet"
    if os.path.exists(f): return f
    c = con("4500MB", 4); ag = c.execute(f"SELECT wid FROM '{X}/wallets.parquet' WHERE wallet = '{AG}'").fetchall()[0][0]
    c.execute(f"CREATE TABLE tau AS SELECT unnest({TAU[:-1]}) tau, unnest({TAU[1:]}) nxt, unnest(range({len(TAU) - 1})) k")
    c.execute(f"""CREATE TABLE ps AS SELECT r.mid, r.wid, l.ct, coalesce(p.tb0, p.ptb0) tb, least(p.ts0, p.pts0) fs FROM '{BASE}/rl_{b}.parquet' r JOIN '{BASE}/lab_{b}.parquet' l USING (mid) JOIN '{BASE}/po_{b}.parquet' p USING (mid, wid)
        WHERE r.role NOT IN ('a creator', 'g pool only') AND r.wid <> {ag} AND r.wid NOT IN (SELECT wid FROM '{BASE}/boost.parquet')""")
    c.execute("CREATE TABLE busy AS SELECT wid, count(DISTINCT mid) >= 200 busy FROM ps GROUP BY 1")
    c.execute("CREATE TABLE h AS SELECT ps.*, tau.tau, tau.k, (ps.fs IS NOT NULL AND ps.fs <= ps.ct + 1000 * tau.nxt)::TINYINT y FROM ps JOIN tau ON ps.tb <= ps.ct + 1000 * tau.tau - 5000 AND (ps.fs IS NULL OR ps.fs > ps.ct + 1000 * tau.tau)")
    c.execute(f"""CREATE TABLE cost AS SELECT h.mid, h.wid, h.k, sum(t.sol + t.fee + t.cfee)::DOUBLE cst, sum(t.tok)::DOUBLE tk FROM h JOIN '{BASE}/tr_{b}.parquet' t ON t.mid = h.mid AND t.wid = h.wid AND t.b AND t.ok AND t.tok > 0 AND t.t <= h.ct + 1000 * h.tau GROUP BY 1, 2, 3""")
    c.execute(f"CREATE TABLE px AS SELECT mid, t, p FROM '{BASE}/px_{b}.parquet' WHERE mid IN (SELECT DISTINCT mid FROM h)")
    put(c, """WITH a AS (SELECT h.*, h.ct + 1000 * h.tau tt, cost.cst, cost.tk FROM h JOIN cost USING (mid, wid, k)), q AS (SELECT a.*, x.p FROM a ASOF JOIN px x ON x.mid = a.mid AND a.tt >= x.t)
        SELECT q.mid, q.wid, q.k::TINYINT k, ln(q.p * 0.9875 / (q.cst / q.tk))::FLOAT g, q.y, CASE WHEN q.tt - q.tb < 15000 THEN 0 WHEN q.tt - q.tb < 60000 THEN 1 WHEN q.tt - q.tb < 240000 THEN 2 WHEN q.tt - q.tb < 960000 THEN 3 ELSE 4 END::TINYINT ab,
        CASE WHEN q.cst < 1e8 THEN 0 WHEN q.cst < 5e8 THEN 1 WHEN q.cst < 2e9 THEN 2 WHEN q.cst < 1e10 THEN 3 ELSE 4 END::TINYINT sb, busy.busy FROM q JOIN busy USING (wid) WHERE q.p > 0""", f, "mid, k")
    n = c.execute(f"SELECT count(*), count(DISTINCT (mid, wid)), (SELECT count(*) FROM ps), (SELECT count(*) FROM h) FROM '{f}'").fetchall()[0]
    P(f"{b}: holder rows {n[0]:,} from {n[1]:,} positions (population {n[2]:,} positions; snapshot rows before price / cost join {n[3]:,})"); c.close(); return f

class FE:
    """alternating projections for two sets of fixed effects; drops singletons iteratively"""
    def __init__(s, a, b):
        keep = np.ones(len(a), bool)
        while True:
            ca = np.bincount(a[keep], minlength=a.max() + 1); k2 = keep & (ca[a] > 1)
            if b is not None: cb = np.bincount(b[keep], minlength=b.max() + 1); k2 &= cb[b] > 1
            if k2.sum() == keep.sum(): break
            keep = k2
        s.keep = keep; s.a = pd.factorize(a[keep])[0]; s.b = pd.factorize(b[keep])[0] if b is not None else None
        s.na = np.bincount(s.a).astype(float); s.nb = np.bincount(s.b).astype(float) if b is not None else None
    def dm(s, v, tol=1e-9, it=200):
        v = v[s.keep].astype(float) if len(v) != len(s.a) else v.astype(float).copy()
        for i in range(it):
            v -= (np.bincount(s.a, v) / s.na)[s.a]
            if s.b is None: return v
            d = (np.bincount(s.b, v) / s.nb)[s.b]; v -= d
            if np.sqrt((d * d).mean()) < tol: break
        return v

def ols2(y, X, cl1, cl2, cl12):
    ss = (X * X).sum(0); X = X[:, (ss > 1e-9 * len(X)) | (np.arange(X.shape[1]) < 2)]   # D: controls with no variation inside a subset (e.g. an age bin impossible at one tau) are dropped; the two regressors are kept
    XX = X.T @ X; bt = np.linalg.solve(XX, X.T @ y); e = y - X @ bt; S = X * e[:, None]; iv = np.linalg.inv(XX)
    def M(cl):
        g = pd.factorize(cl)[0]; G = np.column_stack([np.bincount(g, S[:, j]) for j in range(S.shape[1])]); return G.T @ G
    V = iv @ (M(cl1) + M(cl2) - M(cl12)) @ iv; return bt, V

def run(d, spec, thr=.10, lab=None, cache=None):
    """returns beta = coef(loser) - coef(winner) in points, its se, n, and the two coefficients"""
    xl = (d.g < -thr).to_numpy(float) if lab is None else lab[0]; xw = (d.g > thr).to_numpy(float) if lab is None else lab[1]; y = d.y.to_numpy(float) * 100
    w = d.wid.to_numpy(); m = d.mid.to_numpy(); pos = m.astype(np.int64) * 40_000_000 + w
    if spec == "S1":
        X = np.column_stack([np.ones(len(y)), xl, xw]); bt, V = ols2(y, X, w, m, pos); i, j = 1, 2; n = len(y)
    elif spec == "S2":
        fe = FE(pd.factorize(w)[0], None); X = np.column_stack([fe.dm(xl), fe.dm(xw)]); bt, V = ols2(fe.dm(y), X, w[fe.keep], m[fe.keep], pos[fe.keep]); i, j = 0, 1; n = fe.keep.sum()
    else:
        cache = {} if cache is None else cache
        if "fe" not in cache: cell = pd.factorize(d.mid.to_numpy().astype(np.int64) * 16 + d.k.to_numpy())[0]; cache["fe"] = FE(pd.factorize(w)[0], cell)
        fe = cache["fe"]
        if "Z" not in cache:
            Z = [fe.dm((d.ab.to_numpy() == a).astype(float)) for a in range(1, 5)] + [fe.dm((d.sb.to_numpy() == s_).astype(float)) for s_ in range(1, 5)]; cache["Z"] = np.column_stack(Z); cache["y"] = fe.dm(y)
        X = np.column_stack([fe.dm(xl), fe.dm(xw), cache["Z"]]); bt, V = ols2(cache["y"], X, w[fe.keep], m[fe.keep], pos[fe.keep]); i, j = 0, 1; n = fe.keep.sum()
    b_ = bt[i] - bt[j]; se = np.sqrt(V[i, i] + V[j, j] - 2 * V[i, j]); return dict(beta=b_, se=se, lo=b_ - 1.96 * se, hi=b_ + 1.96 * se, b_loser=bt[i], b_winner=bt[j], n=int(n))

blocks = sys.argv[1:]; res = []; extra = []
if os.environ.get("P5_BUILD_ONLY"):
    for b in blocks: build(b)
    P.done(); sys.exit(0)
for b in blocks:
    t0 = time.time(); f = build(b); d = pd.read_parquet(f)
    if len(d) > CAP:
        u = d.mid.unique(); keep = set(u[(pd.util.hash_array(u) % 10_000) < int(10_000 * CAP / len(d))]); d = d[d.mid.isin(keep)]; P(f"{b}: subsampled tokens by hash to {len(d):,} rows")
    d = d.reset_index(drop=True); CA = {}
    P(f"\n================ {b}: holder rows {len(d):,}, positions {d.groupby(['mid', 'wid']).ngroups:,}, wallets {d.wid.nunique():,}, tokens {d.mid.nunique():,}")
    P("   share selling before the next snapshot, by paper return (raw):\n" + d.assign(paper=pd.cut(d.g, [-np.inf, -.5, -.1, .1, .5, np.inf], labels=["a < -40%", "b -40..-10%", "c even", "d +10..+65%", "e > +65%"])).groupby("paper", observed=True).agg(rows=("y", "size"), sells=("y", "mean")).round(4).to_string())
    for s in ("S1", "S2", "S3"):
        r = run(d, s, cache=CA if s == "S3" else None); res.append(dict(block=b, spec=s, **r)); P(f"   {s}: beta {r['beta']:+.2f} points [{r['lo']:+.2f}, {r['hi']:+.2f}]  (loser {r['b_loser']:+.2f}, winner {r['b_winner']:+.2f} vs even; n {r['n']:,})")
    # checks
    rng = np.random.default_rng(0); cell = d.mid.to_numpy().astype(np.int64) * 16 + d.k.to_numpy(); o = np.lexsort((rng.random(len(d)), cell)); o0 = np.argsort(cell, kind="stable"); gp = np.empty(len(d)); gp[o0] = d.g.to_numpy()[o]
    r = run(d, "S3", lab=((gp < -.1).astype(float), (gp > .1).astype(float)), cache=CA); extra.append(dict(block=b, check="placebo (labels permuted in token x tau)", **r))
    for thr in (.05, .25): extra.append(dict(block=b, check=f"threshold {thr}", **run(d, "S3", thr=thr, cache=CA)))
    for k in sorted(d.k.unique()):
        s_ = d[d.k == k].reset_index(drop=True)
        if len(s_) > 5000: extra.append(dict(block=b, check=f"tau {TAU[k]} s", **run(s_, "S3")))
    for bz in (True, False):
        s_ = d[d.busy == bz].reset_index(drop=True); extra.append(dict(block=b, check=f"busy wallets (>= 200 launches) = {bz}", **run(s_, "S3")))
    P("   checks:\n" + pd.DataFrame([e for e in extra if e["block"] == b]).drop(columns="block").round(3).to_string(index=False)); P(f"{b} done {time.time() - t0:.0f}s"); del d, CA; gc.collect()
R = pd.DataFrame(res); E = pd.DataFrame(extra); tag = "_".join(blocks); R.to_csv(f"{OUT}/p5_main_{tag}.csv", index=False); E.to_csv(f"{OUT}/p5_checks_{tag}.csv", index=False)
P("\nMAIN (beta = extra chance in points of selling a paper loser rather than a paper winner before the next snapshot)\n" + R.round(3).to_string(index=False))
cf = R[(R.spec == "S3") & R.block.isin(CONF)]
if len(cf) == 5:
    up, dn = int((cf.lo > 0).sum()), int((cf.hi < 0).sum()); P(f"\nP5 VERDICT: S3 interval above 0 in {up} of 5, below 0 in {dn} of 5 -> " + ("REVERSE DISPOSITION CONFIRMED" if up >= 4 else "CLASSIC DISPOSITION CONFIRMED" if dn >= 4 else "NOT SETTLED"))
P.done()
