#!/usr/bin/env python3
"""s3_meteora.py -- 21.2 S3 (#26 Meteora Token-2022 concentration on B08..B12, imp22's definitions) and C14 / C29 (#24 enrichment: all creators, >= 2 and >= 20 launches, init-observed pools). Program events decoded once with idea26.py's own extraction."""
from mv_lib import *; import glob, base64; sys.path.insert(0, L.PROJ); import idea26_lib as I
from multiprocessing import Pool
c = L.connect(); c.execute("SET memory_limit='3GB'"); c.execute("SET threads=3"); P = L.Log(f"{O}/s3_meteora.txt"); D = f"{O}/prog"; os.makedirs(D, exist_ok=True); t00 = time.time(); Q = lambda s: c.execute(s).df(); J = "json_extract_string(payload, '$.%s')"
src = open(f"{L.PROJ}/idea26.py").read(); sel = src[src.index("select topic, slot, block_time"):src.index("from read_parquet('{R}/program/*.parquet')")]
for f in sorted(glob.glob(f"{L.ROOT}/*/program/*.parquet")):
    o = f"{D}/{os.path.basename(f)}"
    if not os.path.exists(o): c.execute(f"COPY ({sel} FROM read_parquet('{f}')) TO '{o}.tmp' (FORMAT PARQUET, COMPRESSION ZSTD)"); os.replace(o + ".tmp", o)
P(f"decoded {len(glob.glob(D + '/*.parquet'))} program files {time.time() - t00:.0f}s"); PE = f"read_parquet('{D}/*.parquet')"
WQ = I.WSOL_B64; T22 = base64.b64encode(I.b58dec(I.TOKEN_2022)).decode(); K = 10; OBS = 54000; rng = np.random.default_rng(26)
c.execute(f"""CREATE TABLE ini AS SELECT pool, min(slot) s, min(block_time) t, min_by(trader, slot) creator, any_value(quote_b64) q FROM {PE} WHERE topic LIKE '%initialize_virtual_pool_with_spl_token' GROUP BY 1""")
c.execute(f"""CREATE TABLE fs AS SELECT pool, min(slot) s, min(block_time) t, any_value(prog_b64) prog FROM {PE} WHERE topic LIKE '%meteora%swap%' AND quote_b64 = '{WQ}' AND swap_mode IS DISTINCT FROM '2' GROUP BY 1""")
P("pools with init", Q("SELECT count(*) n FROM ini").n[0], "pools with a wSOL swap", Q("SELECT count(*) n FROM fs").n[0], "of them Token-2022", Q(f"SELECT count(*) n FROM fs WHERE prog = '{T22}'").n[0])
W = {"SEP gate": ("2026-09-09 12:00:00+00", "2026-09-12 09:14:00+00")}; W.update({b: ((L.ts(L.WIN[b][0]) + pd.Timedelta(hours=24)).strftime(L.F), (L.ts(L.WIN[b][1]) - pd.Timedelta(hours=6)).strftime(L.F)) for b in ("B08", "B09", "B10", "B11", "B12")})
def cls(r): return I.classify_dir(*r)
def exc(d, g):
    n = d.groupby("pool", sort=False).size(); d = d[d.pool.isin(n[n >= K].index)]; d = d.groupby("pool", sort=False).head(K)
    if d.pool.nunique() < 30: return dict(group=g, n=d.pool.nunique())
    S_ = d.amt.astype(float).values.reshape(-1, K); co = d.groupby("pool", sort=False).trader.transform(lambda x: pd.factorize(x)[0]).values.reshape(-1, K); k = S_.sum(1) > 0; S_, co = S_[k], co[k]; N = len(S_)
    def t1(s): a = np.zeros((N, K)); np.add.at(a, (np.repeat(np.arange(N), K), co.ravel()), s.ravel()); return a.max(1) / s.sum(1)
    o = t1(S_); nu = np.mean([t1(rng.choice(S_.ravel(), S_.shape)) for _ in range(20)], axis=0); e = o - nu; bs = [rng.choice(e, N).mean() for _ in range(1000)]; return dict(group=g, n=N, top1=np.median(o), null=np.median(nu), excess=e.mean(), lo=np.percentile(bs, 2.5), hi=np.percentile(bs, 97.5), buyers=np.median(co.max(1) + 1))
R = []
for w, (a, z) in W.items():
    c.execute(f"CREATE OR REPLACE TABLE lp AS SELECT pool, s, 'meteora_init' g FROM ini WHERE q = '{WQ}' AND t BETWEEN TIMESTAMPTZ '{a}' AND TIMESTAMPTZ '{z}' UNION ALL SELECT pool, s, 'meteora_t22' FROM fs WHERE prog = '{T22}' AND t BETWEEN TIMESTAMPTZ '{a}' AND TIMESTAMPTZ '{z}' AND pool NOT IN (SELECT pool FROM ini)")
    z6 = (L.ts(z) + pd.Timedelta(hours=7)).strftime(L.F)
    e = Q(f"""SELECT pool, g, trader, amt, base_b64, prog_b64, in_b64, out_b64, rn FROM (SELECT x.*, lp.g, row_number() OVER (PARTITION BY x.pool ORDER BY x.slot, x.block_time) rn FROM (SELECT DISTINCT ON (payload_hash) * FROM {PE} WHERE block_time BETWEEN TIMESTAMPTZ '{a}' AND TIMESTAMPTZ '{z6}' AND topic LIKE '%meteora%swap%' AND swap_mode IS DISTINCT FROM '2' AND quote_b64 = '{WQ}') x JOIN lp USING (pool) WHERE x.slot <= lp.s + {OBS}) WHERE rn <= 60 ORDER BY pool, rn""")
    with Pool(3) as p: e["d"] = p.map(cls, list(e[["trader", "base_b64", "prog_b64", "in_b64", "out_b64"]].itertuples(index=False, name=None)), chunksize=2000)
    good = set(e[(e.rn == 1) & (e.d == "buy")].pool); b = e[e.pool.isin(good) & (e.d == "buy")]
    for g in ("meteora_init", "meteora_t22"): r = exc(b[b.g == g], g); r.update(window=w, launches=e[(e.rn == 1) & (e.d == "buy") & (e.g == g)].pool.nunique()); R.append(r)
    y = Q(f"""WITH x AS (SELECT DISTINCT ON (payload_hash) * FROM {PE} WHERE topic LIKE '%raydium_launchpad%' AND quote_b64 = '{WQ}' AND block_time BETWEEN TIMESTAMPTZ '{a}' - INTERVAL 24 HOUR AND TIMESTAMPTZ '{z6}'), f AS (SELECT pool, min(slot) s, min(block_time) t, arg_min(topic, (slot, block_time)) ft FROM x GROUP BY 1 HAVING min(block_time) >= TIMESTAMPTZ '{a}' AND min(block_time) <= TIMESTAMPTZ '{z}')
        SELECT x.pool, x.trader, x.amt FROM x JOIN f USING (pool) WHERE ft LIKE '%buy%' AND topic LIKE '%buy%' AND slot - s <= {OBS} ORDER BY pool, slot, block_time"""); r = exc(y, "raydium"); r.update(window=w, launches=y.pool.nunique()); R.append(r); P(w, f"{time.time() - t00:.0f}s")
R = pd.DataFrame(R)[["window", "group", "launches", "n", "top1", "null", "excess", "lo", "hi", "buyers"]]; R.to_csv(f"{O}/s3_meteora.csv", index=False); P("\nS3 first-10-buys excess (gate: init +0.0797, t22 +0.3139, raydium +0.0451):\n" + R.round(4).to_string(index=False))
t = R[(R.group == "meteora_t22") & (R.window != "SEP gate")]; P("PRESENT in", int(((t.excess >= .15) & (t.lo > 0)).sum()), "of 5; within +-0.05 of +0.314 in", int(((t.excess - .314).abs() <= .05).sum()), "of 5")
# C14 / C29
c.execute(f"CREATE TABLE l AS SELECT mint, creator, ct FROM '{O}/launch.parquet'"); X = []
V = {"SEP": ("2026-09-08 12:10:01+00", "2026-09-12 15:04:00+00"), **{b: (L.WIN[b][0], (L.ts(L.WIN[b][0]) + pd.Timedelta(days=4.12)).strftime(L.F)) for b in ("B08", "B09", "B10", "B11", "B12")}}
for w, (a, z) in V.items():
    bt = f"BETWEEN TIMESTAMPTZ '{a}' AND TIMESTAMPTZ '{z}'"; fs = L.files("trade", a, z); c.execute(f"CREATE OR REPLACE TABLE cr AS SELECT creator u, count(*) n FROM l WHERE ct {bt} GROUP BY 1"); c.execute(f"CREATE OR REPLACE TABLE tr AS SELECT DISTINCT trade_user u FROM read_parquet({fs!r}) WHERE block_time {bt}")
    c.execute(f"CREATE OR REPLACE TABLE mi AS SELECT DISTINCT trader u FROM {PE} WHERE topic LIKE '%initialize_virtual_pool_with_spl_token' AND block_time {bt}")
    r = Q("""SELECT (SELECT count(*) FROM mi) init_wallets, count(*) creators, avg((mi.u IS NOT NULL)::INT) s_all, avg((mi.u IS NOT NULL)::INT) FILTER (n >= 2) s_ge2, avg((mi.u IS NOT NULL)::INT) FILTER (n >= 20) s_ge20, sum((mi.u IS NOT NULL)::INT) FILTER (n >= 2) k_ge2, sum((mi.u IS NOT NULL)::INT) FILTER (n >= 20) k_ge20, avg((n = 1)::INT) one_shot FROM cr LEFT JOIN mi USING (u)""").iloc[0].to_dict()
    r["base"] = Q("SELECT avg((mi.u IS NOT NULL)::INT) v FROM tr LEFT JOIN mi USING (u)").v[0]; r["scope"] = Q(f"SELECT avg((i.pool IS NOT NULL)::INT) v FROM (SELECT DISTINCT pool FROM {PE} WHERE topic LIKE '%meteora%swap%' AND block_time {bt}) LEFT JOIN (SELECT DISTINCT pool FROM {PE} WHERE topic LIKE '%initialize_virtual_pool%' AND block_time {bt}) i USING (pool)").v[0]; X.append({"window": w, **r})
X = pd.DataFrame(X)
for k in ("all", "ge2", "ge20"): X["enr_" + k] = X["s_" + k] / X.base
P("\nC14 / C29 #24: share of creators who also open Meteora pools, and enrichment over all traders (gate SEP 0.98%, 8.29x, >= 20: 2.72%, scope 48.7%):\n" + X.round(5).to_string(index=False)); X.to_csv(f"{O}/c14_c29.csv", index=False)
h = X.iloc[1:]; s = X.iloc[0]; P("share relative to SEP, per block: all", (h.s_all / s.s_all).round(2).tolist(), "| >= 2 launches", (h.s_ge2 / s.s_ge2).round(2).tolist(), "| >= 20", (h.s_ge20 / s.s_ge20).round(2).tolist()); P(f"FINISHED {time.time() - t00:.0f}s")
