#!/usr/bin/env python3
"""t6_custom.py -- T6 custom curves, exactly as PREREG A5: classify the quote first, identifiable iff >= 200 custom-curve SOL-quoted launches, then within-creator FE regressions (BH over 3 tests).
Window: SEP clean window creates 2026-09-08 12:10 -> 09-12 09:00 UTC (6 h follow-up for graduation before the swap/trade tables end), deduped by mint.  Output out/todo/t6_custom.txt"""
import sys, glob, time
sys.path.insert(0, ".")
import numpy as np, pandas as pd, duckdb
from scipy.stats import norm
PROJ = "."; WS = "So11111111111111111111111111111111111111112"
ROOT = glob.glob(f"{PROJ}/hf_cache/datasets--Slinky21--Pumpfun_v2_dataset/snapshots/*/p01_2026-08_to_2026-11")[0]
LOG = open(f"{PROJ}/out/todo/t6_custom.txt", "w")
def P(*a):
    s = " ".join(str(x) for x in a); print(s, flush=True); LOG.write(s + "\n"); LOG.flush()
con = duckdb.connect(); con.execute("SET TimeZone='UTC'; SET memory_limit='5GB'; SET threads=4; SET temp_directory='./duckdb_tmp'; SET preserve_insertion_order=false")
F = lambda t: sorted(glob.glob(f"{ROOT}/2026-09_d01-12/{t}/*.parquet"))
W0, W1 = "2026-09-08 12:10:00+00", "2026-09-12 09:00:00+00"
P(f"# t6_custom {time.strftime('%Y-%m-%d %H:%M:%S UTC', time.gmtime())}; creates {W0} -> {W1}")
con.execute(f"""CREATE TABLE cr AS SELECT mint, creator, block_time ct, virtual_sol_reserves v0, virtual_token_reserves t0, real_token_reserves r0, is_mayhem_mode mh FROM (
   SELECT *, row_number() OVER (PARTITION BY mint ORDER BY block_time, payload_hash) rn FROM read_parquet({F('create')!r}) WHERE block_time BETWEEN TIMESTAMPTZ '{W0}' AND TIMESTAMPTZ '{W1}') WHERE rn = 1""")
con.execute(f"""CREATE TABLE tr AS SELECT * FROM (SELECT t.mint, t.trade_user u, t.is_buy, t.sol_amount, t.virtual_sol_reserves vsr, t.creator_fee_basis_points cfb, t.block_time bt, c.ct, row_number() OVER (PARTITION BY t.payload_hash ORDER BY t.block_time) rn
   FROM read_parquet({F('trade')!r}) t JOIN cr c USING (mint) WHERE t.block_time BETWEEN c.ct AND c.ct + INTERVAL 300 SECOND) WHERE rn = 1""")
con.execute(f"CREATE TABLE gr AS SELECT mint, min(block_time) gt, any_value(pool) pool FROM read_parquet({F('graduate')!r}) GROUP BY 1")
con.execute(f"""CREATE TABLE pq AS SELECT pool, bool_or(input_mint = '{WS}' OR output_mint = '{WS}') has_wsol, count(*) n FROM read_parquet({F('swap')!r}) WHERE pool IN (SELECT pool FROM gr) GROUP BY 1""")
con.execute("""CREATE TABLE d AS SELECT c.mint, c.creator, c.mh, (NOT (c.v0 = 30000000000 AND c.t0 = 1073000000000000 AND c.r0 = 793100000000000)) custom_triple,
   coalesce(a.n_valid60, 0) n_valid60, coalesce(a.cfb60, 0) cfb60, coalesce(a.nb5, 0) nb5, coalesce(a.sol5, 0) sol5,
   (g.gt IS NOT NULL AND g.gt <= c.ct + INTERVAL 6 HOUR) grad6, g.pool IS NOT NULL AND g.gt <= c.ct + INTERVAL 6 HOUR AND p.pool IS NOT NULL AND NOT p.has_wsol AS pool_nonsol, g.gt IS NOT NULL AND p.pool IS NULL AS pool_unknown
   FROM cr c LEFT JOIN (SELECT mint, count(*) FILTER (WHERE bt <= ct + INTERVAL 60 SECOND AND vsr > 0) n_valid60, coalesce(max(cfb) FILTER (WHERE bt <= ct + INTERVAL 60 SECOND), 0) cfb60,
        count(DISTINCT u) FILTER (WHERE is_buy) nb5, sum(sol_amount) FILTER (WHERE is_buy) / 1e9 sol5 FROM tr GROUP BY 1) a USING (mint)
   LEFT JOIN gr g USING (mint) LEFT JOIN pq p ON p.pool = g.pool""")
D = con.execute("SELECT * FROM d").df(); D["custom_cfb"] = ~D.cfb60.isin([0, 30]); D["sol_quoted"] = (D.n_valid60 > 0) & ~D.pool_nonsol.astype(bool)
P(f"launches {len(D):,}; custom by reserve triple {int(D.custom_triple.sum()):,} ({D.custom_triple.mean():.2%}); custom by observed creator_fee_bps not in {{0,30}}: {int(D.custom_cfb.sum()):,} ({D.custom_cfb.mean():.2%})")
P(f"quote classification: no valid-reserve trade in the first 60 s (non-SOL / undetermined): {int((D.n_valid60 == 0).sum()):,} ({(D.n_valid60 == 0).mean():.2%}); graduated-in-6h with a non-wSOL pool: {int(D.pool_nonsol.sum()):,}; graduated with no swap row (kept as SOL-quoted, counted): {int((D.pool_unknown & D.grad6.astype(bool)).sum()):,}")
P(f"SOL-quoted launches {int(D.sol_quoted.sum()):,}; of which custom-by-triple {int((D.sol_quoted & D.custom_triple).sum()):,}; custom-by-cfb {int((D.sol_quoted & D.custom_cfb).sum()):,}; by triple AND cfb {int((D.sol_quoted & D.custom_triple & D.custom_cfb).sum()):,}")
print(D[D.custom_triple].groupby(["sol_quoted"]).size().to_string())
n_id = int((D.sol_quoted & D.custom_triple).sum()); ident = n_id >= 200
P(f"IDENTIFIABLE iff >= 200 custom-curve SOL-quoted launches -> {n_id:,} -> {'IDENTIFIABLE' if ident else 'NOT IDENTIFIABLE'}")
if ident:
    S = D[D.sol_quoted].copy(); both = S.groupby("creator").custom_triple.agg(["min", "max"]); keep = both[(both["min"] == False) & (both["max"] == True)].index; S = S[S.creator.isin(keep)]
    P(f"creators with both custom and standard SOL-quoted launches: {len(keep):,}; launches {len(S):,} (custom {int(S.custom_triple.sum()):,})")
    S["y1"] = S.grad6.astype(float); S["y2"] = np.log1p(S.nb5.astype(float)); S["y3"] = np.log1p(S.sol5.astype(float)); S["x"] = S.custom_triple.astype(float)
    def fe(y):
        yy = S[y] - S.groupby("creator")[y].transform("mean"); xx = S.x - S.groupby("creator").x.transform("mean"); b = float((xx * yy).sum() / (xx * xx).sum()); e = yy - b * xx
        sc = (xx * e).groupby(S.creator).sum(); G = len(sc); se = np.sqrt(G / (G - 1) * (sc ** 2).sum()) / float((xx * xx).sum()); return b, se
    R = []
    for nm, y in [("graduated within 6 h", "y1"), ("log1p(distinct buyers, 5 min)", "y2"), ("log1p(buy SOL, 5 min)", "y3")]:
        b, se = fe(y); p = 2 * (1 - norm.cdf(abs(b / se))); R.append((nm, b, se, p, S[S.x == 1][y].mean(), S[S.x == 0][y].mean()))
    R = pd.DataFrame(R, columns=["outcome", "coef_custom", "se", "p", "mean_custom", "mean_standard"]); o = np.argsort(R.p.values); n = len(R); q = np.empty(n); rr = np.minimum.accumulate((R.p.values[o] * n / (np.arange(n) + 1))[::-1])[::-1]; q[o] = np.minimum(rr, 1); R["q_BH3"] = q
    P(R.to_string(index=False, float_format=lambda v: f"{v:.5g}"))
    P("All three are associational: custom launches are a different curve product (see custom_creator_fee note); the within-creator FE removes creator identity only.")
LOG.close()
