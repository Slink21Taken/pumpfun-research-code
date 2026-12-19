#!/usr/bin/env python3
"""y3_raw_claims.py -- answers W1-W6 of extended_validation.txt 20.11 from out/swap_extract/all (written by y1_raw_keep.py)."""
import sys, glob; sys.path.insert(0, "./swap_run"); from i_lib import *
A = f"{X}/all"; P = L.Log(f"{O}/y3_raw_claims.txt"); c = con("4GB"); pd.set_option("display.width", 300); pd.set_option("display.max_columns", 40); pd.set_option("display.max_rows", 200); WSQ = f"'{WS}'"
c.execute("CREATE TABLE b AS SELECT * FROM (VALUES " + ",".join(f"('{b}', TIMESTAMPTZ '{L.WIN[b][0]}', TIMESTAMPTZ '{L.WIN[b][1]}')" for b in B) + ") t(b, a, z)")
Q = lambda s: c.execute(s).df(); S = lambda d, n=3: d.round(n).to_string(index=False); n1 = len(glob.glob(f"{A}/amt/*.parquet")); P("files", n1); assert n1 == 121
# one row per pool
c.execute(f"""CREATE TABLE pl AS SELECT dex, pool, arg_max(m1, n) m1, arg_max(m2, n) m2, sum(n) n, min(t0) t0, max(t1) t1, sum(sol) sol FROM read_parquet('{A}/pools_all/*.parquet') GROUP BY 1, 2""")
c.execute(f"COPY pl TO '{X}/pools_every_dex.parquet' (FORMAT PARQUET, COMPRESSION ZSTD)"); P("W4 every pool:\n" + S(Q("SELECT dex, count(*) pools, sum(n)::BIGINT swaps, sum(sol) sol FROM pl GROUP BY 1 ORDER BY 3 DESC"), 0))
# W1
P("\nW1 curve swaps of the swap table without a row in the trade table, per block:\n" + S(Q(f"SELECT b, sum(n)::BIGINT n, (sum(n) - sum(hit))::BIGINT missing, 1 - sum(hit) / sum(n) share, count(DISTINCT h) AS n_hours, count(DISTINCT h) FILTER (n - hit > .01 * n) AS hours_gt1pct FROM read_parquet('{A}/pf_hour/*.parquet') JOIN b ON h BETWEEN a AND z GROUP BY 1 ORDER BY 1"), 5))
P("hours with the most missing curve swaps:\n" + S(Q(f"SELECT h, sum(n)::BIGINT n, (sum(n) - sum(hit))::BIGINT missing FROM read_parquet('{A}/pf_hour/*.parquet') GROUP BY 1 ORDER BY 3 DESC LIMIT 15")))
P("what they are:\n" + S(Q(f"SELECT count(*) n, count(DISTINCT signature) sigs, count(DISTINCT mint) mints, avg((mint LIKE '%pump')::INT) pump_suffix, avg((input_mint = {WSQ} OR output_mint = {WSQ})::INT) wsol_leg, count(DISTINCT slot) slots FROM read_parquet('{A}/pf_unmatched/*.parquet')")))
# W2
cf = sorted(glob.glob(f"{L.ROOT}/*/create/*.parquet")); c.execute(f"CREATE TABLE cr AS SELECT mint, min(block_time) ct FROM read_parquet({cf!r}) GROUP BY 1")
c.execute(f"CREATE TABLE pm AS SELECT mint, any_value(pool) pool, sum(n)::BIGINT n, min(t0) t0 FROM read_parquet('{A}/pf_mint/*.parquet') GROUP BY 1")
P("\nW2 mints with curve swaps, by block of their first swap: share without a create row\n" + S(Q("SELECT b, count(*) mints, avg((cr.mint IS NULL)::INT) no_create, sum(n) FILTER (cr.mint IS NULL) / sum(n) swaps_on_them FROM pm LEFT JOIN cr USING (mint) JOIN b ON t0 BETWEEN a AND z GROUP BY 1 ORDER BY 1")))
c.execute(f"""CREATE TABLE ms AS SELECT cr.mint, cr.ct, coalesce(sum(x.n), 0) n FROM cr LEFT JOIN (SELECT mint, n FROM pm UNION ALL SELECT CASE WHEN m1 LIKE '%pump' AND m1 <> {WSQ} THEN m1 ELSE m2 END, n FROM pl WHERE dex <> 'pumpfun') x USING (mint) GROUP BY 1, 2""")
P("fan-out: swaps per created mint (logged, window-restricted: zero-swap 9.72%):\n" + S(Q("WITH k AS (SELECT b, n, percent_rank() OVER (PARTITION BY b ORDER BY n) r FROM ms JOIN b ON ct BETWEEN a AND z) SELECT b, count(*) mints, avg((n = 0)::INT) zero_swaps, median(n) med, sum(n) FILTER (r >= .99) / sum(n) top1pct, sum(n) FILTER (r >= .95) / sum(n) top5pct FROM k GROUP BY 1 ORDER BY 1")))
# W3
H = Q(f"SELECT h, dex, sum(n) n, sum(sol) sol FROM read_parquet('{A}/hourly/*.parquet') GROUP BY 1, 2"); H.to_parquet(f"{X}/hourly_by_dex.parquet"); H["h"] = pd.to_datetime(H.h, utc=True); H["day"] = H.h.dt.floor("D")
D = H.pivot_table(index="day", columns="dex", values="n", aggfunc="sum"); D["hours"] = H.groupby("day").h.nunique(); P("\nW3 swaps per day and DEX (million):\n" + (D.div(1e6).assign(hours=D.hours)).round(2).to_string())
sys.path.insert(0, L.PROJ); import regime_scan_full as RS; rng = np.random.default_rng(20261212); g = pd.date_range(H.h.min().ceil("h") + pd.Timedelta(hours=1), H.h.max().floor("h") - pd.Timedelta(hours=1), freq="h")
hol = [(a.floor("h"), z.floor("h")) for a, z in L.holes("swap", 5)]; bad = np.array([any(a <= x <= z for a, z in hol) for x in g]); P(f"hours {len(g)}, masked as file holes {bad.sum()}")
g = g[:len(g) // 24 * 24]; bad = bad[:len(g)]
def split(y):   # the original method of regime_scan_full.py (hour-of-day removed, day-block permutation)
    o, k, p = RS.perm_test(y, 2000, rng); return g[k], np.nanmean(y[k:]) / np.nanmean(y[:k]) - 1, p
rs = []
for m in ("n", "sol"):
    for d in sorted(H.dex.unique()):
        s = H[H.dex == d].set_index("h")[m].reindex(g).astype(float).values.copy(); s[bad | RS.mask_hours(pd.Series(np.nan_to_num(s))).values] = np.nan
        if np.isfinite(s).sum() > 800: t, e, p = split(s); rs.append((m, d, t, e, p))
RR = pd.DataFrame(rs, columns=["series", "dex", "break", "change", "p"]).sort_values("p"); m = len(RR); RR["q"] = (RR.p * m / np.arange(1, m + 1))[::-1].cummin()[::-1]; P("largest level shift per series (addendum (m)'s test, BH):\n" + S(RR, 4))
# W4 + W5: rebuild val15's rows
BLK = pd.Timedelta(hours=19.65); W = [("SEP-T", L.ts("2026-09-07 16:30:00"))] + [(f"AUG-{k + 1}", L.ts("2026-08-16") + k * BLK) for k in range(6)]; OT = sorted(glob.glob(f"{L.ROOT}/*/other/*.parquet")); T1, T2, T3 = [], [], []
c.execute("CREATE TABLE pk AS SELECT pool, arg_max(dex, n) dex, arg_max(CASE WHEN m1 LIKE '%pump' THEN m1 ELSE m2 END, n) pmint FROM pl GROUP BY 1"); c.execute("CREATE TABLE mv AS SELECT mint, sum(n) n, arg_max(dex, n) dex FROM (SELECT m1 mint, dex, n FROM pl UNION ALL SELECT m2, dex, n FROM pl) GROUP BY 1")
for nme, t0 in W:
    t1 = min(t0 + BLK, L.ts("2026-09-08 12:09:00")) if nme == "SEP-T" else t0 + BLK; tf = L.files("trade", t0, t1 + pd.Timedelta(hours=6)); bt = f"block_time BETWEEN TIMESTAMPTZ '{t0}' AND TIMESTAMPTZ '{t1}'"
    c.execute(f"CREATE OR REPLACE TABLE tr AS SELECT DISTINCT ON (payload_hash) from_wallet f, to_wallet t, token_address m, block_time bt, signature sg FROM read_parquet({OT!r}) WHERE {bt} AND from_wallet <> to_wallet")
    c.execute("CREATE OR REPLACE TABLE hub AS SELECT w FROM (SELECT f w, t cp FROM tr UNION ALL SELECT t, f FROM tr) GROUP BY w HAVING count(DISTINCT cp) >= 100"); c.execute("CREATE OR REPLACE TABLE t2 AS SELECT * FROM tr WHERE f NOT IN (SELECT w FROM hub) AND t NOT IN (SELECT w FROM hub)")
    c.execute(f"CREATE OR REPLACE TABLE bu AS SELECT trade_user w, mint, block_time bt FROM read_parquet({tf!r}) WHERE ix_name LIKE 'buy%' AND block_time BETWEEN TIMESTAMPTZ '{t0}' AND TIMESTAMPTZ '{t1 + pd.Timedelta(minutes=10)}'")
    c.execute("CREATE OR REPLACE TABLE p20 AS SELECT e.f root, e.t w, min_by(b.mint, epoch(b.bt) - epoch(e.bt)) mint FROM t2 e JOIN bu b ON b.w = e.t AND epoch(b.bt) - epoch(e.bt) BETWEEN 0 AND 600 GROUP BY 1, 2")
    T1.append(Q(f"SELECT '{nme}' w, count(*) n, avg((pk.pool IS NOT NULL)::INT) root_is_a_pool, avg((dex = 'pumpfun' AND pmint = mint)::INT) own_curve, avg((dex = 'pumpfun' AND pmint <> mint)::INT) other_curve, avg((dex = 'pumpswap')::INT) pumpswap_pool, avg((dex NOT IN ('pumpfun', 'pumpswap'))::INT) other_dex_pool FROM p20 LEFT JOIN pk ON pk.pool = p20.root"))
    T2.append(Q(f"""WITH ta AS (SELECT m, count(*) nt FROM t2 GROUP BY 1 HAVING count(*) >= 10), tc AS (SELECT mint, count(DISTINCT payload_hash) n FROM read_parquet({tf!r}) WHERE block_time BETWEEN TIMESTAMPTZ '{t0}' AND TIMESTAMPTZ '{t1 + pd.Timedelta(hours=6)}' GROUP BY 1)
        SELECT '{nme}' w, count(*) mints, avg((coalesce(mv.n, 0) >= 10)::INT) traded_ge10, avg((coalesce(mv.n, 0) = 0)::INT) no_swap_at_all, median(mv.n) med_swaps, avg((mv.dex = 'pumpswap')::INT) mostly_pumpswap, avg((mv.dex NOT IN ('pumpswap', 'pumpfun'))::INT) mostly_other_dex, sum(nt) FILTER (coalesce(mv.n, 0) < 10) / sum(nt) transfers_on_untraded FROM ta LEFT JOIN tc ON tc.mint = m LEFT JOIN mv ON mv.mint = m WHERE coalesce(tc.n, 0) <= 2"""))
    c.execute(f"CREATE OR REPLACE TABLE xs AS SELECT signature sg, arg_min(dex, CASE dex WHEN 'pumpfun' THEN 0 WHEN 'pumpswap' THEN 1 ELSE 2 END) dex FROM read_parquet('{A}/xfer/*.parquet') WHERE signature IN (SELECT sg FROM tr) GROUP BY 1")
    T3.append(Q(f"SELECT '{nme}' w, count(*) transfers, avg((dex = 'pumpfun')::INT) curve_swap, avg((dex = 'pumpswap')::INT) pumpswap, avg((dex NOT IN ('pumpfun', 'pumpswap'))::INT) other_dex, avg((dex IS NULL)::INT) no_swap FROM (SELECT DISTINCT sg, f, t, m FROM tr) LEFT JOIN xs USING (sg)"))
P("\nW4 / C21: what are the funding roots of #20 (rows)?\n" + S(pd.concat(T1).fillna(0))); P("\nW5 / C23: #23 'transfer-only' mints looked up on every DEX (whole 60 days):\n" + S(pd.concat(T2))); P("\nW5 transfer rows by what their transaction is:\n" + S(pd.concat(T3).fillna(0)))
P("C25 logged #22 targets / #20 roots:\n" + S(Q("SELECT pool, dex, pmint FROM pk WHERE " + " OR ".join(f"pool LIKE '{x}%'" for x in ["G2JSnKec", "J6xPTicm", "HDcWj8et", "ALvPLZiz", "AcS2Yz2q", "GdkUHv1A", "Cdtv57WV", "Aq2X97mN", "5gZs23vT", "8sa1EfP3", "Azf8P65n", "En7cNJ5m", "CLtipesN", "8otXSfow", "GHqx9Prm", "F1uZRJ7t", "9d5WeLFX"]))))
# W6
P("\nW6 exact-amount fingerprints, buys (wallets) per block on PumpSwap:\n" + Q(f"SELECT b, amt, count(*) || ' (' || count(DISTINCT trader) || ')' v FROM read_parquet('{A}/amt/*.parquet') JOIN b ON block_time BETWEEN a AND z GROUP BY 1, 2").pivot(index="b", columns="amt", values="v").to_string())
P("of these in the graduation slot of a corpus graduate:\n" + Q(f"SELECT b, amt, avg((slot = gslot)::INT) v FROM read_parquet('{A}/amt/*.parquet') JOIN {POOLS} p USING (pool) JOIN b ON block_time BETWEEN a AND z WHERE slot <= gslot + 5 GROUP BY 1, 2").pivot(index="b", columns="amt", values="v").round(3).to_string()); P("FINISHED")
