#!/usr/bin/env python3
"""t7_agent_policy.py -- T7: the mayhem agent BwWK17... as a market participant (SEP clean window, mayhem launches created 2026-09-08 12:10 -> 09-12 03:00 UTC so that every launch has >= 12 h of follow-up).
(i) lag-1 association between the agent's side and the side of the previous NON-agent trade in the same mint (odds ratio, 95% cluster-bootstrap CI over mints; 'leans with / against flow' only if the CI excludes 1);
(ii) inventory path (net tokens) at +60 s / +300 s / end of data per mint; (iii) realized cash flow after fees on the curve and a mark-to-market at the last curve price; (iv) who is the counterparty profit pool (non-agent cash flow by class).
Order within a mint: (slot, coalesce(tx_index, 0), block_time); duplicate payload_hash rows removed; direction from ix_name ('buy%' = buy, 'sell' = sell).  Output out/todo/t7_agent_policy.txt"""
import glob, time
import numpy as np, pandas as pd, duckdb
PROJ = "."; AGENT = "BwWK17cbHxwWBKZkUYvzxLcNQ1YVyaFezduWbtm2de6s"
ROOT = glob.glob(f"{PROJ}/hf_cache/datasets--Slinky21--Pumpfun_v2_dataset/snapshots/*/p01_2026-08_to_2026-11")[0]
LOG = open(f"{PROJ}/out/todo/t7_agent_policy.txt", "w")
def P(*a):
    s = " ".join(str(x) for x in a); print(s, flush=True); LOG.write(s + "\n"); LOG.flush()
con = duckdb.connect(); con.execute("SET TimeZone='UTC'; SET memory_limit='4GB'; SET threads=4; SET temp_directory='./duckdb_tmp'; SET preserve_insertion_order=false")
crf = sorted(glob.glob(f"{ROOT}/2026-09_d01-12/create/*.parquet")); trf = sorted(glob.glob(f"{ROOT}/2026-09_d01-12/trade/*.parquet"))
con.execute(f"""CREATE TABLE m AS SELECT mint, min_by(creator, block_time) creator, min(block_time) ct FROM read_parquet({crf!r}) WHERE is_mayhem_mode GROUP BY 1
   HAVING min(block_time) BETWEEN TIMESTAMPTZ '2026-09-08 12:10:00+00' AND TIMESTAMPTZ '2026-09-12 03:00:00+00'""")
con.execute(f"""CREATE TABLE t AS SELECT * FROM (SELECT t.mint, t.trade_user u, t.slot, coalesce(t.tx_index, 0) txi, t.block_time bt, CASE WHEN t.ix_name LIKE 'buy%' THEN 1 WHEN t.ix_name = 'sell' THEN 0 END b,
   t.sol_amount / 1e9 sol, t.token_amount tok, (coalesce(t.fee, 0) + coalesce(t.creator_fee, 0)) / 1e9 fee, CAST(t.virtual_sol_reserves AS DOUBLE) / nullif(CAST(t.virtual_token_reserves AS DOUBLE), 0) px,
   row_number() OVER (PARTITION BY t.payload_hash ORDER BY t.block_time) rn FROM read_parquet({trf!r}) t WHERE t.mint IN (SELECT mint FROM m) AND (t.ix_name LIKE 'buy%' OR t.ix_name = 'sell')) WHERE rn = 1""")
con.execute("CREATE TABLE o AS SELECT *, row_number() OVER (PARTITION BY mint ORDER BY slot, txi, bt) k FROM t")
n = con.execute("SELECT count(*), count(DISTINCT mint), sum((u = '" + AGENT + "')::INT), count(DISTINCT mint) FILTER (WHERE u = '" + AGENT + "') FROM o").fetchone()
P(f"# t7_agent_policy {time.strftime('%Y-%m-%d %H:%M:%S UTC', time.gmtime())}: mayhem launches in window {con.execute('SELECT count(*) FROM m').fetchone()[0]:,}; trade rows {n[0]:,} on {n[1]:,} mints; agent trades {n[2]:,} on {n[3]:,} mints ({n[3] / n[1]:.1%} of mints)")
# ---- (i) lag-1
con.execute(f"""CREATE TABLE lag AS SELECT mint, k, b, u, (SELECT 1) one FROM o""")
L = con.execute(f"""WITH x AS (SELECT mint, k, b, u, last_value(CASE WHEN u != '{AGENT}' THEN b END IGNORE NULLS) OVER (PARTITION BY mint ORDER BY k ROWS BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING) prev_b FROM o)
   SELECT mint, sum((b = 1 AND prev_b = 1)::INT) bb, sum((b = 1 AND prev_b = 0)::INT) bs, sum((b = 0 AND prev_b = 1)::INT) sb, sum((b = 0 AND prev_b = 0)::INT) ss FROM x WHERE u = '{AGENT}' AND prev_b IS NOT NULL GROUP BY 1""").df()
def OR(d):
    a, b_, c, e = (d.bb.sum() + .5), (d.bs.sum() + .5), (d.sb.sum() + .5), (d.ss.sum() + .5); return (a * e) / (b_ * c)
rng = np.random.default_rng(20261208); cnt = L[["bb", "bs", "sb", "ss"]].to_numpy(); orig = OR(L)
boots = []
for _ in range(1000):
    idx = rng.integers(0, len(L), len(L)); s = cnt[idx].sum(0) + .5; boots.append((s[0] * s[3]) / (s[1] * s[2]))
lo, hi = np.percentile(boots, [2.5, 97.5]); tot = cnt.sum(0)
P(f"\n(i) lag-1: agent trades with a previous non-agent trade: {tot.sum():,} on {len(L):,} mints.  rows = agent side, cols = previous non-agent side")
P(f"      prev BUY   prev SELL\n  agent BUY   {tot[0]:>9,} {tot[1]:>9,}\n  agent SELL  {tot[2]:>9,} {tot[3]:>9,}")
P(f"  P(agent buys | prev buy) = {tot[0] / (tot[0] + tot[2]):.4f}; P(agent buys | prev sell) = {tot[1] / (tot[1] + tot[3]):.4f}; odds ratio {orig:.3f}, 95% cluster-bootstrap CI [{lo:.3f}, {hi:.3f}] -> " + ("LEANS WITH flow" if lo > 1 else "LEANS AGAINST flow" if hi < 1 else "no lean (CI includes 1)"))
# ---- (ii) inventory
A = con.execute(f"""SELECT o.mint, o.k, o.b, o.tok, o.sol, o.fee, o.px, epoch(o.bt - m.ct) dt FROM o JOIN m USING (mint) WHERE o.u = '{AGENT}'""").df()
A["q"] = np.where(A.b == 1, A.tok, -A.tok).astype(float)
def inv_at(h): return A[A.dt <= h].groupby("mint").q.sum() if h is not None else A.groupby("mint").q.sum()
P("\n(ii) agent inventory path (net tokens, mints where the agent traded; tokens in units of the 206.9M supply):")
for lab, h in (("+60 s", 60), ("+300 s", 300), ("end of data", None)):
    s = inv_at(h); sup = 206.9e12
    P(f"  {lab}: mints {len(s):,}; net long (> 0) {(s > 0).mean():.1%}, flat (|x| < 1e6 units) {(s.abs() < 1e6).mean():.1%}, net short {(s < -1e6).mean():.1%}; median net {s.median() / sup:+.4%} of supply (p10 {s.quantile(.1) / sup:+.4%}, p90 {s.quantile(.9) / sup:+.4%})")
# ---- (iii) cash flow
cf = con.execute(f"""SELECT sum(CASE WHEN b = 0 THEN sol - fee ELSE -(sol + fee) END) cash, sum(CASE WHEN b = 1 THEN sol + fee ELSE 0 END) spent, sum(CASE WHEN b = 0 THEN sol - fee ELSE 0 END) recv FROM o WHERE u = '{AGENT}'""").fetchone()
last = con.execute(f"SELECT mint, arg_max(px, k) lastpx FROM o GROUP BY 1").df().set_index("mint").lastpx
cfm = con.execute(f"""SELECT mint, sum(CASE WHEN b = 0 THEN sol - fee ELSE -(sol + fee) END) cash FROM o WHERE u = '{AGENT}' GROUP BY 1""").df().set_index("mint").cash
# price px = virtual_sol_reserves / virtual_token_reserves = lamports per raw token -> value in SOL = tokens_raw * px / 1e9
inv_end = inv_at(None)
val = (inv_end * last.reindex(inv_end.index) / 1e9)
P(f"\n(iii) agent cash flow on the curve (fees included, SOL): spent on buys {cf[1]:,.1f}; received from sells {cf[2]:,.1f}; net cash {cf[0]:+,.1f}; mints with a net-negative cash flow {(cfm < 0).mean():.1%}; median per-mint cash {cfm.median():+.4f}")
P(f"     mark-to-market of leftover tokens at the last curve price: {val.sum():+,.1f} SOL -> net (cash + inventory value) {cf[0] + val.sum():+,.1f} SOL; per mint median {(cfm.add(val, fill_value=0)).median():+.4f}")
# ---- (iv) counterparties
cls = con.execute(f"""SELECT CASE WHEN o.u = '{AGENT}' THEN 'agent' WHEN o.u = m.creator THEN 'creator' ELSE 'other traders' END cls, count(*) n_trades, count(DISTINCT o.u) wallets, sum(CASE WHEN b = 0 THEN sol - fee ELSE -(sol + fee) END) cash FROM o JOIN m USING (mint) GROUP BY 1 ORDER BY 1""").df()
P("\n(iv) net cash flow by class over all mayhem launches of the window (curve only; the curve itself and fees are the remainder):"); P(cls.to_string(index=False))
top = con.execute(f"""SELECT u, count(DISTINCT mint) mints, sum(CASE WHEN b = 0 THEN sol - fee ELSE -(sol + fee) END) cash FROM o WHERE u != '{AGENT}' GROUP BY 1 ORDER BY cash DESC LIMIT 10""").df(); P("top-10 non-agent wallets by net cash flow on these mints:\n" + top.to_string(index=False))
tt = con.execute(f"""WITH w AS (SELECT u, sum(CASE WHEN b = 0 THEN sol - fee ELSE -(sol + fee) END) cash FROM o WHERE u != '{AGENT}' GROUP BY 1) SELECT sum(cash) FILTER (WHERE cash > 0) gains, sum(cash) FILTER (WHERE cash > 0 AND u IN (SELECT u FROM w ORDER BY cash DESC LIMIT 10)) top10, count(*) FILTER (WHERE cash > 0) n_win, count(*) n FROM w""").fetchone()
P(f"gains of net-winning non-agent wallets {tt[0]:,.0f} SOL ({tt[2]:,} of {tt[3]:,} wallets); the top 10 hold {tt[1] / tt[0]:.1%} of those gains"); LOG.close()
