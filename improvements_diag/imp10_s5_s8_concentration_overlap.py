#!/usr/bin/env python3
"""
imp10_s5_s8_concentration_overlap.py -- improvements.md S5 (#26 exchangeable null + drop the mayhem agent) and S8 (#24 activity-matched enrichment).
S5 (pump.fun launches only; Meteora/Raydium need the decoded program table and are NOT redone here): launches created 2026-09-08 03:30 -> 09-09 03:00 UTC (the two clean trade files);
    first K=10 buys (buy% rows, any wallet, by (block_time, slot, tx_index)); per launch top-1 wallet share of SOL.
    observed vs (a) size-only baseline (every buy a distinct wallet), (b) within-launch permutation of buy sizes across the observed wallet pattern (30 reps) -> EXCESS concentration;
    mayhem with and without the agent (BwWK17...), reach-K rates, matched-on-reach comparison.
S8 (#24): the log's 288/29,488 pump creators initialising Meteora DBC pools = 8.3x against ALL pump traders; here against activity-matched wallets (log2 bins of pump events in the program window) plus a creator-only volume gradient; Mantel-Haenszel RR.
Output: out/improvements/imp10_s5_s8_concentration_overlap.txt
"""
import sys, os
sys.path.insert(0, "."); sys.path.insert(0, "./improvements_diag")
import numpy as np, pandas as pd
import imp_common as C

t = C.Tee("imp10_s5_s8_concentration_overlap")
AGENT = "BwWK17cbHxwWBKZkUYvzxLcNQ1YVyaFezduWbtm2de6s"
con = C.connect(mem="3GB", threads=3)
T0, T1 = "2026-09-08 03:30:00+00", "2026-09-09 03:00:00+00"
trf = [p for p in C.files("trade") if p.endswith(("trade_20260908T151135.parquet", "trade_20260909T031149.parquet"))]

# ================================================================ S5
t.p("=" * 100 + "\nS5. #26 top-1 buyer concentration of the first 10 buys: excess over an exchangeable null; mayhem agent dropped\n" + "=" * 100)
con.execute(f"""CREATE TABLE cre AS SELECT mint, any_value(creator) creator, min(block_time) ct, bool_or(is_mayhem_mode) is_may FROM read_parquet({C.files('create', 'ALL')!r}) GROUP BY mint
    HAVING min(block_time) >= TIMESTAMPTZ '{T0}' AND min(block_time) < TIMESTAMPTZ '{T1}'""")
b = con.execute(f"""WITH x AS (SELECT t.mint, t.trade_user u, CAST(t.sol_amount AS DOUBLE) sol, c.is_may, t.block_time, t.slot, coalesce(t.tx_index, 0) txi
    FROM read_parquet({trf!r}) t JOIN cre c ON c.mint = t.mint WHERE t.ix_name LIKE 'buy%' AND t.block_time <= c.ct + INTERVAL 30 MINUTE AND t.sol_amount > 0)
  SELECT mint, u, sol, is_may, (u = '{AGENT}') is_agent, row_number() OVER (PARTITION BY mint ORDER BY block_time, slot, txi) rn FROM x""").fetchdf()
t.p(f"launches with >= 1 buy in 30 min: {b.mint.nunique():,} (mayhem {b[b.is_may].mint.nunique():,}); buy rows {len(b):,}; agent buy rows {b.is_agent.sum():,} ({b.is_agent.mean():.1%}); agent present in {b[b.is_agent].mint.nunique():,} launches (all mayhem: {b[b.is_agent].is_may.all()})")
K = 10; rng = np.random.default_rng(4)
def per_launch(df, K=10, nperm=30):
    df = df.sort_values(["mint", "rn"]); df["r2"] = df.groupby("mint").cumcount() + 1; d = df[df.r2 <= K]; cnt = d.groupby("mint").size(); full = cnt[cnt >= K].index; d = d[d.mint.isin(full)]
    rows = []
    for m, g in d.groupby("mint", sort=False):
        s = g.sol.values; u = g.u.values; codes = pd.factorize(u)[0]; tot = s.sum()
        obs = np.bincount(codes, weights=s).max() / tot; size_only = s.max() / tot
        pm = np.mean([np.bincount(codes, weights=rng.permutation(s)).max() / tot for _ in range(nperm)])
        rows.append((m, obs, size_only, pm, codes.max() + 1, g.is_may.iloc[0]))
    return pd.DataFrame(rows, columns=["mint", "top1_obs", "top1_sizeonly", "top1_perm", "n_buyers", "is_may"]), len(full), df.mint.nunique()
def summ(label, df):
    r, nfull, nall = per_launch(df)
    t.p(f"  {label}: launches {nall:,}, reaching {K} buys {nfull:,} ({nfull / max(nall, 1):.1%}); median top1 observed {r.top1_obs.median():.3f}, size-only {r.top1_sizeonly.median():.3f}, permutation null {r.top1_perm.median():.3f}; "
        f"mean excess over permutation null {np.mean(r.top1_obs - r.top1_perm):+.3f}; median distinct buyers {r.n_buyers.median():.0f}")
    return dict(group=label, launches=nall, reach10=nfull / max(nall, 1), top1_obs=r.top1_obs.median(), top1_sizeonly=r.top1_sizeonly.median(), top1_perm=r.top1_perm.median(), excess=float(np.mean(r.top1_obs - r.top1_perm)), n_buyers=r.n_buyers.median())
R = [summ("pump normal", b[~b.is_may]), summ("pump mayhem, as in #26 (agent included)", b[b.is_may])]
bn = b[b.is_may & ~b.is_agent].copy(); R.append(summ("pump mayhem, AGENT DROPPED (first 10 non-agent buys)", bn))
t.p("\nsummary:"); t.df(pd.DataFrame(R))
# matched on reach: normal launches that reach 10 buys quickly vs mayhem non-agent buys ... compare conditional on the same reach window (10th buy within 5 min)
t.p("  [matched-on-reach check] top-1 share of first 10 buys, normal vs mayhem-without-agent, restricted to launches whose 10th buy lies within the first 30 min (the loader window) -- identical selection rule for both; the log's Meteora-init (8.6% reach) vs T22 (76% reach) selection issue is NOT testable here (program table)")

# ================================================================ S8
t.p("\n" + "=" * 100 + "\nS8. #24: Meteora DBC pool-init overlap with pump creators, activity-matched\n" + "=" * 100)
P = f"read_parquet({C.files('program', 'ALL')!r})" if C.files("program", "ALL") else None
pf = C.files("program"); t.p(f"program files in the project's date_dir: {len(pf)}")
con.execute(f"CREATE TABLE prog AS SELECT block_time, topic, json_extract_string(payload,'$.trader') trader FROM read_parquet({pf!r}) WHERE topic LIKE '%initialize_virtual_pool%'")
w0, w1 = con.execute("SELECT min(block_time), max(block_time) FROM (SELECT block_time FROM read_parquet(" + repr(pf) + "))").fetchone(); t.p(f"program window {w0} -> {w1}")
con.execute("CREATE TABLE mi AS SELECT DISTINCT trader FROM prog WHERE trader IS NOT NULL")
alltr = C.files("trade", "ALL"); alltr = [p for p in alltr if "2026-09_d01-12" in p and p.split('_')[-1] >= "20260908T151135.parquet"]
t.p(f"trade files used for activity counts: {len(alltr)} ({alltr[0].split('/')[-1]} ... {alltr[-1].split('/')[-1]})")
con.execute(f"""CREATE TABLE act AS SELECT trade_user u, count(*) n_ev FROM read_parquet({alltr!r}) WHERE block_time BETWEEN TIMESTAMPTZ '{w0}' AND TIMESTAMPTZ '{w1}' GROUP BY 1""")
con.execute(f"""CREATE TABLE pcr AS SELECT creator, count(*) n_mints FROM (SELECT mint, any_value(creator) creator, min(block_time) bt FROM read_parquet({C.files('create', 'ALL')!r}) GROUP BY mint) WHERE bt BETWEEN TIMESTAMPTZ '{w0}' AND TIMESTAMPTZ '{w1}' GROUP BY 1""")
d = con.execute("""SELECT a.u, a.n_ev, (p.creator IS NOT NULL) is_creator, coalesce(p.n_mints, 0) n_mints, (m.trader IS NOT NULL) in_mi FROM act a LEFT JOIN pcr p ON p.creator = a.u LEFT JOIN mi m ON m.trader = a.u""").fetchdf()
d["bin"] = np.floor(np.log2(d.n_ev)).astype(int)
cr, nc = d[d.is_creator], d[~d.is_creator]
t.p(f"pump wallets with events in the window: {len(d):,}; creators {len(cr):,} (also in Meteora init: {int(cr.in_mi.sum()):,}, {cr.in_mi.mean():.2%}); all wallets in Meteora init {d.in_mi.mean():.3%}; non-creator traders {nc.in_mi.mean():.3%}")
t.p(f"log's statistic: creators {cr.in_mi.mean():.4f} / all traders {d.in_mi.mean():.4f} = {cr.in_mi.mean() / d.in_mi.mean():.2f}x")
rows = []; num = den = 0.0; vnum = 0.0; sA = sB = 0.0
for k, g in d.groupby("bin"):
    a1 = int(g[g.is_creator].in_mi.sum()); n1 = int(g.is_creator.sum()); a0 = int(g[~g.is_creator].in_mi.sum()); n0 = int((~g.is_creator).sum()); N = n1 + n0
    rr = (a1 / n1) / (a0 / n0) if n1 and n0 and a0 else np.nan
    rows.append(dict(log2_events=int(k), creators=n1, creators_in_MI=a1, rate_creators=a1 / n1 if n1 else np.nan, non_creators=n0, non_creators_in_MI=a0, rate_noncreators=a0 / n0 if n0 else np.nan, RR=rr))
    if n1 and n0:
        num += a1 * n0 / N; den += a0 * n1 / N
        sA += ((n1 * n0 * (a1 + a0) - a1 * a0 * N) / (N * N)); sB += 0  # placeholder for variance, computed below
T = pd.DataFrame(rows); t.df(T, 30)
mh = num / den
# Greenland-Robins variance of ln(MH RR)
P_, Q_, R_, S_ = 0.0, 0.0, 0.0, 0.0
for k, g in d.groupby("bin"):
    a1 = g[g.is_creator].in_mi.sum(); n1 = g.is_creator.sum(); a0 = g[~g.is_creator].in_mi.sum(); n0 = (~g.is_creator).sum(); N = n1 + n0; m1 = a1 + a0
    if N == 0: continue
    Pk = (n1 * n0 * m1 - a1 * a0 * N) / (N * N); Rk = a1 * n0 / N; Sk = a0 * n1 / N; P_ += Pk; R_ += Rk; S_ += Sk
se = np.sqrt(P_ / (R_ * S_)); t.p(f"\nMantel-Haenszel RR creators vs activity-matched non-creators: {mh:.2f} (95% CI {np.exp(np.log(mh) - 1.96 * se):.2f} .. {np.exp(np.log(mh) + 1.96 * se):.2f})  [log: 8.3x against all traders, unmatched]")
# creator-volume gradient among creators only
cr = cr.copy(); cr["vol"] = pd.cut(cr.n_mints, [0, 1, 4, 19, 10_000], labels=["1 mint", "2-4", "5-19", ">=20"])
v = cr.groupby("vol", observed=True).agg(creators=("u", "size"), in_MI=("in_mi", "sum"), rate=("in_mi", "mean")); t.p("\nMeteora-init rate among pump CREATORS by launch volume (creator-vs-creator comparison):"); t.df(v.reset_index())
cr["ev"] = pd.cut(cr.n_ev, [0, 10, 100, 1000, 10**9], labels=["<=10 events", "11-100", "101-1000", ">1000"])
v2 = cr.groupby("ev", observed=True).agg(creators=("u", "size"), in_MI=("in_mi", "sum"), rate=("in_mi", "mean")); t.p("... and by total pump events:"); t.df(v2.reset_index())
t.verdict("S5/S8", "SEE TABLES", f"S8 activity-matched MH RR {mh:.2f} (log 8.3x unmatched); S5 excess concentration reported with agent dropped")
t.close()
