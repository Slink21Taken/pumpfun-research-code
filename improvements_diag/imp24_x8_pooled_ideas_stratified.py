#!/usr/bin/env python3
"""
imp24_x8_pooled_ideas_stratified.py -- improvements.md X8 (early pooled analyses mix in the mayhem curve and the platform agent), full re-run for idea2, idea3, idea #1 and #10.
(idea19 was done in imp15.)  Launch cohort: pump.fun launches created 2026-09-08 03:30 -> 09-12 09:00 UTC (txmeta exists for the whole span; >= 6 h follow-up for all).
Strata for every statistic:  pooled (as the early analyses were run) | non-mayhem | mayhem with the agent BwWK17... | mayhem with the agent's buys REMOVED from the early-buy sequence.
Outcome: graduated within 6 h of create (any), and ORGANIC graduation (> 60 s after create) versus launches that never graduate within 6 h (S3: instant buyouts are a different population).
  idea2  (#2) urgency curve: compute-unit price of the r-th buy, r = 1,2,3,5,10, graduated vs not: AUC (Mann-Whitney, 200-rep launch bootstrap CI) and ratio of medians; ranks counted over ALL buys (as the log) and over non-creator buys (X17).
  idea3  (#3) fee 'temperature': median CU price over all txmeta rows in the 10 min before launch (per-minute medians) vs graduation: point-biserial Spearman, pooled vs within-day, per stratum.
  idea #1 (fee-weighted concentration): top-1 share of SOL among the first 20 buys vs the dominant wallet's mean CU price on its entry trades (Spearman); how often the dominant wallet is the agent / the creator.
  idea #10 (slot density): distinct slots among the first 20 buys (and wallets per slot) vs graduation (AUC).
Output: out/improvements/imp24_x8_pooled_ideas_stratified.txt
"""
import sys
sys.path.insert(0, "."); sys.path.insert(0, "./improvements_diag")
import numpy as np, pandas as pd
from scipy import stats
import imp_common as C

t = C.Tee("imp24_x8_pooled_ideas_stratified")
AGENT = "BwWK17cbHxwWBKZkUYvzxLcNQ1YVyaFezduWbtm2de6s"
C0, C1 = "2026-09-08 03:30:00+00", "2026-09-12 09:00:00+00"
con = C.connect(mem="8GB", threads=8); rng = np.random.default_rng(8)
trf = []
for f in C.files("trade"):
    r = con.execute(f"SELECT max(block_time) FROM read_parquet('{f}')").fetchone()
    if r[0] >= pd.Timestamp(C0): trf.append(f)
tm = C.txmeta_files()
con.execute(f"""CREATE TABLE cre AS SELECT mint, min(block_time) ct, min(slot) cslot, min_by(creator, block_time) creator, bool_or(is_mayhem_mode) is_may FROM read_parquet({C.files('create', 'ALL')!r}) GROUP BY mint
    HAVING min(block_time) >= TIMESTAMPTZ '{C0}' AND min(block_time) < TIMESTAMPTZ '{C1}'""")
con.execute(f"CREATE TABLE gr AS SELECT mint, min(block_time) gt FROM read_parquet({C.files('graduate', 'ALL')!r}) GROUP BY 1")
n = con.execute("SELECT count(*), avg(is_may::int) FROM cre").fetchone(); t.p(f"launches {n[0]:,}; mayhem share {n[1]:.1%}; trade files {len(trf)}")
# first 40 buys per launch within 6 h of create, ordered by (slot, tx_index, block_time); agent flagged
con.execute(f"""CREATE TABLE b AS SELECT * FROM (SELECT t.mint, t.signature, t.trade_user u, t.slot, coalesce(t.tx_index, 0) txi, t.block_time, CAST(t.sol_amount AS DOUBLE) sol, (t.trade_user = '{AGENT}') is_agent, (t.trade_user = c.creator) is_creator,
     row_number() OVER (PARTITION BY t.mint ORDER BY t.slot, coalesce(t.tx_index, 0), t.block_time) rn
   FROM (SELECT DISTINCT mint, signature, trade_user, slot, tx_index, block_time, sol_amount, payload_hash FROM read_parquet({trf!r}) WHERE ix_name LIKE 'buy%' AND mint IN (SELECT mint FROM cre)) t
   JOIN cre c ON c.mint = t.mint WHERE t.block_time <= c.ct + INTERVAL 6 HOUR) WHERE rn <= 40""")
con.execute(f"""CREATE TABLE bm AS SELECT b.*, m.compute_unit_price cup, m.priority_fee pf FROM b LEFT JOIN
   (SELECT signature, any_value(compute_unit_price) compute_unit_price, any_value(priority_fee) priority_fee FROM read_parquet({tm!r}) WHERE signature IN (SELECT signature FROM b) GROUP BY 1) m USING (signature)""")
n = con.execute("SELECT count(*), avg((cup IS NOT NULL)::int), avg(is_agent::int), avg(is_creator::int) FROM bm").fetchone(); t.p(f"early buy rows kept {n[0]:,}; with txmeta CU price {n[1]:.1%}; agent buys {n[2]:.1%}; creator buys {n[3]:.1%}")
D = con.execute("""SELECT bm.mint, bm.u, bm.slot, bm.txi, bm.sol, bm.is_agent, bm.is_creator, bm.rn, bm.cup, bm.pf, c.is_may, c.ct, g.gt, CASE WHEN g.gt IS NULL OR g.gt > c.ct + INTERVAL 6 HOUR THEN 'dead' WHEN g.gt <= c.ct + INTERVAL 60 SECOND THEN 'instant' ELSE 'organic' END outcome
   FROM bm JOIN cre c USING (mint) LEFT JOIN gr g USING (mint) ORDER BY mint, rn""").df()
L = D.groupby("mint").agg(is_may=("is_may", "first"), outcome=("outcome", "first"), ct=("ct", "first"), agent_present=("is_agent", "max")).reset_index()
t.p(f"launches with >= 1 early buy {len(L):,}; outcomes: " + ", ".join(f"{k} {v:,}" for k, v in L.outcome.value_counts().items()) + f"; mayhem launches with agent among the first 40 buys {int(L[L.is_may].agent_present.sum()):,} of {int(L.is_may.sum()):,}")
# strata -> (buy frame filter)
def frame(stratum):
    if stratum == "pooled": return D
    if stratum == "non-mayhem": return D[~D.is_may]
    if stratum == "mayhem (agent included)": return D[D.is_may]
    return D[D.is_may & ~D.is_agent]
STRATA = ["pooled", "non-mayhem", "mayhem (agent included)", "mayhem (agent removed)"]
def auc(x, y):
    """P(x in positive > x in negative) with ties 1/2; y boolean"""
    x = np.asarray(x, float); y = np.asarray(y, bool); ok = ~np.isnan(x); x, y = x[ok], y[ok]
    if y.sum() < 20 or (~y).sum() < 20: return np.nan, 0
    r = stats.rankdata(x); n1 = y.sum(); n0 = (~y).sum(); return (r[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0), len(x)
def boot_auc(x, y, B=200):
    x = np.asarray(x, float); y = np.asarray(y, bool); ok = ~np.isnan(x); x, y = x[ok], y[ok]; n = len(x)
    if y.sum() < 20 or (~y).sum() < 20: return (np.nan, np.nan)
    v = []
    for _ in range(B):
        i = rng.integers(0, n, n); v.append(auc(x[i], y[i])[0])
    return tuple(np.nanpercentile(v, [2.5, 97.5]))

t.p("\n" + "=" * 100 + "\nidea2: compute-unit price of the r-th buy, graduated (organic, > 60 s) vs not graduated within 6 h\n" + "=" * 100)
rows = []
for st in STRATA:
    F = frame(st)
    for variant in ("all buys", "non-creator buys"):
        G = F if variant == "all buys" else F[~F.is_creator]
        G = G.assign(r=G.groupby("mint").cumcount() + 1)
        for r in (1, 2, 3, 5, 10):
            g = G[G.r == r]; g = g[g.outcome.isin(["organic", "dead"])]
            y = (g.outcome == "organic").values; a, nn = auc(g.cup.values, y); lo, hi = boot_auc(g.cup.values, y) if nn else (np.nan, np.nan)
            mo, md = g[g.outcome == "organic"].cup.median(), g[g.outcome == "dead"].cup.median()
            rows.append(dict(stratum=st, ranks=variant, r=r, n=nn, organic_grads=int(y.sum()), AUC=a, ci_lo=lo, ci_hi=hi, median_cup_organic=mo, median_cup_dead=md, median_ratio=mo / md if md else np.nan))
I2 = pd.DataFrame(rows); t.df(I2, 80)
t.p("\nidea2, instant graduates (<= 60 s) vs dead at rank 1 (the log's pooled comparison mixes these):")
rows = []
for st in STRATA:
    F = frame(st); G = F[F.groupby("mint").cumcount() == 0]; g = G[G.outcome.isin(["instant", "dead"])]; y = (g.outcome == "instant").values; a, nn = auc(g.cup.values, y)
    rows.append(dict(stratum=st, n=nn, instant=int(y.sum()), AUC_instant_vs_dead=a, median_cup_instant=g[g.outcome == "instant"].cup.median(), median_cup_dead=g[g.outcome == "dead"].cup.median()))
t.df(pd.DataFrame(rows))

t.p("\n" + "=" * 100 + "\nidea3: platform-wide fee temperature at launch vs graduation\n" + "=" * 100)
mn = con.execute(f"""SELECT date_trunc('minute', block_time) mnt, median(compute_unit_price) FILTER (WHERE compute_unit_price > 0) med_cup, count(*) n
    FROM read_parquet({tm!r}) WHERE block_time >= TIMESTAMPTZ '{C0}' - INTERVAL 30 MINUTE GROUP BY 1 ORDER BY 1""").df().set_index("mnt")
tmp = mn.med_cup.rolling(10, min_periods=5).median().shift(1)
L["minute"] = L.ct.dt.floor("min"); L["temp"] = L.minute.map(tmp); L["day"] = L.ct.dt.floor("D"); L["grad_any"] = L.outcome.isin(["instant", "organic"]); L["grad_org"] = L.outcome == "organic"
def spear(x, y):
    ok = ~(np.isnan(x) | np.isnan(y)); return stats.spearmanr(x[ok], y[ok])[0] if ok.sum() > 50 else np.nan
rows = []
for st in STRATA:
    if st == "pooled": S = L
    elif st == "non-mayhem": S = L[~L.is_may]
    elif st == "mayhem (agent included)": S = L[L.is_may]
    else: S = L[L.is_may]   # the temperature is independent of buy sequences: identical to 'agent included' by construction (stated below)
    r_all = spear(S.temp.values.astype(float), S.grad_any.values.astype(float)); r_org = spear(S[S.outcome != "instant"].temp.values.astype(float), S[S.outcome != "instant"].grad_org.values.astype(float))
    # within-day: demean temperature rank and outcome within UTC day
    z = S.assign(tr=S.temp.rank(), yy=S.grad_any.astype(float)); z["tr_c"] = z.tr - z.groupby("day").tr.transform("mean"); z["y_c"] = z.yy - z.groupby("day").yy.transform("mean"); wd = np.corrcoef(z.dropna(subset=["tr_c", "y_c"]).tr_c, z.dropna(subset=["tr_c", "y_c"]).y_c)[0, 1]
    rows.append(dict(stratum=st, launches=len(S), grad_rate_any=S.grad_any.mean(), grad_rate_organic_of_noninstant=S[S.outcome != "instant"].grad_org.mean(), spearman_temp_vs_grad_any=r_all, spearman_temp_vs_organic=r_org, within_day_corr_any=wd))
t.df(pd.DataFrame(rows))
t.p("  note: 'mayhem (agent removed)' has the same launches and the same temperature as 'agent included' (the temperature does not use the early-buy sequence); the strata that matter for idea3 are pooled / non-mayhem / mayhem.")
dd = L.groupby("day").agg(launches=("mint", "size"), mayhem_share=("is_may", "mean"), grad_rate=("grad_any", "mean"), median_temp=("temp", "median")); t.p("by UTC day (the pooled temperature-graduation association can arise from day-level mix of mayhem vs normal):"); t.df(dd.reset_index())

t.p("\n" + "=" * 100 + "\nidea #1: dominant early wallet (top-1 SOL share among the first 20 buys) vs its own compute-unit price\n" + "=" * 100)
rows = []
for st in STRATA:
    F = frame(st); F = F[F.groupby("mint").cumcount() < 20]
    g = F.groupby(["mint", "u"]).agg(sol=("sol", "sum"), cup=("cup", "mean"), is_agent=("is_agent", "first"), is_creator=("is_creator", "first")).reset_index()
    tot = g.groupby("mint").sol.transform("sum"); g["share"] = g.sol / tot; top = g.sort_values(["mint", "share"], ascending=[True, False]).drop_duplicates("mint")
    nb = F.groupby("mint").size(); top = top[top.mint.map(nb) >= 10]
    rows.append(dict(stratum=st, launches=len(top), top1_share_median=top.share.median(), dominant_is_agent=top.is_agent.mean(), dominant_is_creator=top.is_creator.mean(), spearman_top1share_vs_dominant_cup=spear(top.share.values.astype(float), top.cup.values.astype(float)),
                     median_cup_dominant=top.cup.median(), median_cup_all_buys=F.cup.median()))
t.df(pd.DataFrame(rows))

t.p("\n" + "=" * 100 + "\nidea #10: distinct slots among the first 20 buys vs graduation (AUC; > 0.5 = more distinct slots among graduates)\n" + "=" * 100)
rows = []
for st in STRATA:
    F = frame(st); F = F[F.groupby("mint").cumcount() < 20]; g = F.groupby("mint").agg(ns=("slot", "nunique"), nu=("u", "nunique"), nb=("slot", "size"), outcome=("outcome", "first"), t_span=("slot", lambda s: s.max() - s.min())).reset_index(); g = g[g.nb >= 20]
    g["wps"] = g.nu / g.ns
    for lab, keep, pos in (("organic vs dead", ["organic", "dead"], "organic"), ("instant vs dead", ["instant", "dead"], "instant")):
        h = g[g.outcome.isin(keep)]; y = (h.outcome == pos).values
        a, nn = auc(h.ns.values, y); lo, hi = boot_auc(h.ns.values, y); a2, _ = auc(h.wps.values, y); a3, _ = auc(h.nu.values, y)
        rows.append(dict(stratum=st, comparison=lab, launches=nn, positives=int(y.sum()), AUC_distinct_slots=a, ci_lo=lo, ci_hi=hi, AUC_wallets_per_slot=a2, AUC_distinct_wallets=a3, median_slots_pos=h[h.outcome == pos].ns.median(), median_slots_dead=h[h.outcome == "dead"].ns.median()))
t.df(pd.DataFrame(rows))
pool_a = I2[(I2.stratum == "pooled") & (I2.ranks == "all buys") & (I2.r == 1)].AUC.iloc[0]; nm_a = I2[(I2.stratum == "non-mayhem") & (I2.ranks == "all buys") & (I2.r == 1)].AUC.iloc[0]; my_a = I2[(I2.stratum == "mayhem (agent removed)") & (I2.ranks == "all buys") & (I2.r == 1)].AUC.iloc[0]
t.verdict("X8", "SEE TABLES", f"idea2 rank-1 CU-price AUC (organic grad vs dead): pooled {pool_a:.3f}, non-mayhem {nm_a:.3f}, mayhem agent-removed {my_a:.3f}; idea3 / idea #1 / idea #10 stratified tables above")
t.close()
