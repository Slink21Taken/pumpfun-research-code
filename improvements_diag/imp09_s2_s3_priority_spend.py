#!/usr/bin/env python3
"""
imp09_s2_s3_priority_spend.py -- improvements.md S2 (#11 tested the wrong quantity) and S3 (idea2: ratio of medians of preset tiers).
Window: trades 2026-09-08 03:11 -> 2026-09-09 03:11 UTC (trade_20260908T151135 + trade_20260909T031149; inside the clean window), txmeta joined by signature.
S2  within-slot test: for every (slot, mint) group with >= 3 distinct transactions, Spearman(rank of priority spend, rank of tx_index); priority spend variants:
    compute_unit_price | priority_fee | tip_amount (labelled) | priority_fee + tip_amount.  Null: permute tx_index within group (30 reps).  Also the pooled Pearson of #11 on the same rows.
    Effect size: P(the highest-spend tx is first in the group) vs 1/n.  Strata: all, non-mayhem, groups with >= 1 labelled tip.
S3  idea2 redo on launches CREATED in the window (first 10 distinct buyers; creator reported separately): distributional measures instead of a ratio of medians --
    share of buyers at/above CU-price tiers, Mann-Whitney AUC (graduate vs not) per rank with mint-bootstrap CI, spend incl. tips, stratified by mayhem and instant/organic graduation.
Output: out/improvements/imp09_s2_s3_priority_spend.txt
"""
import sys, os
sys.path.insert(0, "."); sys.path.insert(0, "./improvements_diag")
import numpy as np, pandas as pd
from scipy import stats
import imp_common as C

t = C.Tee("imp09_s2_s3_priority_spend")
trf = [p for p in C.files("trade") if p.endswith(("trade_20260908T151135.parquet", "trade_20260909T031149.parquet"))]
trf_tail = [p for p in C.files("trade") if p.endswith("trade_20260909T151205.parquet")]
T0, T1 = "2026-09-08 03:30:00+00", "2026-09-09 03:00:00+00"
con = C.connect(mem="3GB", threads=3); tm = C.txmeta_files()
t.p(f"trade files: {[p.split('/')[-1] for p in trf]}; window {T0} -> {T1}")
con.execute(f"""CREATE TABLE trw AS SELECT block_time, slot, tx_index, signature, mint, trade_user, creator, ix_name FROM read_parquet({trf!r}) WHERE block_time >= TIMESTAMPTZ '{T0}' AND block_time < TIMESTAMPTZ '{T1}' + INTERVAL 10 MINUTE""")
con.execute(f"""CREATE TABLE txm AS SELECT signature, min(compute_unit_price) cup, min(priority_fee) pf, min(coalesce(tip_amount,0)) tip, min(compute_unit_limit) cul, min(num_signers) nsig
    FROM read_parquet({tm!r}) WHERE block_time >= TIMESTAMPTZ '{T0}' - INTERVAL 1 MINUTE AND block_time < TIMESTAMPTZ '{T1}' + INTERVAL 11 MINUTE GROUP BY signature""")
con.execute("CREATE TABLE may AS SELECT DISTINCT mint FROM read_parquet(" + repr(C.files("create", "ALL")) + ") WHERE is_mayhem_mode")
t.p("trade rows {:,}; txmeta signatures {:,}; share of window trade signatures with a txmeta row: {:.3f}".format(*con.execute("SELECT (SELECT count(*) FROM trw), (SELECT count(*) FROM txm), (SELECT avg((signature IN (SELECT signature FROM txm))::int) FROM (SELECT DISTINCT signature FROM trw))").fetchone()))

# ============================================================== S2
t.p("\n" + "=" * 100 + "\nS2. Within-slot test: does priority spend buy queue position among same-mint competitors?\n" + "=" * 100)
g = con.execute("""WITH s AS (SELECT DISTINCT slot, mint, signature, tx_index FROM trw WHERE tx_index IS NOT NULL AND block_time >= TIMESTAMPTZ '2026-09-08 03:30:00+00' AND block_time < TIMESTAMPTZ '2026-09-09 03:00:00+00'),
  k AS (SELECT slot, mint FROM s GROUP BY 1,2 HAVING count(*) >= 3)
  SELECT s.slot, s.mint, s.tx_index AS txi, m.cup, m.pf, m.tip, (s.mint IN (SELECT mint FROM may)) AS is_may
  FROM s JOIN k USING (slot, mint) JOIN txm m ON m.signature = s.signature""").fetchdf()
g["gid"] = pd.factorize(g.slot.astype(str) + "|" + g.mint)[0]; g["tot"] = g.pf.fillna(0) + g.tip.fillna(0)
sz = g.groupby("gid").txi.transform("size"); g = g[sz >= 3].reset_index(drop=True)
t.p(f"(slot, mint) groups with >= 3 transactions with txmeta: {g.gid.nunique():,}; rows {len(g):,}; non-mayhem groups {g[~g.is_may].gid.nunique():,}")
t.p(f"pooled #11-style Pearson on these rows: tx_index vs cup {np.corrcoef(g.txi, g.cup.fillna(0))[0, 1]:+.4f}; vs priority_fee {np.corrcoef(g.txi, g.pf.fillna(0))[0, 1]:+.4f}; vs total {np.corrcoef(g.txi, g.tot)[0, 1]:+.4f}  (txi is the slot-wide index, so this pooled number mixes slots)")

def grp_rho(df, spend_col, ry=None):
    s = df[spend_col].astype(float)
    rx = s.groupby(df.gid).rank(method="average"); ryy = df.groupby("gid").txi.rank(method="average") if ry is None else ry
    dx = rx - rx.groupby(df.gid).transform("mean"); dy = ryy - ryy.groupby(df.gid).transform("mean")
    num = (dx * dy).groupby(df.gid).sum(); den = np.sqrt((dx ** 2).groupby(df.gid).sum() * (dy ** 2).groupby(df.gid).sum())
    return (num / den).where(den > 1e-12)       # NaN where the spend is constant within the group

def run_strata(df, label, rng):
    rows = []
    for col, name in (("cup", "compute_unit_price"), ("pf", "priority_fee"), ("tip", "tip_amount (labelled)"), ("tot", "priority_fee + labelled tip")):
        rho = grp_rho(df, col); ok = rho.notna(); n_ok = int(ok.sum()); obs = float(rho[ok].mean()) if n_ok else np.nan
        # permutation null: random order within group
        nulls = []
        sub = df[df.gid.isin(rho.index[ok])].reset_index(drop=True)
        for _ in range(30):
            key = pd.Series(rng.random(len(sub))); ryp = key.groupby(sub.gid).rank(method="average"); r2 = grp_rho(sub, col, ry=ryp); nulls.append(float(r2.mean()))
        neg = float((rho[ok] < 0).mean()); pos = float((rho[ok] > 0).mean()); nz = rho[ok]
        rows.append(dict(stratum=label, spend=name, groups=len(rho), groups_with_variation=n_ok, share_variation=n_ok / max(len(rho), 1), mean_rho=obs, median_rho=float(nz.median()) if n_ok else np.nan,
                         null_mean=float(np.mean(nulls)), null_sd=float(np.std(nulls)), z=(obs - np.mean(nulls)) / max(np.std(nulls), 1e-12), share_neg=neg, share_pos=pos))
    return pd.DataFrame(rows)

rng = np.random.default_rng(9); out = []
out.append(run_strata(g, "all mints", rng)); out.append(run_strata(g[~g.is_may], "non-mayhem mints", rng))
tipg = g.groupby("gid").tip.transform("max") > 0; out.append(run_strata(g[tipg], "groups with >= 1 labelled tip", rng))
big = g.groupby("gid").txi.transform("size") >= 6; out.append(run_strata(g[~g.is_may & big], "non-mayhem, groups >= 6 tx", rng))
R2 = pd.concat(out, ignore_index=True); t.df(R2)
# effect size: highest-spend tx first?
ng = g[~g.is_may].copy(); ng["n"] = ng.groupby("gid").txi.transform("size"); mx = ng.groupby("gid").tot.transform("max"); top = ng[(ng.tot == mx)]; uniq = top.groupby("gid").size() == 1
first = ng.groupby("gid").txi.transform("min") == ng.txi; tp = top[top.gid.isin(uniq[uniq].index)]
p_first = float(first[tp.index].mean()); chance = float((1 / tp.n).mean())
t.p(f"\nnon-mayhem groups with a unique max total spend: {len(tp):,}; P(that tx is first in the group by tx_index) = {p_first:.4f} against chance {chance:.4f}  (ratio {p_first / chance:.3f})")
s2_effect = R2[(R2.stratum == "non-mayhem mints") & (R2.spend == "priority_fee + labelled tip")].iloc[0]

# ============================================================== S3
t.p("\n" + "=" * 100 + "\nS3. idea2 redone with distributional statistics\n" + "=" * 100)
con.execute(f"""CREATE TABLE cre AS SELECT mint, any_value(creator) creator, min(block_time) ct, bool_or(is_mayhem_mode) is_may FROM read_parquet({C.files('create', 'ALL')!r}) GROUP BY mint
    HAVING min(block_time) >= TIMESTAMPTZ '{T0}' AND min(block_time) < TIMESTAMPTZ '{T1}'""")
con.execute(f"CREATE TABLE gr AS SELECT mint, min(block_time) gt FROM read_parquet({C.files('graduate', 'ALL')!r}) GROUP BY mint")
e = con.execute("""WITH b AS (SELECT t.mint, t.trade_user, t.signature, t.block_time, t.slot, coalesce(t.tx_index, 0) txi, row_number() OVER (PARTITION BY t.mint, t.trade_user ORDER BY t.block_time, t.slot, coalesce(t.tx_index, 0)) wn
        FROM trw t JOIN cre c ON c.mint = t.mint WHERE (t.ix_name LIKE 'buy%') AND t.block_time <= c.ct + INTERVAL 10 MINUTE),
    f AS (SELECT *, row_number() OVER (PARTITION BY mint ORDER BY block_time, slot, txi) AS rk FROM b WHERE wn = 1)
  SELECT f.mint, f.trade_user, f.rk, (f.trade_user = c.creator) is_creator, c.is_may, date_diff('second', c.ct, g.gt) tgrad, m.cup, m.pf, m.tip
  FROM f JOIN cre c ON c.mint = f.mint LEFT JOIN gr g ON g.mint = f.mint JOIN txm m ON m.signature = f.signature WHERE f.rk <= 12""").fetchdf()
e["grad"] = e.tgrad.notna(); e["inst"] = e.grad & (e.tgrad <= 60); e["org"] = e.grad & (e.tgrad > 60); e["tot"] = e.pf.fillna(0) + e.tip.fillna(0)
t.p(f"early-buyer rows {len(e):,} on {e.mint.nunique():,} launches created in the window; graduates {e.drop_duplicates('mint').grad.sum():,} (instant <=60 s {e.drop_duplicates('mint').inst.sum():,}); mayhem launches {e.drop_duplicates('mint').is_may.sum():,}; rank-1 is the creator in {e[e.rk == 1].is_creator.mean():.1%} of launches")
first_c = e[e.rk == 1].is_creator.mean()
# rank among NON-creator buyers
e = e.sort_values(["mint", "rk"]); e["rk_nc"] = e[~e.is_creator].groupby("mint").cumcount() + 1
t.p("\nS3.a replication of idea2's statistic on this window (median CU price, graduates vs not, NON-mayhem, ranks incl. creator):")
rows = []
for r in range(1, 11):
    s = e[(e.rk == r) & ~e.is_may]; a, b = s[s.grad], s[~s.grad]
    rows.append(dict(rank=r, n_grad=len(a), n_not=len(b), med_cup_grad=a.cup.median(), med_cup_not=b.cup.median(), ratio=a.cup.median() / b.cup.median() if b.cup.median() else np.nan))
t.df(pd.DataFrame(rows))
t.p("\nS3.b distribution of CU price among non-mayhem buyers (preset tiers): share of buyers at exactly the five most common values")
vc = e[~e.is_may].cup.value_counts(normalize=True).head(8); t.df(vc.rename("share").reset_index().rename(columns={"cup": "compute_unit_price"}))
TIERS = [1, 25_000, 100_000, 200_000]
def mw(a, b, nb=300, seed=1):
    ya, yb = a.cup.values, b.cup.values
    if len(ya) < 30 or len(yb) < 30: return np.nan, np.nan, np.nan
    u = stats.mannwhitneyu(ya, yb, alternative="two-sided"); auc = u.statistic / (len(ya) * len(yb))
    rng = np.random.default_rng(seed); bs = []
    for _ in range(nb):
        ra = rng.choice(ya, len(ya)); rb = rng.choice(yb, len(yb)); bs.append(stats.mannwhitneyu(ra, rb).statistic / (len(ra) * len(rb)))
    return auc, np.percentile(bs, 2.5), np.percentile(bs, 97.5)
t.p("\nS3.c per-rank Mann-Whitney AUC of CU price (graduates vs non-graduates; 0.5 = no difference; mint-level bootstrap = rows are one per mint), NON-mayhem, creator excluded (rank among non-creator buyers):")
rows = []
for lab, flt in (("all graduates", lambda s: s.grad), ("organic graduates (>60 s)", lambda s: s.org), ("instant graduates (<=60 s)", lambda s: s.inst)):
    for r in (1, 2, 3, 5, 8, 10):
        s = e[(e.rk_nc == r) & ~e.is_may]; a = s[flt(s)]; b = s[~s.grad]; auc, lo, hi = mw(a, b)
        rows.append(dict(grad_class=lab, rank_noncreator=r, n_grad=len(a), n_not=len(b), AUC=auc, lo=lo, hi=hi, share_cup_ge_100k_grad=(a.cup >= 100_000).mean() if len(a) else np.nan, share_cup_ge_100k_not=(b.cup >= 100_000).mean() if len(b) else np.nan,
                         share_tot_ge_1m_lamports_grad=(a.tot >= 1_000_000).mean() if len(a) else np.nan, share_tot_ge_1m_lamports_not=(b.tot >= 1_000_000).mean() if len(b) else np.nan))
M = pd.DataFrame(rows); t.df(M, 60)
t.p("\nS3.d same for MAYHEM launches (no creator-buy conditioning), rank incl. all buyers:")
rows = []
for r in (1, 2, 3, 5, 8, 10):
    s = e[(e.rk == r) & e.is_may]; a, b = s[s.grad], s[~s.grad]; auc, lo, hi = mw(a, b)
    rows.append(dict(rank=r, n_grad=len(a), n_not=len(b), AUC=auc, lo=lo, hi=hi))
t.df(pd.DataFrame(rows))
# rank-pooled summary: mean AUC across ranks 2-10 non-creator organic
sub = M[(M.grad_class == "organic graduates (>60 s)") & M.AUC.notna()]
t.p(f"\norganic-graduate AUCs across non-creator ranks tested: min {sub.AUC.min():.3f}, max {sub.AUC.max():.3f}; share of cells whose CI excludes 0.5: {((sub.lo > 0.5) | (sub.hi < 0.5)).mean():.2f}")
t.p(f"instant-graduate AUCs: " + ", ".join(f"r{int(r.rank_noncreator)}={r.AUC:.3f}" for _, r in M[M.grad_class == 'instant graduates (<=60 s)'].iterrows() if not np.isnan(r.AUC)))
t.verdict("S2/S3", "SEE TABLES", f"S2 within-slot mean Spearman (non-mayhem, total spend) {s2_effect.mean_rho:+.3f} vs permutation null {s2_effect.null_mean:+.3f} (z {s2_effect.z:+.1f}); rank-1 buyer is the creator in {first_c:.0%} of launches")
t.close()
