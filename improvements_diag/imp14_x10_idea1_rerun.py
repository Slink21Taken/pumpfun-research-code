#!/usr/bin/env python3
"""
imp14_x10_idea1_rerun.py -- improvements.md X10: idea #1 (dominant early wallet's fee vs its share) was never re-run after the buy rule was settled (any ix_name starting with 'buy').
Window: launches created 2026-09-08 03:30 -> 09-09 03:00 UTC (clean), first 20 BUYS per launch by (block_time, slot, tx_index), SOL = sol_amount.
For rule A (ix_name = 'buy', as #1) and rule B (ix_name LIKE 'buy%'): dominant wallet by SOL, top1_pct, the dominant wallet's FIRST buy transaction's fee fields from txmeta.
Reports: share of launches whose dominant wallet differs between A and B; Pearson/Spearman of top1_pct vs fees for A and B (non-mayhem); the same WITHIN bins of distinct-buyer count (the mechanical driver of top1_pct).
Output: out/improvements/imp14_x10_idea1_rerun.txt
"""
import sys, os
sys.path.insert(0, "."); sys.path.insert(0, "./improvements_diag")
import numpy as np, pandas as pd
from scipy import stats
import imp_common as C

t = C.Tee("imp14_x10_idea1_rerun")
con = C.connect(mem="3GB", threads=3); tm = C.txmeta_files()
T0, T1 = "2026-09-08 03:30:00+00", "2026-09-09 03:00:00+00"
trf = [p for p in C.files("trade") if p.endswith(("trade_20260908T151135.parquet", "trade_20260909T031149.parquet"))]
con.execute(f"""CREATE TABLE cre AS SELECT mint, any_value(creator) creator, min(block_time) ct, bool_or(is_mayhem_mode) is_may FROM read_parquet({C.files('create', 'ALL')!r}) GROUP BY mint
    HAVING min(block_time) >= TIMESTAMPTZ '{T0}' AND min(block_time) < TIMESTAMPTZ '{T1}'""")
con.execute(f"""CREATE TABLE b AS SELECT t.mint, t.trade_user u, CAST(t.sol_amount AS DOUBLE) sol, t.ix_name, t.signature, c.is_may, t.block_time, t.slot, coalesce(t.tx_index, 0) txi
    FROM read_parquet({trf!r}) t JOIN cre c ON c.mint = t.mint WHERE t.ix_name LIKE 'buy%' AND t.sol_amount > 0 AND t.block_time <= c.ct + INTERVAL 30 MINUTE""")
con.execute(f"""CREATE TABLE txm AS SELECT signature, min(compute_unit_price) cup, min(priority_fee) pf, min(coalesce(tip_amount, 0)) tip FROM read_parquet({tm!r})
    WHERE block_time >= TIMESTAMPTZ '{T0}' - INTERVAL 1 MINUTE AND block_time < TIMESTAMPTZ '{T1}' + INTERVAL 31 MINUTE GROUP BY signature""")
def build(pred):
    return con.execute(f"""WITH r AS (SELECT *, row_number() OVER (PARTITION BY mint ORDER BY block_time, slot, txi) rn FROM b WHERE {pred}),
      e AS (SELECT * FROM r WHERE rn <= 20), w AS (SELECT mint, u, sum(sol) ws, min(rn) first_rn, arg_min(signature, rn) first_sig, count(*) nb FROM e GROUP BY 1, 2),
      tot AS (SELECT mint, sum(ws) ts, count(*) nbuyers, max(is_may::int) may FROM w JOIN (SELECT DISTINCT mint m2, is_may FROM b) x ON x.m2 = w.mint GROUP BY 1),
      d AS (SELECT w.*, tot.ts, tot.nbuyers, tot.may, row_number() OVER (PARTITION BY w.mint ORDER BY ws DESC, first_rn) k FROM w JOIN tot USING (mint))
    SELECT d.mint, d.u dom, d.ws / d.ts top1_pct, d.nbuyers, d.may, m.cup, m.pf, m.tip FROM d LEFT JOIN txm m ON m.signature = d.first_sig WHERE k = 1 AND (SELECT count(*) FROM e e2 WHERE e2.mint = d.mint) >= 5""").fetchdf()
A = build("ix_name = 'buy'"); B = build("TRUE")
t.p(f"launches with >= 5 qualifying buys: rule A (ix_name='buy') {len(A):,}; rule B (ix_name LIKE 'buy%') {len(B):,}")
j = A.merge(B, on="mint", suffixes=("_a", "_b")); t.p(f"launches in both: {len(j):,}; dominant wallet differs between A and B for {(j.dom_a != j.dom_b).mean():.1%} (log: 30.6% on its sample); mean |top1_pct_a - top1_pct_b| {np.mean(np.abs(j.top1_pct_a - j.top1_pct_b)):.3f}")
def corr(df, label):
    rows = []
    for c in ("pf", "cup", "tip"):
        s = df[["top1_pct", c]].dropna(); rows.append(dict(rule=label, fee=c, n=len(s), pearson=np.corrcoef(s.top1_pct, s[c])[0, 1], spearman=stats.spearmanr(s.top1_pct, s[c])[0]))
    return rows
rows = []
for lab, df in (("A (ix_name='buy')", A), ("B (buy%)", B)):
    rows += corr(df[df.may == 0], lab + " non-mayhem")
t.p("\ncorrelation of dominant-wallet share with its first buy's fees (non-mayhem):"); t.df(pd.DataFrame(rows))
t.p("\nWITHIN bins of distinct buyers among the first 20 buys (top1_pct is mechanically a function of the number of buyers):")
rows = []
for lab, df in (("A", A), ("B", B)):
    df = df[df.may == 0].copy(); df["bin"] = pd.cut(df.nbuyers, [0, 3, 6, 10, 15, 20])
    for bn, g in df.groupby("bin", observed=True):
        for c in ("pf", "tip"):
            s = g[["top1_pct", c]].dropna()
            if len(s) > 50 and s[c].nunique() > 1: rows.append(dict(rule=lab, buyers=str(bn), fee=c, n=len(s), spearman=stats.spearmanr(s.top1_pct, s[c])[0]))
W = pd.DataFrame(rows); t.df(W, 40)
if len(W): t.p(f"mean within-bin Spearman: priority_fee A {W[(W.rule == 'A') & (W.fee == 'pf')].spearman.mean():+.3f} / B {W[(W.rule == 'B') & (W.fee == 'pf')].spearman.mean():+.3f}; tip A {W[(W.rule == 'A') & (W.fee == 'tip')].spearman.mean():+.3f} / B {W[(W.rule == 'B') & (W.fee == 'tip')].spearman.mean():+.3f}")
t.p(f"share of launches where the dominant wallet is the creator: A {np.mean([d == c for d, c in zip(A.dom, con.execute('SELECT mint, creator FROM cre').fetchdf().set_index('mint').creator.reindex(A.mint))]):.1%}")
t.verdict("X10", "SEE TABLES", "dominant-wallet change under the corrected buy rule and correlations with fees (overall and within buyer-count bins)")
t.close()
