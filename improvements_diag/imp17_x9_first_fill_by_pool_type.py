#!/usr/bin/env python3
"""
imp17_x9_first_fill_by_pool_type.py -- improvements.md X9: idea15's first-fill concentration pooled mayhem (agent) pools with normal pools.
Uses the stored out/idea15/idea15_first_meaningful_swap_per_mint.parquet and stratifies by create_events.is_mayhem_mode (deduped by mint).
Output: out/improvements/imp17_x9_first_fill_by_pool_type.txt
"""
import sys
sys.path.insert(0, "."); sys.path.insert(0, "./improvements_diag")
import numpy as np, pandas as pd
import imp_common as C
t = C.Tee("imp17_x9_first_fill_by_pool_type")
con = C.connect(mem="2GB", threads=2)
F = pd.read_parquet(f"{C.PROJECT}/out/idea15/idea15_first_meaningful_swap_per_mint.parquet")
t.p(f"first-meaningful-swap rows {len(F):,}; columns {list(F.columns)}")
mc = [c for c in F.columns if c == "mint"][0]; wc = [c for c in F.columns if c in ("trader", "trade_user", "user", "wallet", "first_trader")]
t.p(f"trader column candidates: {wc}")
cm = con.execute(f"SELECT mint, bool_or(is_mayhem_mode) may FROM read_parquet({C.files('create', 'ALL')!r}) GROUP BY mint").fetchdf()
F = F.merge(cm, on="mint", how="left"); t.p(f"rows with a create row (mayhem flag known): {F.may.notna().mean():.1%}; mayhem share among them {F.may.mean():.1%}")
AG = "BwWK17cbHxwWBKZkUYvzxLcNQ1YVyaFezduWbtm2de6s"
w = wc[0] if wc else None
if w:
    rows = []
    for lab, d in (("all pools (as in idea15)", F), ("mayhem pools", F[F.may == True]), ("NORMAL pools (create row, not mayhem)", F[F.may == False]), ("no create row", F[F.may.isna()])):
        vc = d[w].value_counts(); top = vc.head(1)
        rows.append(dict(stratum=lab, pools=len(d), top_filler=(top.index[0][:8] if len(top) else None), top_filler_pools=int(top.iloc[0]) if len(top) else 0, top_share=float(top.iloc[0] / len(d)) if len(top) else np.nan,
                         agent_pools=int((d[w] == AG).sum()), agent_share=float((d[w] == AG).mean()), top10_share=float(vc.head(10).sum() / len(d)), distinct_fillers=int(len(vc))))
    t.df(pd.DataFrame(rows))
    nd = F[F.may == False]; vc = nd[w].value_counts().head(10)
    t.p("top 10 first fillers on NORMAL pools: " + "; ".join(f"{k[:8]} {v:,}" for k, v in vc.items()))
else:
    t.p("no trader column found in the stored parquet")
t.verdict("X9", "SEE TABLES", "agent share of first fills by pool type")
t.close()
