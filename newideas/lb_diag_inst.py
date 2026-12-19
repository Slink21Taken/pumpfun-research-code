#!/usr/bin/env python3
"""lb_diag_inst.py <blocks...> -- post hoc (not in the rules): is the leaderboard's 'received tokens' profit a transfer inside staged graduations?  Per block, PnL by category over ALL wallets, split by launch type; share of the top 1,000's PnL earned in instant buyouts."""
from nlib import *
OUT = f"{PROJ}/out/lb5"; P = Log("lb_diag_inst"); c = con("4GB", 4); o = []
for b in sys.argv[1:]:
    q = c.execute(f"""SELECT CASE WHEN l.gt IS NOT NULL AND l.gt - l.ct <= 1000 THEN 'instant buyout' WHEN l.gt IS NOT NULL THEN 'other graduate' ELSE 'not graduated' END typ, p.cat, count(DISTINCT p.mid) launches, sum(p.pnl) pnl, sum(p.stake) stake, sum(p.pnl) FILTER (WHERE t.wid IS NOT NULL) top_pnl
        FROM '{OUT}/pos_{b}.parquet' p JOIN '{BASE}/lab_{b}.parquet' l USING (mid) LEFT JOIN '{OUT}/top_{b}.parquet' t USING (wid) GROUP BY 1, 2""").df(); q["block"] = b; o.append(q)
Z = pd.concat(o); P("PnL (SOL) by launch type and category, ALL wallets (pnl) and the top 1,000 (top_pnl), summed over the blocks given\n" + Z.groupby(["typ", "cat"])[["pnl", "stake", "top_pnl"]].sum().round(0).to_string())
g = Z.groupby(["block", "typ"]).agg(pnl=("pnl", "sum"), top=("top_pnl", "sum")).reset_index(); tt = Z.groupby("block").top_pnl.sum()
P("\nper block: net PnL of all wallets in instant buyouts (= minus what flows to fees, the vault and SOL left in pools), and the top 1,000's PnL earned there as a share of their total\n" + pd.DataFrame({"inst_all_wallets_net": g[g.typ == "instant buyout"].set_index("block").pnl, "inst_top_pnl": g[g.typ == "instant buyout"].set_index("block").top, "top_share_in_inst": g[g.typ == "instant buyout"].set_index("block").top / tt}).round(3).to_string())
w = Z[Z.typ == "instant buyout"].pivot_table(index="block", columns="cat", values="pnl", aggfunc="sum").round(0); P("\ninstant buyouts, all wallets, PnL by category per block (L = buyout side incl. creation-transaction buyers, X = sellers of received tokens, O = ordinary pool traders)\n" + w.to_string()); P.done()
