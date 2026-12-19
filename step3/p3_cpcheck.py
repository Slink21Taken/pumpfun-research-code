#!/usr/bin/env python3
"""step3/p3_cpcheck.py -- POST HOC descriptive diagnostic (2026-12-09, after p3_winrate's SEP run showed PRE 0.997 vs PRE_CP 0.981): does the constant-product reconstruction of a trade's PRE-trade reserves equal the stored POST-trade
reserves of the previous row of the same mint?  One SEP trade file (trade_20260910T031245); curve rows with positive reserves, ordered (slot, coalesce(tx_index,0), payload_hash).  Candidates for the pre-trade virtual SOL:
vs - sol (buy) / vs + sol (sell) [as in p3]; the sell side also with + fee + creator_fee (if sol_amount were net of fees).  Match = |reconstructed / previous - 1| < 1e-9.  Output out/step3/p3_cpcheck.txt."""
import sys, numpy as np, pandas as pd, pyarrow.parquet as pq
sys.path.insert(0, "./step3"); import common as C
t = pq.read_table(C.PATH[("trade", "trade_20260910T031245.parquet")], columns=["mint", "slot", "tx_index", "payload_hash", "ix_name", "is_buy", "virtual_sol_reserves", "virtual_token_reserves", "sol_amount", "token_amount", "fee", "creator_fee"]).to_pandas()
t = t[(t.ix_name.str.startswith("buy") | (t.ix_name == "sell")) & (t.virtual_sol_reserves > 0) & (t.virtual_token_reserves > 0)].copy()
t["ph"] = t.payload_hash.map(bytes.hex); t["txi"] = t.tx_index.fillna(0); t = t.sort_values(["mint", "slot", "txi", "ph"])
t["buy"] = t.ix_name.str.startswith("buy"); prev_vs = t.groupby("mint").virtual_sol_reserves.shift(); prev_vt = t.groupby("mint").virtual_token_reserves.shift()
d = t[prev_vs.notna()].copy(); d["pvs"] = prev_vs[d.index]; d["pvt"] = prev_vt[d.index]; sg = np.where(d.buy, 1, -1)
d["cvs"] = d.virtual_sol_reserves - sg * d.sol_amount; d["cvt"] = d.virtual_token_reserves + sg * d.token_amount
d["cvs_fee"] = np.where(d.buy, d.cvs, d.virtual_sol_reserves + d.sol_amount + d.fee.fillna(0) + d.creator_fee.fillna(0))
d["vs_match"] = (d.cvs / d.pvs - 1).abs() < 1e-9; d["vt_match"] = (d.cvt / d.pvt - 1).abs() < 1e-9; d["vs_fee_match"] = (d.cvs_fee / d.pvs - 1).abs() < 1e-9
d["price_ratio"] = (d.cvs / d.cvt) / (d.pvs / d.pvt)
out = [f"# p3_cpcheck: {len(d):,} consecutive curve-row pairs in one SEP file", d.groupby("buy")[["vs_match", "vt_match", "vs_fee_match"]].mean().to_string(),
       "price ratio reconstructed-pre / previous-post, quantiles by side:", d.groupby("buy").price_ratio.quantile([.01, .1, .5, .9, .99]).unstack().to_string(),
       "share of pairs where reconstructed pre == previous post (both reserves): " + f"{(d.vs_match & d.vt_match).mean():.4%}",
       "pairs that do NOT match, by same-slot / not: " + str(d[~(d.vs_match & d.vt_match)].assign(same=lambda x: x.slot == t.loc[x.index].slot).shape)]
s = "\n".join(out); print(s); open(f"{C.OUT}/p3_cpcheck.txt", "w").write(s + "\n")
# --- breakdown by ix_name (appended 2026-12-09, same run conventions)
d["both"] = d.vs_match & d.vt_match; d["delta_vs"] = d.virtual_sol_reserves - d.pvs
g = d.groupby("ix_name").agg(pairs=("both", "size"), match=("both", "mean"), vs_match=("vs_match", "mean"), vt_match=("vt_match", "mean"))
x = d[~d.vs_match & d.vt_match]; x = x.assign(ratio=(x.delta_vs.abs() / x.sol_amount.replace(0, np.nan)))
s2 = "\nby ix_name:\n" + g.to_string() + "\nrows with token side matching but SOL side not: " + f"{len(x):,}; |delta vs| / sol_amount quantiles: " + x.ratio.quantile([.1, .5, .9]).round(4).to_dict().__repr__() + \
     "\n  by ix_name: " + x.ix_name.value_counts().to_dict().__repr__() + "\n  sol_amount == 0 among them: " + f"{(x.sol_amount == 0).mean():.4%}"
print(s2); open(f"{C.OUT}/p3_cpcheck.txt", "a").write(s2 + "\n")
# --- who are the mismatching plain buy/sell rows? (appended 2026-12-09)
u = pq.read_table(C.PATH[("trade", "trade_20260910T031245.parquet")], columns=["payload_hash", "trade_user", "fee_basis_points"]).to_pandas(); u["ph"] = u.payload_hash.map(bytes.hex); u = u.drop(columns=["payload_hash"]).drop_duplicates("ph")
d = d.merge(u, on="ph", how="left"); d["agent"] = d.trade_user == C.AGENT; d["prev_agent"] = d.groupby("mint").agent.shift().fillna(False) if False else False
pl = d[d.ix_name.isin(["buy", "sell"])]
s3 = ("\nplain buy/sell rows: match share by agent row: " + pl.groupby("agent").both.mean().round(4).to_dict().__repr__() + "; agent share of plain rows " + f"{pl.agent.mean():.4f}"
      + "\nplain non-agent rows: match share by fee_basis_points==0: " + pl[~pl.agent].groupby(pl[~pl.agent].fee_basis_points.fillna(0) == 0).both.mean().round(4).to_dict().__repr__()
      + "\nmismatching plain rows: agent share " + f"{pl[~pl.both].agent.mean():.4f}")
print(s3); open(f"{C.OUT}/p3_cpcheck.txt", "a").write(s3 + "\n")
