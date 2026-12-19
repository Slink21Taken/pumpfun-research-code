#!/usr/bin/env python3
"""
imp15_x4_x8_x12_pnl_agent_bundles.py -- improvements.md X4 (PnL cannot see post-graduation exits), X8 (idea19 round trips include the mayhem agent), X12 (multi-row same-mint signatures are bundle sells, not wash).
Window: three trade files 2026-09-08 03:11 -> 09-09 15:11 UTC.
X4: launches created 09-08 03:30-15:00 (>= 24 h of curve-table life); per (wallet, mint) position from curve trades only; open if net tokens > 1% of bought tokens.
    How much of the OPEN cost basis sits in mints that later graduated (graduate table, whole corpus), and the realized return of positions in graduated vs not-graduated mints.
X8: sells that follow a buy by the same wallet in the same mint within 30 s: total vs the mayhem agent (BwWK17...).
X12: same-signature same-mint multi-row groups: composition (all sells / distinct wallets / buy+sell by one wallet).
Output: out/improvements/imp15_x4_x8_x12_pnl_agent_bundles.txt
"""
import sys, os
sys.path.insert(0, "."); sys.path.insert(0, "./improvements_diag")
import numpy as np, pandas as pd
import imp_common as C

t = C.Tee("imp15_x4_x8_x12_pnl_agent_bundles")
AGENT = "BwWK17cbHxwWBKZkUYvzxLcNQ1YVyaFezduWbtm2de6s"
con = C.connect(mem="3GB", threads=3)
trf = [p for p in C.files("trade") if p.endswith(("trade_20260908T151135.parquet", "trade_20260909T031149.parquet", "trade_20260909T151205.parquet"))]
con.execute(f"""CREATE TABLE tr AS SELECT signature, mint, trade_user u, block_time bt, slot, coalesce(tx_index, 0) txi, ix_name, CAST(sol_amount AS DOUBLE) sol, CAST(token_amount AS DOUBLE) tok,
    CASE WHEN ix_name LIKE 'buy%' THEN 'buy' WHEN ix_name = 'sell' THEN 'sell' END d FROM read_parquet({trf!r}) WHERE (ix_name LIKE 'buy%' OR ix_name = 'sell')""")
t.p("trade rows loaded {:,}; agent rows {:,} ({:.1%})".format(*con.execute(f"SELECT count(*), sum((u = '{AGENT}')::int), avg((u = '{AGENT}')::int) FROM tr").fetchone()))

# ================================================================ X4
t.p("=" * 100 + "\nX4. Curve-only PnL and graduation: how much open cost basis sits in graduated mints?\n" + "=" * 100)
con.execute(f"""CREATE TABLE cre AS SELECT mint, min(block_time) ct, bool_or(is_mayhem_mode) is_may FROM read_parquet({C.files('create', 'ALL')!r}) GROUP BY mint
    HAVING min(block_time) >= TIMESTAMPTZ '2026-09-08 03:30:00+00' AND min(block_time) < TIMESTAMPTZ '2026-09-08 15:00:00+00'""")
con.execute(f"CREATE TABLE gr AS SELECT DISTINCT mint FROM read_parquet({C.files('graduate', 'ALL')!r})")
pos = con.execute(f"""SELECT tr.mint, tr.u, c.is_may, (tr.mint IN (SELECT mint FROM gr)) grad,
      sum(CASE WHEN d = 'buy' THEN sol END) buy_sol, sum(CASE WHEN d = 'buy' THEN tok END) buy_tok, coalesce(sum(CASE WHEN d = 'sell' THEN sol END), 0) sell_sol, coalesce(sum(CASE WHEN d = 'sell' THEN tok END), 0) sell_tok
    FROM tr JOIN cre c ON c.mint = tr.mint WHERE tr.u <> '{AGENT}' GROUP BY 1, 2, 3, 4 HAVING sum(CASE WHEN d = 'buy' THEN tok END) > 0""").fetchdf()
pos["open"] = (pos.buy_tok - pos.sell_tok) > 0.01 * pos.buy_tok; pos["frac_sold"] = (pos.sell_tok / pos.buy_tok).clip(0, 1); pos["realized"] = pos.sell_sol - pos.buy_sol * pos.frac_sold; pos["ret"] = pos.realized / pos.buy_sol
t.p(f"launches created 09-08 03:30-15:00: {con.execute('SELECT count(*) FROM cre').fetchone()[0]:,}; (wallet, mint) positions {len(pos):,} (agent excluded); open {pos.open.mean():.1%}")
rows = []
for lab, g in (("non-mayhem", pos[~pos.is_may]), ("mayhem", pos[pos.is_may]), ("all", pos)):
    og = g[g.open]; rows.append(dict(stratum=lab, positions=len(g), share_open=g.open.mean(), share_positions_in_graduated=g.grad.mean(), share_OPEN_positions_in_graduated=og.grad.mean(),
                                    cost_share_open_in_graduated=og[og.grad].buy_sol.sum() / g.buy_sol.sum(), cost_share_open_total=og.buy_sol.sum() / g.buy_sol.sum(),
                                    median_realized_return_grad=g[g.grad].ret.median(), median_realized_return_notgrad=g[~g.grad].ret.median(), share_ret_gt_0_grad=(g[g.grad].ret > 0).mean(), share_ret_gt_0_notgrad=(g[~g.grad].ret > 0).mean()))
t.df(pd.DataFrame(rows))
# wallet leaderboard sensitivity: realized pnl full vs excluding graduated mints
w = pos[~pos.is_may].groupby("u").agg(pnl_all=("realized", "sum"), cost_all=("buy_sol", "sum"), n=("mint", "size"))
w2 = pos[~pos.is_may & ~pos.grad].groupby("u").agg(pnl_nograd=("realized", "sum")); W = w.join(w2, how="left").fillna({"pnl_nograd": 0}); W = W[W.n >= 5]
from scipy import stats
top_all = W.pnl_all.sort_values(ascending=False).head(100).index; top_ng = W.pnl_nograd.sort_values(ascending=False).head(100).index
t.p(f"\nwallet leaderboard (non-mayhem, >= 5 positions, {len(W):,} wallets): Spearman(realized PnL all mints, realized PnL never-graduated mints) = {stats.spearmanr(W.pnl_all, W.pnl_nograd)[0]:.3f}; overlap of the two top-100 lists {len(set(top_all) & set(top_ng))}")
gshare = pos[~pos.is_may].assign(g=lambda d: d.grad.astype(float)).groupby("u").apply(lambda d: np.average(d.g, weights=d.buy_sol) if d.buy_sol.sum() > 0 else np.nan, include_groups=False).reindex(top_all)
t.p(f"  the top-100 realized-PnL wallets put on average {gshare.mean():.1%} of their buy cost in mints that later graduated (all wallets: {np.average(pos[~pos.is_may].grad, weights=pos[~pos.is_may].buy_sol):.1%})")

# ================================================================ X8
t.p("\n" + "=" * 100 + "\nX8. Round trips (sell within 30 s of the same wallet's buy in the same mint): how much is the platform agent?\n" + "=" * 100)
rt = con.execute(f"""WITH b AS (SELECT mint, u, bt FROM tr WHERE d = 'buy'), s AS (SELECT mint, u, bt, signature FROM tr WHERE d = 'sell')
  SELECT s.u = '{AGENT}' is_agent, date_diff('millisecond', b.bt, s.bt) / 1000.0 lag_s FROM s ASOF JOIN b ON s.mint = b.mint AND s.u = b.u AND s.bt >= b.bt WHERE date_diff('second', b.bt, s.bt) <= 30""").fetchdf()
t.p(f"sells with a same-wallet buy in the same mint within the preceding 30 s: {len(rt):,}; by the mayhem agent {rt.is_agent.sum():,} ({rt.is_agent.mean():.1%}); share within 2 s: all {np.mean(rt.lag_s <= 2):.1%}; excluding the agent {np.mean(rt[~rt.is_agent].lag_s <= 2):.1%}")
ns_all, ns_ag = con.execute(f"SELECT count(*), sum((u = '{AGENT}')::int) FROM tr WHERE d = 'sell'").fetchone()
t.p(f"  total sells in the window {ns_all:,}; agent sells {ns_ag:,}")

# ================================================================ X12
t.p("\n" + "=" * 100 + "\nX12. Multi-row same-mint signatures: wash or bundle sells?\n" + "=" * 100)
g = con.execute("""SELECT signature, mint, count(*) n, count(DISTINCT u) nu, sum((d = 'sell')::int) ns, sum((d = 'buy')::int) nb FROM tr GROUP BY 1, 2 HAVING count(*) >= 2""").fetchdf()
tot = con.execute("SELECT count(*) FROM (SELECT DISTINCT signature, mint FROM tr)").fetchone()[0]
t.p(f"(signature, mint) groups with >= 2 trade rows: {len(g):,} of {tot:,} ({len(g) / tot:.2%}); rows in them {int(g.n.sum()):,}")
comp = pd.Series({"all sells, >= 2 distinct wallets": ((g.ns == g.n) & (g.nu >= 2)).mean(), "all sells, one wallet": ((g.ns == g.n) & (g.nu == 1)).mean(), "all buys": ((g.nb == g.n)).mean(), "buy+sell, one wallet (wash-like)": ((g.nb > 0) & (g.ns > 0) & (g.nu == 1)).mean(), "buy+sell, several wallets": ((g.nb > 0) & (g.ns > 0) & (g.nu >= 2)).mean()}, name="share of multi-row groups")
t.df(comp.reset_index().rename(columns={"index": "composition"}))
q = g[(g.n == 4)]; t.p(f"groups of exactly 4 rows: {len(q):,} ({len(q) / len(g):.1%} of multi-row groups); of them all sells by 4 distinct wallets {((q.ns == 4) & (q.nu == 4)).mean():.1%}")
t.verdict("X4/X8/X12", "SEE TABLES", "open cost basis in graduated mints, agent share of round trips, composition of multi-row signatures")
t.close()
