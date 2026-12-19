#!/usr/bin/env python3
"""
val09_persistent_wallets_pnl.py -- does the val03 'persistent edge' turn into REALIZED profit after fees?
Group = the 500 AUG wallets with the best MID-entry de-trended win rate (>= 100 scored trades); control = 500 random other AUG wallets with >= 100 scored trades (same activity filter).
Test windows SEP and OCT, curve-only, agent excluded, zero-reserve (non-SOL) rows excluded.  Average-cost realized PnL per (wallet, mint) within the window:
  buy cost = sol_amount + fee + creator_fee (fees ON TOP, imp02);  sell proceeds = sol_amount - fee - creator_fee;  f = min(1, sold_tokens / bought_tokens);
  realized = proceeds x min(1, bought_tokens / sold_tokens) - cost x f      (sells beyond the window's own buys are NOT booked as profit -- the X4 bug);  closed cost = cost x f.
Metrics: pooled return on closed cost, median wallet return, share of wallets with positive realized PnL, wallet-bootstrap 95% CI of the difference (top - control) in pooled return.
Closed-position return ignores positions still open at window end, which flatters a group that sells winners and keeps losers; so two further views are added: (CF0) net cash flow with every
open position worth ZERO (sourced proceeds - ALL buy cost, over all buy cost) and (MTM) open tokens marked at the mint's last curve price in the window; and the concentration of the group's realized PnL (top-10 wallets, return without them).  Output: out/validation/val09_persistent_wallets_pnl.txt
"""
import sys; sys.path.insert(0, "./validation_diag")
import val_common as V, pandas as pd, numpy as np
CACHE = "./out/cache/val_cache"
t = V.Tee("val09_persistent_wallets_pnl"); con = V.connect("8GB", 8); rng = np.random.default_rng(5)
A = con.execute(f"SELECT trade_user u, avg(win_mid) wr FROM read_parquet('{CACHE}/scored_AUG.parquet') WHERE trade_user <> '{V.AGENT}' GROUP BY 1 HAVING count(win_mid) >= 100").fetchdf()
A = A.sort_values(["wr", "u"], ascending=[False, True]).reset_index(drop=True)   # deterministic order (DuckDB group order is not)
top = list(A.head(500).u); rest = A[~A.u.isin(top)].sort_values("u"); ctrl = list(rest.sample(500, random_state=3).u)
con.register("grp_df", pd.DataFrame({"u": top + ctrl, "g": ["top"] * 500 + ["control"] * 500})); con.execute("CREATE TABLE grp AS SELECT * FROM grp_df")
rows = []; boots = {}
for lab in ("SEP", "OCT"):
    W0, W1 = V.WINDOWS[lab]; trf = V.win_files(con, "trade", lab); con.execute("DROP TABLE IF EXISTS pos")
    con.execute(f"""CREATE TABLE pos AS SELECT g.g, p.u, p.mint, p.bt, p.bc, p.st, p.sp FROM (SELECT t.trade_user u, t.mint,
        sum(CASE WHEN t.ix_name LIKE 'buy%' THEN CAST(t.token_amount AS DOUBLE) END) bt, sum(CASE WHEN t.ix_name LIKE 'buy%' THEN CAST(t.sol_amount AS DOUBLE) + CAST(t.fee AS DOUBLE) + CAST(t.creator_fee AS DOUBLE) END) bc,
        coalesce(sum(CASE WHEN t.ix_name = 'sell' THEN CAST(t.token_amount AS DOUBLE) END), 0) st, coalesce(sum(CASE WHEN t.ix_name = 'sell' THEN CAST(t.sol_amount AS DOUBLE) - CAST(t.fee AS DOUBLE) - CAST(t.creator_fee AS DOUBLE) END), 0) sp
        FROM read_parquet({trf!r}) t WHERE t.block_time >= TIMESTAMPTZ '{W0}' AND t.block_time <= TIMESTAMPTZ '{W1}' AND t.trade_user IN (SELECT u FROM grp) AND t.virtual_sol_reserves > 0 AND (t.ix_name LIKE 'buy%' OR t.ix_name = 'sell')
        GROUP BY 1, 2 HAVING sum(CASE WHEN t.ix_name LIKE 'buy%' THEN CAST(t.token_amount AS DOUBLE) END) > 0) p JOIN grp g USING (u)""")
    con.execute("DROP TABLE IF EXISTS lastp")
    con.execute(f"""CREATE TABLE lastp AS SELECT mint, arg_max(CAST(virtual_sol_reserves AS DOUBLE) / CAST(virtual_token_reserves AS DOUBLE), (block_time, slot, coalesce(tx_index, 0))) lp FROM read_parquet({trf!r})
        WHERE block_time <= TIMESTAMPTZ '{W1}' AND virtual_token_reserves > 0 AND virtual_sol_reserves > 0 AND mint IN (SELECT mint FROM pos) GROUP BY 1""")
    w = con.execute("""SELECT g, u, count(*) positions, sum(bc * least(1.0, st / bt)) closed_cost, sum(sp * least(1.0, bt / greatest(st, 1e-9)) * (st > 0)::INT - bc * least(1.0, st / bt)) realized,
        sum(bc) all_cost, sum(sp * least(1.0, bt / greatest(st, 1e-9)) * (st > 0)::INT) sourced_proceeds, sum(greatest(bt - st, 0) * coalesce(l.lp, 0)) open_mark FROM pos LEFT JOIN lastp l USING (mint) GROUP BY 1, 2""").fetchdf()
    w["cf0"] = w.sourced_proceeds - w.all_cost; w["mtm"] = w.sourced_proceeds + w.open_mark - w.all_cost
    w["ret"] = w.realized / w.closed_cost.where(w.closed_cost > 0)
    for gname in ("top", "control"):
        x = w[w.g == gname]; xc = x[x.closed_cost > 0]
        rows.append(dict(window=lab, group=gname, wallets_active=len(x), wallets_with_closed_positions=len(xc), pooled_return=xc.realized.sum() / xc.closed_cost.sum(), median_wallet_return=xc.ret.median(), share_wallets_positive=(xc.realized > 0).mean(),
                         mean_realized_SOL=xc.realized.mean() / 1e9, total_closed_cost_SOL=xc.closed_cost.sum() / 1e9,
                         cf0_return_open_worth_zero=x.cf0.sum() / x.all_cost.sum(), mtm_return_open_at_last_price=x.mtm.sum() / x.all_cost.sum(), share_wallets_cf0_positive=(x.cf0 > 0).mean(),
                         top10_share_of_realized=xc.realized.nlargest(10).sum() / xc.realized.sum() if xc.realized.sum() > 0 else np.nan,
                         pooled_return_ex_top10=(xc.realized.sum() - xc.realized.nlargest(10).sum()) / (xc.closed_cost.sum() - xc.loc[xc.realized.nlargest(10).index].closed_cost.sum())))
    tp, cp = w[(w.g == "top") & (w.closed_cost > 0)], w[(w.g == "control") & (w.closed_cost > 0)]
    d = [tp.sample(len(tp), replace=True, random_state=int(rng.integers(1 << 30))).pipe(lambda z: z.realized.sum() / z.closed_cost.sum()) - cp.sample(len(cp), replace=True, random_state=int(rng.integers(1 << 30))).pipe(lambda z: z.realized.sum() / z.closed_cost.sum()) for _ in range(500)]
    boots[lab] = (np.percentile(d, 2.5), np.percentile(d, 97.5))
T = pd.DataFrame(rows); t.p("\nREALIZED PnL AFTER FEES (curve-only, average cost, sourced sells only), AUG-selected top-500 vs 500 matched-activity controls\n"); t.df(T)
res = []
for lab in ("SEP", "OCT"):
    a = T[(T.window == lab) & (T.group == "top")].iloc[0]; b = T[(T.window == lab) & (T.group == "control")].iloc[0]; lo, hi = boots[lab]
    res.append(f"{lab}: pooled return top {a.pooled_return:+.2%} vs control {b.pooled_return:+.2%}, difference CI [{lo:+.2%}, {hi:+.2%}]; positive wallets {a.share_wallets_positive:.0%} vs {b.share_wallets_positive:.0%}; top group mean realized {a.mean_realized_SOL:+.2f} SOL per wallet")
for r in res: t.p("  " + r)
t.verdict("val09", "see lines", "; ".join(res)); T.to_csv(f"{V.OUT}/val09_pnl.csv", index=False); t.close()
