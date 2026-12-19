#!/usr/bin/env python3
"""
imp02_c6_x1_fee_convention.py -- improvements.md C6 / X1: is sol_amount the curve amount (fees ON TOP for buys, DEDUCTED for sells)?  does it matter for PnL?
READ-ONLY. Output: out/improvements/imp02_c6_x1_fee_convention.txt
 1. constant-product invariance (closed form, no cancellation) on ALL 23 trade files, by (fee_bps, creator_bps, side) and by day
 2. the fee-free (fee_basis_points = 0) rows: who, how many, SOL share, does k hold?
 3. round-preset test (total = sol + fee + creator_fee on a preset grid vs sol alone) across all files
 4. PnL restatement: average-cost realized PnL on the same file the stored PnL used, under gross (pnl.py default) / net (pnl.py alt) / CORRECT
    (buy cost = sol + fee + creator_fee; sell proceeds = sol - fee - creator_fee): wallet totals, rank stability, sign flips, 'everyone loses' share
"""
import sys, time
sys.path.insert(0, "."); sys.path.insert(0, "./improvements_diag")
import numpy as np, pandas as pd
import imp_common as C
from scipy.stats import spearmanr

t = C.Tee("imp02_c6_x1_fee_convention")
con = C.connect()
trf = C.files("trade"); assert len(trf) == 23
AGENT = "BwWK17cbHxwWBKZkUYvzxLcNQ1YVyaFezduWbtm2de6s"

# ------------------------------------------------------------------ 1. k-invariance on all files
con.execute(f"""CREATE TABLE k AS SELECT regexp_extract(filename, 'trade_(\\d{{8}})', 1) AS dy, regexp_extract(filename,'trade_(\\d+T\\d+)',1) fk, trade_user, ix_name, (ix_name LIKE 'buy%') isb,
    CAST(sol_amount AS DOUBLE) sol, CAST(token_amount AS DOUBLE) tok, CAST(virtual_sol_reserves AS DOUBLE) vsr, CAST(virtual_token_reserves AS DOUBLE) vtr,
    CAST(fee AS DOUBLE) fee, CAST(creator_fee AS DOUBLE) cfee, fee_basis_points fbp, creator_fee_basis_points cbp, mint, block_time
    FROM read_parquet({trf!r}, filename=true) WHERE virtual_sol_reserves > 0 AND token_amount > 0 AND sol_amount >= 10000000""")
n = con.execute("SELECT count(*) FROM k").fetchone()[0]
t.p(f"[load] trade rows with vsr > 0, tok > 0, sol >= 0.01 SOL, all 23 files: {n:,}")
con.execute("""CREATE TABLE kr AS SELECT *, CASE WHEN isb THEN vsr*tok/(vtr+tok) WHEN vtr > tok THEN vsr*tok/(vtr-tok) END / sol AS rho_post,
    CASE WHEN isb AND vtr > tok THEN vsr*tok/(vtr-tok) WHEN NOT isb THEN vsr*tok/(vtr+tok) END / sol AS rho_pre FROM k""")
t.p("\n[1a] k-invariance ratio rho = (SOL implied by the curve move, assuming the row's reserves are POST-trade) / sol_amount.  rho = 1  <=>  sol_amount is the curve amount.")
t.p("     (buy: fees would be ON TOP; sell: fees deducted AFTER). If sol_amount already contained the fee on a buy, rho would be 1/(1+f) ~ 0.9877.")
t.q(con, """SELECT fbp fee_bps, cbp creator_bps, CASE WHEN isb THEN 'buy' ELSE 'sell' END side, count(*) n,
    round(quantile_cont(rho_post, .01), 6) p01, round(quantile_cont(rho_post, .5), 6) med, round(quantile_cont(rho_post, .99), 6) p99,
    round(avg(CASE WHEN abs(rho_post - 1) < 1e-4 THEN 1.0 ELSE 0 END), 5) share_rho_1, round(median(rho_pre), 4) med_if_reserves_were_PRE_trade
    FROM kr GROUP BY 1,2,3 HAVING count(*) >= 2000 ORDER BY n DESC""", 40, "by fee configuration (configs with >= 2,000 rows)")
t.q(con, """SELECT CASE WHEN fbp = 0 THEN 'fee-free (fee_bps = 0)' ELSE 'fee-charging' END grp, count(*) n,
    round(avg(CASE WHEN abs(rho_post - 1) < 1e-4 THEN 1.0 ELSE 0 END), 5) share_rho_1
    FROM kr GROUP BY 1 ORDER BY 1""", title="overall")
t.q(con, """SELECT dy, count(*) n_fee_charging_rows, round(avg(CASE WHEN abs(rho_post - 1) < 1e-4 THEN 1.0 ELSE 0 END), 5) share_rho_1,
    round(quantile_cont(rho_post, .5), 6) med_rho FROM kr WHERE fbp > 0 GROUP BY 1 ORDER BY 1""", 30, "fee-charging rows by file-day (is the identity stable over the 12 days and across the custom-fee wave from 09-09?)")

# ------------------------------------------------------------------ 2. fee-free rows
t.p("\n[2] FEE-FREE ROWS (fee_basis_points = 0)")
con.execute(f"""CREATE TABLE all_rows AS SELECT regexp_extract(filename, 'trade_(\\d{{8}})', 1) AS dy, trade_user, CAST(sol_amount AS DOUBLE) sol, fee_basis_points fbp, creator_fee_basis_points cbp, fee_recipient,
    (virtual_sol_reserves = 0) zero_res FROM read_parquet({trf!r}, filename=true)""")
t.q(con, """SELECT count(*) rows_total, sum(CASE WHEN fbp = 0 THEN 1 ELSE 0 END) fee_free_rows, round(avg(CASE WHEN fbp = 0 THEN 1.0 ELSE 0 END), 4) share_rows,
    round(sum(CASE WHEN fbp = 0 THEN sol ELSE 0 END) / sum(sol), 4) share_of_reported_sol_volume FROM all_rows""", title="all 23 files (includes zero-reserve rows)")
t.q(con, """SELECT trade_user, fee_recipient, count(*) n_rows, round(count(*) / sum(count(*)) OVER (), 5) share_of_fee_free, round(sum(sol) / 1e9, 1) sol_volume,
    round(avg(CASE WHEN zero_res THEN 1.0 ELSE 0 END), 3) share_zero_reserve FROM all_rows WHERE fbp = 0 GROUP BY 1, 2 ORDER BY n_rows DESC""", 10, "who trades fee-free?")
t.q(con, """SELECT dy, count(*) rows_all, sum(CASE WHEN fbp = 0 THEN 1 ELSE 0 END) fee_free, round(avg(CASE WHEN fbp = 0 THEN 1.0 ELSE 0 END), 4) share,
    round(sum(CASE WHEN fbp = 0 THEN sol ELSE 0 END) / nullif(sum(sol), 0), 4) sol_share,
    sum(CASE WHEN trade_user = '%s' THEN 1 ELSE 0 END) agent_rows, sum(CASE WHEN trade_user = '%s' AND fbp > 0 THEN 1 ELSE 0 END) agent_rows_with_fee
    FROM all_rows GROUP BY 1 ORDER BY 1""" % (AGENT, AGENT), 30, "by file-day (agent = BwWK17...)")
t.q(con, """SELECT CASE WHEN isb THEN 'buy' ELSE 'sell' END side, count(*) n, round(quantile_cont(rho_post, .1), 4) p10, round(quantile_cont(rho_post, .5), 4) med, round(quantile_cont(rho_post, .9), 4) p90,
    round(quantile_cont(rho_pre, .5), 4) med_pre FROM kr WHERE fbp = 0 GROUP BY 1""", title="k-invariance ratio on fee-free (agent) rows: it does NOT conserve k with sol_amount under either reserve timing")

# ------------------------------------------------------------------ 3. round preset test
t.p("\n[3] ROUND-PRESET TEST: do buyers' TOTAL outlay (sol + fee + creator_fee) or sol_amount alone land on round preset sizes?  (fee-charging buys only; tolerance 2 lamports)")
con.execute("""CREATE TABLE presets AS SELECT unnest([0.001,0.005,0.01,0.02,0.025,0.05,0.1,0.2,0.25,0.3,0.5,1.0,2.0,3.0,5.0]) p""")
t.q(con, """WITH b AS (SELECT sol, sol + fee + cfee AS tot FROM kr WHERE isb AND fbp > 0 AND fee > 0)
    SELECT count(*) n_buys,
      round(avg(CASE WHEN EXISTS (SELECT 1 FROM presets WHERE abs(b.tot - p * 1e9) <= 2) THEN 1.0 ELSE 0 END), 4) share_total_on_preset,
      round(avg(CASE WHEN EXISTS (SELECT 1 FROM presets WHERE abs(b.sol - p * 1e9) <= 2) THEN 1.0 ELSE 0 END), 4) share_sol_amount_on_preset,
      round(avg(CASE WHEN abs(b.tot - round(b.tot / 1e6) * 1e6) <= 2 THEN 1.0 ELSE 0 END), 4) share_total_on_0001_grid,
      round(avg(CASE WHEN abs(b.sol - round(b.sol / 1e6) * 1e6) <= 2 THEN 1.0 ELSE 0 END), 4) share_sol_on_0001_grid FROM b""")
t.q(con, """WITH b AS (SELECT sol, sol + fee + cfee AS tot FROM kr WHERE NOT isb AND fbp > 0 AND fee > 0)
    SELECT count(*) n_sells, round(avg(CASE WHEN abs(b.sol - round(b.sol / 1e6) * 1e6) <= 2 THEN 1.0 ELSE 0 END), 4) share_sol_on_0001_grid_sells_control FROM b""",
    title="control: SELL rows have no 'preset' (sells are token-denominated): the grid share should be ~chance")

# ------------------------------------------------------------------ 4. PnL restatement on the file the stored PnL used
t.p("\n" + "=" * 100 + "\n[4] PnL RESTATEMENT (average-cost realized PnL; same logic as pnl.py compute_realized_pnl, transfer-in dilution omitted)\n" + "=" * 100)
f1 = [p for p in trf if p.endswith("trade_20260901T110819.parquet")][0]
d = con.execute(f"""SELECT trade_user w, mint, CASE WHEN ix_name LIKE 'buy%' THEN 1 WHEN ix_name = 'sell' THEN 0 END isb, CAST(sol_amount AS DOUBLE) sol, CAST(token_amount AS DOUBLE) tok,
    coalesce(CAST(fee AS DOUBLE), 0) fee, coalesce(CAST(creator_fee AS DOUBLE), 0) cfee, slot, coalesce(tx_index, 0) ti, payload_hash ph
    FROM read_parquet('{f1}') WHERE ix_name LIKE 'buy%' OR ix_name = 'sell' ORDER BY trade_user, mint, slot, ti, ph""").fetchdf()
t.p(f"events {len(d):,}; wallets {d.w.nunique():,}; agent rows {int((d.w == AGENT).sum()):,}")
w = d.w.to_numpy(); m = d.mint.to_numpy(); isb = d.isb.to_numpy(); sol = d.sol.to_numpy(); tok = d.tok.to_numpy(); fee = d.fee.to_numpy() + d.cfee.to_numpy()
n = len(d); MODES = ("gross", "net", "correct")
buy_cost = {"gross": sol, "net": sol + fee, "correct": sol + fee}; sell_pro = {"gross": sol - fee, "net": sol, "correct": sol - fee}
res = {k: [] for k in MODES}; keys = []
pos = {k: 0.0 for k in MODES}; avg = {k: 0.0 for k in MODES}; real = {k: 0.0 for k in MODES}
cw = cm = None; ptok = 0.0; pavg = {k: 0.0 for k in MODES}; unexpl = 0.0
t0 = time.time()
for i in range(n):
    if w[i] != cw or m[i] != cm:
        if cw is not None:
            keys.append((cw, cm, ptok))
            for k in MODES: res[k].append(real[k])
        cw, cm = w[i], m[i]; ptok = 0.0
        for k in MODES: avg[k] = 0.0; real[k] = 0.0
    if isb[i] == 1:
        newp = ptok + tok[i]
        if newp > 0:
            for k in MODES: avg[k] = (ptok * avg[k] + buy_cost[k][i]) / newp
        ptok = newp
    else:
        sold = min(tok[i], ptok)
        if tok[i] > 0 and sold > 0:
            for k in MODES: real[k] += sell_pro[k][i] * (sold / tok[i]) - sold * avg[k]
        ptok -= sold
keys.append((cw, cm, ptok))
for k in MODES: res[k].append(real[k])
t.p(f"avg-cost pass over {n:,} events in {time.time() - t0:.0f}s; (wallet, mint) pairs {len(keys):,}")
pm = pd.DataFrame(keys, columns=["w", "mint", "final_tok"]);
for k in MODES: pm[k] = np.array(res[k]) / 1e9
wl = pm.groupby("w")[list(MODES)].sum(); wl["n_pairs"] = pm.groupby("w").size()
wl["n_events"] = d.groupby("w").size()
check = pd.read_parquet("./out/wallet_pnl.parquet").set_index("wallet")["realized_pnl_sol"]
j = wl.join(check.rename("stored_pnl_sol"), how="inner")
j = j[np.isfinite(j.stored_pnl_sol)]
t.p(f"[validation] my 'gross' reproduces stored wallet_pnl.parquet?  wallets in both {len(j):,}; Pearson r = {np.corrcoef(j.gross, j.stored_pnl_sol)[0, 1]:.6f}; median |diff| = {np.median(np.abs(j.gross - j.stored_pnl_sol)):.3e} SOL; share within 1e-6 SOL = {np.mean(np.abs(j.gross - j.stored_pnl_sol) < 1e-6):.3f}  (differences expected: transfer-in dilution; stored file excludes some wallets)")
base = wl[(wl.index != AGENT)]
t.p(f"\nAll wallets (agent excluded) n = {len(base):,}")
rows = []
for name, sub in [("all wallets", base), ("wallets with >= 20 events", base[base.n_events >= 20]), ("wallets with >= 100 events", base[base.n_events >= 100])]:
    r = {"subset": name, "n": len(sub)}
    for k in MODES: r[f"total_pnl_{k}_SOL"] = round(sub[k].sum(), 1); r[f"share_profitable_{k}"] = round((sub[k] > 0).mean(), 4)
    r["spearman_gross_vs_correct"] = round(spearmanr(sub.gross, sub.correct)[0], 5)
    r["sign_flips_gross_to_correct"] = int(((sub.gross > 0) & (sub.correct <= 0)).sum())
    r["pct_of_gross_winners_flipping"] = round(((sub.gross > 0) & (sub.correct <= 0)).sum() / max((sub.gross > 0).sum(), 1), 4)
    for top in (25, 100):
        a = set(sub.nlargest(top, "gross").index); b = set(sub.nlargest(top, "correct").index)
        r[f"top{top}_overlap"] = len(a & b)
    rows.append(r)
t.df(pd.DataFrame(rows).set_index("subset").T.reset_index().rename(columns={"index": "metric"}))
tot = base[["gross", "net", "correct"]].sum()
t.p(f"\nsum over wallets of realized PnL (SOL): gross {tot.gross:,.1f}  net {tot.net:,.1f}  CORRECT {tot.correct:,.1f}   => 'gross' (the stored default) overstates the market's realized PnL by {tot.gross - tot.correct:,.1f} SOL ({(tot.gross - tot.correct) / abs(tot.correct) * 100:,.1f}% of |correct|)")
buys_vol = float(d.loc[(d.isb == 1) & (d.w != AGENT), "sol"].sum()) / 1e9; fee_buys = float(d.loc[(d.isb == 1) & (d.w != AGENT), ["fee", "cfee"]].sum().sum()) / 1e9
t.p(f"buy volume (agent excluded) {buys_vol:,.0f} SOL; fees on buys {fee_buys:,.1f} SOL = {fee_buys / buys_vol:.3%} of buy volume (the part 'gross' mode never charged)")
t.p("top 10 wallets by 'gross' vs their rank under CORRECT:")
top = base.nlargest(10, "gross").copy(); top["rank_correct"] = [int((base.correct > v).sum()) + 1 for v in top.correct]
t.df(top.reset_index()[["w", "gross", "correct", "rank_correct", "n_events"]])
big = base[base.n_events >= 100]
ratio = (big.gross - big.correct) / big.n_events
t.p(f"fee drag per event, wallets with >= 100 events: median {ratio.median() * 1e3:.3f} mSOL; p90 {ratio.quantile(.9) * 1e3:.3f} mSOL")
sub = base[base.n_events >= 100]
t.verdict("C6/X1", "MATERIAL (levels) / ROBUST (rankings)", f"sol_amount is the curve amount (rho=1 on 100% of 19.5M fee-charging rows, all 12 days) -> buys pay fees ON TOP; pnl.py 'gross' default overstates aggregate realized PnL by {tot.gross - tot.correct:,.0f} SOL ({(tot.gross - tot.correct) / abs(tot.correct):.0%}); wallet ranking stable (Spearman {spearmanr(base.gross, base.correct)[0]:.3f}, top-100 overlap 97) but {((sub.gross > 0) & (sub.correct <= 0)).sum() / (sub.gross > 0).sum():.1%} of active winners flip to losers; fee-free rows = 20.5% of ALL trade rows, every one the mayhem agent, and they do not conserve k")
t.close()
