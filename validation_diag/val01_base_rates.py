#!/usr/bin/env python3
"""
val01_base_rates.py -- do the structural base rates behind the Sep 1-12 findings hold in an August (08-16 -> 08-20 22:00) and an October (10-01 -> 10-05 22:00) window of equal length?
SIMPLE DIAGNOSTIC (not a full re-run).  Same code for all three windows; SEP = the clean 09-07 16:30 -> 09-12 15:04 window.
Metrics (each tied to a finding that rests on it): mayhem share and Token-2022 share of launches; 6 h graduation rate (normal/mayhem); instant (<= 1 s) share of normal graduates (X16);
zero-reserve (non-SOL-quoted) share of launches with early trades (C4/X6); agent share of buys and agent presence on mayhem launches (S5/X8); fee regime (fee_bps, creator_fee_bps) shares; trade rows per day.
Rule declared BEFORE looking at AUG/OCT: a rate 'stayed' if within +-25% relative (or +-0.01 absolute for rates < 4%) of the SEP value; otherwise DRIFTED.
Output: out/validation/val01_base_rates.txt
"""
import sys; sys.path.insert(0, "./validation_diag")
import val_common as V, pandas as pd, numpy as np
t = V.Tee("val01_base_rates"); con = V.connect("6GB", 6)
res = {}; fee_tabs = {}
for lab in V.LABELS:
    W0, W1 = V.WINDOWS[lab]; CE = V.cohort_end(lab); trf = V.win_files(con, "trade", lab); crf = V.tfiles("create", lab); grf = V.tfiles("graduate", lab)
    t.p(f"\n=== {lab}: window {W0} -> {W1}; launch cohort created <= {CE}; trade files {len(trf)}")
    con.execute("DROP TABLE IF EXISTS cre"); con.execute("DROP TABLE IF EXISTS gr")
    con.execute(f"""CREATE TABLE cre AS SELECT mint, min(block_time) ct, bool_or(is_mayhem_mode) is_may, max(token_program) tp FROM read_parquet({crf!r})
        WHERE block_time >= TIMESTAMPTZ '{W0}' AND block_time <= TIMESTAMPTZ '{CE}' GROUP BY 1""")
    con.execute(f"CREATE TABLE gr AS SELECT mint, min(block_time) gt FROM read_parquet({grf!r}) GROUP BY 1")
    r = {}
    n, may, t22 = con.execute("SELECT count(*), avg(is_may::int), avg((tp ILIKE '%Tokenz%')::int) FROM cre").fetchall()[0]
    r["launches_per_day"] = n / ((pd.Timestamp(CE) - pd.Timestamp(W0)) / pd.Timedelta(days=1)); r["mayhem_share"] = may; r["token2022_share"] = t22
    g = con.execute("""SELECT is_may, count(*) n, avg((gt IS NOT NULL AND gt - ct <= INTERVAL 6 HOUR)::int) grad6, sum((gt IS NOT NULL AND gt - ct <= INTERVAL 6 HOUR)::int) ng,
        sum((gt IS NOT NULL AND gt - ct <= INTERVAL 1 SECOND)::int) ninst, sum((gt IS NOT NULL AND gt - ct > INTERVAL 1 SECOND AND gt - ct <= INTERVAL 60 SECOND)::int) nfast
        FROM cre LEFT JOIN gr USING (mint) GROUP BY 1""").fetchdf().set_index("is_may")
    for m, name in ((False, "normal"), (True, "mayhem")):
        if m in g.index: r[f"grad6_{name}"] = g.loc[m, "grad6"]; r[f"n_grad_{name}"] = float(g.loc[m, "ng"])
        else: r[f"grad6_{name}"] = np.nan
    if False in g.index and g.loc[False, "ng"] > 0: r["instant_share_of_normal_grads"] = g.loc[False, "ninst"] / g.loc[False, "ng"]; r["le60s_share_of_normal_grads"] = (g.loc[False, "ninst"] + g.loc[False, "nfast"]) / g.loc[False, "ng"]
    # zero-reserve launches: every trade row in the first 60 s has virtual_sol_reserves = 0
    z = con.execute(f"""SELECT is_may, count(*) n, avg(allz::int) zero_share FROM (SELECT c.mint, c.is_may, bool_and(t.virtual_sol_reserves = 0) allz FROM cre c JOIN read_parquet({trf!r}) t ON t.mint = c.mint
        AND t.block_time >= c.ct AND t.block_time <= c.ct + INTERVAL 60 SECOND GROUP BY 1, 2) GROUP BY 1""").fetchdf().set_index("is_may")
    zn = con.execute(f"""SELECT avg(allz::int) FROM (SELECT c.mint, bool_and(t.virtual_sol_reserves = 0) allz FROM cre c JOIN read_parquet({trf!r}) t ON t.mint = c.mint AND t.block_time >= c.ct AND t.block_time <= c.ct + INTERVAL 60 SECOND GROUP BY 1)""").fetchall()[0][0]
    r["zero_reserve_launch_share_all"] = zn
    for m, name in ((False, "normal"), (True, "mayhem")): r[f"zero_reserve_launch_share_{name}"] = z.loc[m, "zero_share"] if m in z.index else np.nan
    # window-wide trade facts
    a = con.execute(f"""SELECT count(*) n, avg((ix_name LIKE 'buy%')::int) buy_share, avg((trade_user = '{V.AGENT}')::int) agent_row_share, avg((fee_basis_points = 0)::int) fee0_share
        FROM read_parquet({trf!r}) WHERE block_time >= TIMESTAMPTZ '{W0}' AND block_time <= TIMESTAMPTZ '{W1}' AND (ix_name LIKE 'buy%' OR ix_name = 'sell')""").fetchall()[0]
    r["trade_rows_per_day"] = a[0] / ((pd.Timestamp(W1) - pd.Timestamp(W0)) / pd.Timedelta(days=1)); r["buy_share_of_rows"] = a[1]; r["agent_row_share"] = a[2]; r["fee_bps_0_row_share"] = a[3]
    ag = con.execute(f"""SELECT avg(has::int) FROM (SELECT c.mint, bool_or(t.trade_user = '{V.AGENT}') has FROM cre c JOIN read_parquet({trf!r}) t ON t.mint = c.mint AND t.block_time <= c.ct + INTERVAL 60 SECOND
        WHERE c.is_may GROUP BY 1)""").fetchall()[0][0]
    r["mayhem_launches_with_agent_trade_first60s"] = ag
    fee_tabs[lab] = con.execute(f"""SELECT fee_basis_points fee_bps, creator_fee_basis_points creator_bps, count(*) / sum(count(*)) OVER () share FROM read_parquet({trf!r})
        WHERE block_time >= TIMESTAMPTZ '{W0}' AND block_time <= TIMESTAMPTZ '{W1}' AND (ix_name LIKE 'buy%' OR ix_name = 'sell') GROUP BY 1, 2 ORDER BY 3 DESC LIMIT 8""").fetchdf()
    res[lab] = r; t.p(f"  launches {n:,}; mayhem {may:.1%}; graduates (6 h) normal {int(r.get('n_grad_normal', 0)):,} / mayhem {int(r.get('n_grad_mayhem', 0)):,}")
M = pd.DataFrame(res); rows = []
tol = {"launches_per_day": (0.35, 0), "trade_rows_per_day": (0.35, 0)}
for k in M.index:
    if k.startswith("n_grad"): continue
    vals = {c: (None if pd.isna(M.loc[k, c]) else float(M.loc[k, c])) for c in M.columns}
    tr, ta = tol.get(k, (0.25, 0.01 if (vals["SEP"] or 0) < 0.04 else 0)); j = V.judge(vals, tr, ta)
    rows.append(dict(metric=k, SEP=vals["SEP"], AUG=vals["AUG"], OCT=vals["OCT"], AUG_vs_SEP=j.get("AUG", ""), OCT_vs_SEP=j.get("OCT", "")))
T = pd.DataFrame(rows); t.p("\n" + "=" * 110 + "\nBASE-RATE TABLE (rule: stayed if within +-25% relative, +-0.01 absolute for rates < 4%, +-35% for volumes)\n" + "=" * 110); t.df(T, 40)
for lab in V.LABELS: t.p(f"\nfee regime, top (fee_bps, creator_fee_bps) combinations of trade rows in {lab}:"); t.df(fee_tabs[lab])
dr = T[(T.AUG_vs_SEP.str.startswith("DRIFTED")) | (T.OCT_vs_SEP.str.startswith("DRIFTED"))]
t.verdict("val01", f"{len(dr)} of {len(T)} base rates drifted", "; ".join(f"{r.metric} (AUG {r.AUG_vs_SEP or '-'}, OCT {r.OCT_vs_SEP or '-'})" for r in dr.itertuples()) or "none")
T.to_csv(f"{V.OUT}/val01_base_rates.csv", index=False); t.close()
