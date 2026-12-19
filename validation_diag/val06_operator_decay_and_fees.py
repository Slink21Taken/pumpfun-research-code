#!/usr/bin/env python3
"""
val06_operator_decay_and_fees.py -- two simple checks.
(A) #30 operator shelf life: success by the creator's launch-count bucket inside a window (within-window index k, creators identified by the create row's creator; mayhem and normal separate).  Success = graduates within 6 h; also the instant (<= 60 s) share.
    Sep reference (log): graduation 4.60% for a creator's launches 1-5 vs 0.26% beyond 20 (global index, different window) and 'no further decay after launch 20'.
    Pre-declared rules: 'stayed' if (i) grad6 for k > 20 is < 50% of grad6 for k <= 5 (decay present) and (ii) grad6 for k > 100 is within a factor 2 of k in 21-100 (no further decay).
(B) C6 fee mechanics: constant-product invariance rho = (SOL implied by the curve move) / sol_amount on fee-charging non-agent BUY rows (closed form from the row alone: pre_vtok = vtok + token_amount; pre_vsol = vsol * vtok / pre_vtok); rho = 1 <=> sol_amount is the curve amount (fees paid on top).  Rule: share of rows with |rho - 1| < 0.001 >= 99%.
Output: out/validation/val06_operator_decay_and_fees.txt
"""
import sys; sys.path.insert(0, "./validation_diag")
import val_common as V, pandas as pd, numpy as np
t = V.Tee("val06_operator_decay_and_fees"); con = V.connect("6GB", 6); rowsA = []; rowsB = []
for lab in V.LABELS:
    W0, W1 = V.WINDOWS[lab]; CE = V.cohort_end(lab); crf = V.tfiles("create", lab); grf = V.tfiles("graduate", lab); trf = V.win_files(con, "trade", lab)
    for tb in ("cr", "gr", "o"): con.execute(f"DROP TABLE IF EXISTS {tb}")
    con.execute(f"""CREATE TABLE cr AS SELECT mint, any_value(creator) creator, min(block_time) ct, bool_or(is_mayhem_mode) is_may FROM read_parquet({crf!r}) WHERE block_time >= TIMESTAMPTZ '{W0}' AND block_time <= TIMESTAMPTZ '{W1}' GROUP BY 1""")
    con.execute(f"CREATE TABLE gr AS SELECT mint, min(block_time) gt FROM read_parquet({grf!r}) GROUP BY 1")
    con.execute(f"""CREATE TABLE o AS SELECT c.mint, c.is_may, c.k, c.ct, (g.gt IS NOT NULL AND g.gt - c.ct <= INTERVAL 6 HOUR)::INT grad6, (g.gt IS NOT NULL AND g.gt - c.ct <= INTERVAL 60 SECOND)::INT instant
        FROM (SELECT *, row_number() OVER (PARTITION BY creator ORDER BY ct) k FROM cr) c LEFT JOIN gr g USING (mint) WHERE c.ct <= TIMESTAMPTZ '{CE}'""")
    d = con.execute("""SELECT is_may, CASE WHEN k <= 5 THEN '1-5' WHEN k <= 20 THEN '6-20' WHEN k <= 100 THEN '21-100' ELSE '>100' END bucket, count(*) n, avg(grad6) grad6, avg(instant) instant FROM o GROUP BY 1, 2""").fetchdf()
    d["window"] = lab; rowsA.append(d)
    # (B) fee mechanics on a 1-day sample of the window (first day), fee-charging non-agent buys
    f = con.execute(f"""SELECT count(*) n, avg((abs(rho - 1) < 0.001)::int) share_rho_1, median(rho) med_rho, quantile_cont(rho, 0.01) p01, quantile_cont(rho, 0.99) p99 FROM (
        SELECT (CAST(virtual_sol_reserves AS DOUBLE) - CAST(virtual_sol_reserves AS DOUBLE) * CAST(virtual_token_reserves AS DOUBLE) / (CAST(virtual_token_reserves AS DOUBLE) + CAST(token_amount AS DOUBLE))) / CAST(sol_amount AS DOUBLE) rho
        FROM read_parquet({trf!r}) WHERE block_time >= TIMESTAMPTZ '{W0}' AND block_time < TIMESTAMPTZ '{W0}' + INTERVAL 1 DAY AND ix_name LIKE 'buy%' AND fee_basis_points > 0 AND sol_amount > 0 AND virtual_sol_reserves > 0 AND virtual_token_reserves > 0 AND token_amount > 0)""").fetchdf()
    f["window"] = lab; rowsB.append(f)
A = pd.concat(rowsA); B = pd.concat(rowsB)
t.p("\n" + "=" * 100 + "\n(A) success by creator launch-index bucket (within-window index)\n" + "=" * 100)
P = A.pivot_table(index=["window", "is_may"], columns="bucket", values="grad6")[["1-5", "6-20", "21-100", ">100"]]; N = A.pivot_table(index=["window", "is_may"], columns="bucket", values="n")[["1-5", "6-20", "21-100", ">100"]]
t.p("graduation within 6 h:"); t.df(P.reset_index()); t.p("launches:"); t.df(N.reset_index())
I = A.pivot_table(index=["window", "is_may"], columns="bucket", values="instant")[["1-5", "6-20", "21-100", ">100"]]; t.p("instant (<= 60 s) share:"); t.df(I.reset_index())
res = []
for lab in V.LABELS:
    for m in (False, True):
        p = P.loc[(lab, m)]; ok1 = (((p["21-100"] * N.loc[(lab, m), "21-100"] + p[">100"] * N.loc[(lab, m), ">100"]) / (N.loc[(lab, m), "21-100"] + N.loc[(lab, m), ">100"])) < 0.5 * p["1-5"]) if p["1-5"] > 0 else False
        ok2 = (0.5 <= (p[">100"] / p["21-100"]) <= 2) if p["21-100"] > 0 else False
        res.append(f"{lab} {'mayhem' if m else 'normal'}: grad6 1-5 {p['1-5']:.2%}, 6-20 {p['6-20']:.2%}, 21-100 {p['21-100']:.2%}, >100 {p['>100']:.2%} -> decay after 5: {'yes' if ok1 else 'NO'}, flat beyond 20: {'yes' if ok2 else 'NO'}")
for r in res: t.p("  " + r)
t.p("\n" + "=" * 100 + "\n(B) constant-product invariance on fee-charging non-agent... buy rows (first day of each window)\n" + "=" * 100); t.df(B)
t.verdict("val06A", "see lines", "; ".join(res)); t.verdict("val06B", "k-invariance " + ("STAYED" if (B.share_rho_1 >= 0.99).all() else "DRIFTED"), "share |rho-1|<0.001 SEP/AUG/OCT = " + "/".join(f"{x:.4f}" for x in B.share_rho_1))
A.to_csv(f"{V.OUT}/val06_operator_decay.csv", index=False); B.to_csv(f"{V.OUT}/val06_fees.csv", index=False); t.close()
