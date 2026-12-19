#!/usr/bin/env python3
"""
val08_mayhem_seed_cranks.py -- mechanical facts the log relies on: (a) is_mayhem_mode <=> tiny/mid pool seeds (TINY < 1 SOL, MID 1-80, NORMAL 80-90; graduate.sol_amount / 1e9, ~7% non-wSOL-quoted pools are mislabelled TINY by this rule and cannot be separated without swaps),
(b) mayhem graduations are triggered by two fixed crank addresses (9C4nRvhh..., Gygj9QQb...), and (c) the NORMAL-seed graduates: share graduating within 1 s of create (bundled buys; 68% in the log).
Rules: (a) stayed if mayhem graduates with a NORMAL (80-90 SOL) seed < 1% and NORMAL-seed graduates that are mayhem < 1%; (b) stayed if the two cranks trigger >= 90% of mayhem graduations; (c) stayed if within +-25% relative of SEP.
Graduates are those created inside the cohort window (6 h follow-up).  Output: out/validation/val08_mayhem_seed_cranks.txt
"""
import sys; sys.path.insert(0, "./validation_diag")
import val_common as V, pandas as pd, numpy as np
t = V.Tee("val08_mayhem_seed_cranks"); con = V.connect("4GB", 4); rows = []; trig = []
for lab in V.LABELS:
    W0, W1 = V.WINDOWS[lab]; CE = V.cohort_end(lab); crf = V.tfiles("create", lab); grf = V.tfiles("graduate", lab)
    for tb in ("cr", "g"): con.execute(f"DROP TABLE IF EXISTS {tb}")
    con.execute(f"CREATE TABLE cr AS SELECT mint, min(block_time) ct, bool_or(is_mayhem_mode) is_may FROM read_parquet({crf!r}) WHERE block_time >= TIMESTAMPTZ '{W0}' AND block_time <= TIMESTAMPTZ '{CE}' GROUP BY 1")
    con.execute(f"""CREATE TABLE g AS SELECT g.mint, c.is_may, c.ct, min(g.block_time) gt, any_value(g.triggered_by) trig, max(CAST(g.sol_amount AS DOUBLE)) / 1e9 seed FROM read_parquet({grf!r}) g JOIN cr c USING (mint)
        GROUP BY g.mint, c.is_may, c.ct HAVING min(g.block_time) <= c.ct + INTERVAL 6 HOUR""")
    x = con.execute("""SELECT is_may, CASE WHEN seed < 1 THEN 'TINY (<1)' WHEN seed < 80 THEN 'MID (1-80)' WHEN seed <= 90 THEN 'NORMAL (80-90)' ELSE 'OTHER (>90)' END cls, count(*) n FROM g GROUP BY 1, 2""").fetchdf(); x["window"] = lab; rows.append(x)
    tg = con.execute("""SELECT is_may, substr(trig, 1, 8) crank, count(*) n, count(*) * 1.0 / sum(count(*)) OVER (PARTITION BY is_may) share FROM g GROUP BY 1, 2 QUALIFY row_number() OVER (PARTITION BY is_may ORDER BY count(*) DESC) <= 3 ORDER BY 1, 3 DESC""").fetchdf(); tg["window"] = lab; trig.append(tg)
    i = con.execute("SELECT avg((gt - ct <= INTERVAL 1 SECOND)::int) FROM g WHERE NOT is_may AND seed >= 80 AND seed <= 90").fetchall()[0][0]; rows[-1].attrs["instant"] = i
X = pd.concat(rows); T = pd.concat(trig)
t.p("graduates (within 6 h of creation) by seed class and mayhem flag:"); t.df(X.pivot_table(index=["window", "is_may"], columns="cls", values="n", fill_value=0).reset_index())
t.p("\ntop trigger (crank) addresses of graduations by mayhem flag:"); t.df(T[["window", "is_may", "crank", "n", "share"]])
res = []
for lab in V.LABELS:
    x = X[X.window == lab]; m = x[x.is_may]; nrm = x[x.cls == "NORMAL (80-90)"]
    a1 = m[m.cls == "NORMAL (80-90)"].n.sum() / max(m.n.sum(), 1); a2 = nrm[nrm.is_may].n.sum() / max(nrm.n.sum(), 1)
    tm = T[(T.window == lab) & T.is_may].share.head(2).sum(); inst = [r.attrs.get("instant") for r in rows if r.window.iloc[0] == lab][0]
    res.append(f"{lab}: mayhem graduates with NORMAL seed {a1:.2%}; NORMAL-seed graduates that are mayhem {a2:.2%} ({'stayed' if a1 < 0.01 and a2 < 0.01 else 'DRIFTED'}); top-2 cranks trigger {tm:.0%} of mayhem graduations ({'stayed' if tm >= 0.9 else 'DRIFTED'}); NORMAL-seed non-mayhem graduates within 1 s of create {inst:.1%}")
for r in res: t.p("  " + r)
t.verdict("val08", "see lines", "; ".join(res)); X.to_csv(f"{V.OUT}/val08_seed_classes.csv", index=False); T.to_csv(f"{V.OUT}/val08_cranks.csv", index=False); t.close()
