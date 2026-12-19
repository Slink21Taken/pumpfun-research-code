#!/usr/bin/env python3
"""pred1_gate_spread.py -- DEVIATION D1 diagnostic: the literal 6-decimal reproduction gate failed (differences ~1.4e-6 in mean win flags; identical row/wallet counts).
Hypothesis: DuckDB window functions (lag() over ties in (block_time, slot, tx_index->0)) are not deterministic across runs, so ~20 of 12.7M win flags flip between any two runs.
Test: score AUG twice more with the same code and compare run-to-run spread against the stored-vs-new difference."""
import sys; sys.path.insert(0, "./todo_diag")
import pred1_run as P, duckdb
t = P.Tee("pred1_gate_spread"); con = P.connect(); W0, W1 = P.WINDOWS["AUG"]; trf = P.overlapping("trade", W0, W1); crf = P.create_files_for(trf); C = P.CACHE
runs = {"run1": f"{C}/scored_AUG_regate_run1.parquet", "stored": f"{P.OLD}/scored_AUG.parquet"}
for k in (2, 3):
    p = f"{C}/scored_AUG_regate_run{k}.parquet"; P.score_window(con, "AUG", trf, crf, W0, W1, p); runs[f"run{k}"] = p
def agg(p):
    return con.execute(f"SELECT avg(win_mid) wm, avg(win_pre) wp, avg(win_post) wq, avg(win_mid) FILTER (dir='buy') wm_buy, avg(win_mid) FILTER (dir='sell') wm_sell, count(win_mid) nm FROM read_parquet('{p}')").fetchdf().iloc[0]
A = {k: agg(p) for k, p in runs.items()}
import itertools
t.p("pairwise max |difference| over {wm, wp, wq, wm_buy, wm_sell} (and difference in count of MID-scored rows):")
for a, b in itertools.combinations(runs, 2):
    d = max(abs(A[a][c] - A[b][c]) for c in ("wm", "wp", "wq", "wm_buy", "wm_sell")); t.p(f"  {a:7s} vs {b:7s}: {d:.2e}   (nm diff {int(A[a]['nm'] - A[b]['nm'])})")
# row-level: how many (wallet, mint, bt, dir) win_mid flags differ between run1 and run2 / stored?
for a, b in (("run1", "run2"), ("run1", "stored"), ("run2", "run3")):
    n = con.execute(f"""SELECT count(*) FROM (SELECT trade_user, mint, bt, dir, win_mid FROM read_parquet('{runs[a]}')) x JOIN (SELECT trade_user, mint, bt, dir, win_mid FROM read_parquet('{runs[b]}')) y
        USING (trade_user, mint, bt, dir) WHERE x.win_mid IS DISTINCT FROM y.win_mid""").fetchall()[0][0]
    t.p(f"  rows (joined on wallet, mint, time, dir) whose MID win flag differs, {a} vs {b}: {n:,}  (joined rows may multiply on exact duplicates of the key)")
t.close()
