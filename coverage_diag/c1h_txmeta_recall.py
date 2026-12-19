#!/usr/bin/env python3
"""c1h_txmeta_recall.py -- Round 5, step 1D input (declared in extended_validation.txt section 12 on 2026-12-09 BEFORE it was run).
QUESTION: what share of the on-chain truth (census slots) is present in the TXMETA table?  Step 1D must give claims that rest on txmeta a coverage status; the internal consistency of step 1A
(txmeta row -> event row) measures the event tables GIVEN txmeta, not txmeta's own recall.  The census truth (getBlock, successful and failed pump-account-touching transactions) measures it directly.
METHOD: census windows whose time range lies inside the local txmeta files (ranges: out/suite/txmeta_ranges.json); for each window, X = txmeta signatures in the window's sampled slots (filter slot IN the slots);
  recall_txmeta_succ = |T_succ n X| / |T_succ|;  same for failed truth (does txmeta keep failed transactions?), for the corpus hits (event rows) and for the corpus misses; per window and pooled; windows with whole-slot
  event loss (c1f) reported separately.  CI for the pooled successful recall: bootstrap over windows (2,000, seed 20261208).
Read-only, local; DuckDB 3 GB / 3 threads.  Output: out/coverage/c1h_txmeta_recall.txt, c1h_by_window.csv."""
import glob, json
import numpy as np, pandas as pd, duckdb
PROJ = "."; OUT = f"{PROJ}/out/coverage"; SEED = 20261208
LOG = open(f"{OUT}/c1h_txmeta_recall.txt", "w")
def P(*a):
    s = " ".join(str(x) for x in a); print(s, flush=True); LOG.write(s + "\n"); LOG.flush()
con = duckdb.connect(); con.execute(f"SET TimeZone='UTC'; SET memory_limit='3GB'; SET threads=3; SET temp_directory='{PROJ}/duckdb_tmp'")
rng_ = {f: (pd.Timestamp(a), pd.Timestamp(b)) for f, (a, b) in json.load(open(f"{PROJ}/out/suite/txmeta_ranges.json")).items()}
W = pd.read_csv(f"{OUT}/c1f_by_window.csv"); miss = set(pd.read_csv(f"{OUT}/census_missing.csv").signature)
P(f"# c1h_txmeta_recall {pd.Timestamp.now(tz='UTC'):%Y-%m-%d %H:%M:%S} UTC: txmeta files {len(rng_)}; census windows {len(W)}")
rows = []
for w in W.itertuples():
    sl = pd.read_csv(f"{OUT}/census/slots_{w.wid}.csv"); sl = sl[sl.status == "ok"]; t0 = pd.to_datetime(sl.blockTime.min(), unit="s", utc=True); t1 = pd.to_datetime(sl.blockTime.max(), unit="s", utc=True)
    fs = [f for f, (a, b) in rng_.items() if a <= t0 and b >= t1]
    part = [f for f, (a, b) in rng_.items() if b >= t0 and a <= t1]
    if not part: continue
    tr = pd.read_csv(f"{OUT}/census/truth_{w.wid}.csv").drop_duplicates("signature")
    con.execute("SELECT 1").fetchall(); con.register("sl", sl[["slot"]])
    lst = ",".join(f"'{f}'" for f in part)
    X = set(con.execute(f"SELECT DISTINCT signature FROM read_parquet([{lst}]) WHERE slot IN (SELECT slot FROM sl)").df().signature); con.unregister("sl")
    succ = tr[~tr.failed]; fail = tr[tr.failed]; hits = succ[~succ.signature.isin(miss)]; ms = succ[succ.signature.isin(miss)]
    rows.append({"wid": w.wid, "dd": w.dd, "stratum": w.stratum, "txmeta_files": len(part), "fully_inside_one_file": len(fs) > 0, "whole_slot_losses": w.whole_slot_losses,
                 "succ": len(succ), "succ_in_tx": int(succ.signature.isin(X).sum()), "failed": len(fail), "failed_in_tx": int(fail.signature.isin(X).sum()),
                 "hits": len(hits), "hits_in_tx": int(hits.signature.isin(X).sum()), "misses": len(ms), "misses_in_tx": int(ms.signature.isin(X).sum()), "tx_sigs_in_slots": len(X),
                 "tx_not_in_truth": len(X - set(tr.signature))})
R = pd.DataFrame(rows)
for a in ("succ", "failed", "hits", "misses"): R[f"r_{a}"] = R[f"{a}_in_tx"] / R[a].replace(0, np.nan)
R.to_csv(f"{OUT}/c1h_by_window.csv", index=False)
with pd.option_context("display.width", 250, "display.max_rows", 50): P(R.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
def pooled(sub, lab):
    r = sub.succ_in_tx.sum() / sub.succ.sum(); rng = np.random.default_rng(SEED); bs = []
    for _ in range(2000):
        s = sub.iloc[rng.integers(0, len(sub), len(sub))]; bs.append(s.succ_in_tx.sum() / s.succ.sum())
    lo, hi = np.percentile(bs, [2.5, 97.5])
    P(f"{lab:40s} windows {len(sub):2d}: successful truth in txmeta {sub.succ_in_tx.sum():,} of {sub.succ.sum():,} = {100*r:.3f}% [{100*lo:.3f}, {100*hi:.3f}];  failed in txmeta {sub.failed_in_tx.sum():,} of {sub.failed.sum():,} "
      f"({100*sub.failed_in_tx.sum()/max(sub.failed.sum(),1):.2f}%);  corpus hits in txmeta {100*sub.hits_in_tx.sum()/sub.hits.sum():.3f}%;  corpus misses in txmeta {100*sub.misses_in_tx.sum()/max(sub.misses.sum(),1):.2f}%;  txmeta sigs not in truth {sub.tx_not_in_truth.sum():,}")
P("\nPOOLED (95% CI bootstrap over windows):")
pooled(R, "all windows with txmeta")
pooled(R[R.whole_slot_losses == 0], "excluding windows with whole-slot loss")
for dd, g in R.groupby("dd"): pooled(g, f"  {dd}")
P("\nREADING: 'corpus misses in txmeta' > 0 means txmeta holds a successful pump-touching transaction that the event tables lack (event-decoder loss or a non-event transaction); 'failed in txmeta' shows whether txmeta keeps failed transactions.")
LOG.close()
