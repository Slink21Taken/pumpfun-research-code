#!/usr/bin/env python3
"""c1c_recall.py -- Round 5, Part 1, step 1B/1C analysis (extended_validation.txt 5.2-5.3 as amended by A1): compare the slot-sampled on-chain truth with the corpus.
Truth per slot: successful (err == null) transactions whose accountKeys contain the pump program.  Corpus per slot: DISTINCT signatures with that slot in trade U create U graduate (same date_dir).
Outputs (out/coverage/): census_by_window.csv, census_by_stratum.csv, census_missing.csv (every truth signature absent from the corpus), census_recall_report.txt.
Statistics: recall = sum(hits) / sum(truth); 95% CI by a two-stage bootstrap (2,000 resamples of windows, then of the OK slots inside each chosen window; seed 20261208).
Reading rules declared in the frozen plan: recall >= 99% robust, 95-99% sensitivity, < 95% limited (applied per stratum in step 1D, not here).  Nothing is dropped silently: skipped slots / errors are counted per window."""
import glob, os, time
import numpy as np, pandas as pd, duckdb
PROJ = "."; OUT = f"{PROJ}/out/coverage"
ROOT1 = glob.glob(f"{PROJ}/hf_cache/datasets--Slinky21--Pumpfun_v2_dataset/snapshots/*/p01_2026-08_to_2026-11")[0]
LOG = open(f"{OUT}/census_recall_report.txt", "w")
def P(*a):
    s = " ".join(str(x) for x in a); print(s, flush=True); LOG.write(s + "\n"); LOG.flush()
W = pd.read_csv(f"{OUT}/census_windows.csv"); S = pd.read_csv(f"{OUT}/census_slots.csv")
con = duckdb.connect(); con.execute(f"SET TimeZone='UTC'; SET memory_limit='3GB'; SET threads=3; SET preserve_insertion_order=false; SET temp_directory='{PROJ}/duckdb_tmp'")
P(f"# c1c_recall {time.strftime('%Y-%m-%d %H:%M:%S UTC', time.gmtime())}")
sl_all, miss_all, win_rows, slot_rows = [], [], [], []
for _, w in W.iterrows():
    f1, f2 = f"{OUT}/census/slots_{w.wid}.csv", f"{OUT}/census/truth_{w.wid}.csv"
    if not (os.path.exists(f1) and os.path.exists(f2)): P(f"MISSING census files for {w.wid} -- window not scored"); continue
    sl = pd.read_csv(f1); tr = pd.read_csv(f2); ok = sl[sl.status == "ok"]
    t_ok = tr[~tr.failed]; t_fail = tr[tr.failed]
    slots = ok.slot.tolist()
    con.execute("SELECT 1").fetchall(); con.register("sl_df", pd.DataFrame({"slot": slots})); con.execute("SELECT 1").fetchall()
    fs = {t: sorted(glob.glob(f"{ROOT1}/{w.dd}/{t}/*.parquet")) for t in ("trade", "create", "graduate")}
    lo, hi = min(slots), max(slots)
    c = con.execute(f"""SELECT DISTINCT signature, slot FROM (
          SELECT signature, slot FROM read_parquet({fs['trade']!r}) WHERE slot BETWEEN {lo} AND {hi}
          UNION ALL SELECT signature, slot FROM read_parquet({fs['create']!r}) WHERE slot BETWEEN {lo} AND {hi}
          UNION ALL SELECT signature, slot FROM read_parquet({fs['graduate']!r}) WHERE slot BETWEEN {lo} AND {hi}) WHERE slot IN (SELECT slot FROM sl_df)""").df()
    con.unregister("sl_df")
    cs = set(c.signature); ts_ok = set(t_ok.signature); ts_fail = set(t_fail.signature)
    hits = ts_ok & cs; miss = t_ok[~t_ok.signature.isin(cs)]
    win_rows.append({"wid": w.wid, "dd": w.dd, "stratum": w.stratum, "slots_drawn": len(sl), "slots_ok": len(ok), "slots_skipped": int((sl.status != "ok").sum()), "truth_ok": len(ts_ok), "truth_failed": len(ts_fail),
                     "corpus_sigs": len(cs), "hits": len(hits), "missing": len(miss), "recall": len(hits) / max(len(ts_ok), 1), "corpus_failed_on_chain": len(cs & ts_fail), "corpus_not_in_truth": len(cs - ts_ok - ts_fail)})
    for s in slots:
        a = int((t_ok.slot == s).sum()); b = int(t_ok[t_ok.slot == s].signature.isin(cs).sum()); n_tx = int(ok[ok.slot == s].n_txs.iloc[0]) if len(ok[ok.slot == s]) else 0
        slot_rows.append({"wid": w.wid, "dd": w.dd, "stratum": w.stratum, "slot": s, "truth": a, "hits": b, "n_txs": n_tx})
    if len(miss): miss_all.append(miss.assign(dd=w.dd, stratum=w.stratum))
win = pd.DataFrame(win_rows); win.to_csv(f"{OUT}/census_by_window.csv", index=False); sl = pd.DataFrame(slot_rows)
miss = pd.concat(miss_all, ignore_index=True) if miss_all else pd.DataFrame(columns=["wid", "slot", "signature", "failed", "dd", "stratum"]); miss.to_csv(f"{OUT}/census_missing.csv", index=False)
P(f"windows scored {len(win)} of {len(W)}; slots drawn {win.slots_drawn.sum()}, OK {win.slots_ok.sum()}, skipped/error {win.slots_skipped.sum()}")
P(f"TRUTH: successful pump transactions {win.truth_ok.sum():,}; failed {win.truth_failed.sum():,} ({100*win.truth_failed.sum()/(win.truth_ok.sum()+win.truth_failed.sum()):.1f}% of pump-touching)")
P(f"CORPUS in the same slots: {win.corpus_sigs.sum():,} signatures; of which successful on chain {win.hits.sum():,}, FAILED on chain {win.corpus_failed_on_chain.sum():,}, not touching pump in the block {win.corpus_not_in_truth.sum():,}")
rng = np.random.default_rng(20261208)
def boot(frame, key=None, B=2000):
    """two-stage bootstrap: windows, then OK slots inside; returns (point, lo, hi)"""
    g = {w: d[["truth", "hits"]].to_numpy() for w, d in frame.groupby("wid")}; ws = list(g)
    if sum(len(v) for v in g.values()) == 0: return (np.nan,) * 3
    pt = frame.hits.sum() / max(frame.truth.sum(), 1); out = []
    for _ in range(B):
        t = h = 0
        for w in rng.choice(ws, size=len(ws), replace=True):
            a = g[w]; idx = rng.integers(0, len(a), len(a)); t += a[idx, 0].sum(); h += a[idx, 1].sum()
        out.append(h / t if t else np.nan)
    return pt, np.nanpercentile(out, 2.5), np.nanpercentile(out, 97.5)
pt, lo, hi = boot(sl)
P(f"\nPOOLED RECALL of the corpus event tables vs chain (successful pump transactions, slot census): {100*pt:.3f}%  95% CI [{100*lo:.3f}, {100*hi:.3f}]   ({sl.hits.sum():,} of {sl.truth.sum():,}; missing {sl.truth.sum()-sl.hits.sum():,})")
rows = []
for name, col in (("date_dir", "dd"), ("hour-of-day stratum (UTC)", "stratum")):
    P(f"\nBY {name.upper()}:")
    for k, d in sl.groupby(col):
        pt_, lo_, hi_ = boot(d, B=1000); rows.append({"by": col, "key": k, "truth": int(d.truth.sum()), "hits": int(d.hits.sum()), "recall": pt_, "lo": lo_, "hi": hi_})
        P(f"  {k:18s} truth {int(d.truth.sum()):6,}  hits {int(d.hits.sum()):6,}  recall {100*pt_:.3f}%  [{100*lo_:.3f}, {100*hi_:.3f}]")
sl["tier"] = pd.qcut(sl.n_txs.rank(method="first"), 3, labels=["low", "mid", "high"])
P("\nBY CONGESTION TERCILE (all transactions in the block):")
for k, d in sl.groupby("tier", observed=True):
    pt_, lo_, hi_ = boot(d, B=1000); rows.append({"by": "congestion", "key": str(k), "truth": int(d.truth.sum()), "hits": int(d.hits.sum()), "recall": pt_, "lo": lo_, "hi": hi_})
    P(f"  {k:18s} (n_txs {int(d.n_txs.min())}-{int(d.n_txs.max())}) truth {int(d.truth.sum()):6,}  hits {int(d.hits.sum()):6,}  recall {100*pt_:.3f}%  [{100*lo_:.3f}, {100*hi_:.3f}]")
pd.DataFrame(rows).to_csv(f"{OUT}/census_by_stratum.csv", index=False)
P("\nPER WINDOW (cell = date_dir x hour stratum):"); P(win[["wid", "slots_ok", "slots_skipped", "truth_ok", "truth_failed", "corpus_sigs", "hits", "missing", "recall", "corpus_failed_on_chain"]].to_string(index=False, float_format=lambda x: f"{x:.4f}"))
P(f"\nWINDOWS with recall < 0.99: {(win.recall < 0.99).sum()}; < 0.95: {(win.recall < 0.95).sum()}; MISSING successful transactions listed in census_missing.csv: {len(miss):,}")
LOG.close()
