#!/usr/bin/env python3
"""c1b_census.py -- Round 5, Part 1, step 1B (extended_validation.txt 5.2): RPC census of pump.fun program transactions in stratified 30-minute windows.
Modes:  --draw   (writes out/coverage/census_windows.csv, seed 20261208; NO RPC)
        --probe  (1 window, <= 3 pages: latency and seconds-per-page; results cached)
        --run    (all windows; per-window truth files out/coverage/census/truth_<wid>.csv; resumable)
Truth set T = signatures returned by getSignaturesForAddress(PUMP, before=anchor) with t0 <= blockTime < t1 (err kept; err == null used for recall).  Corpus set C = distinct signatures with block_time in [t0, t1) in trade U create U graduate.
Public RPC only (rpc_lib: <= 3.5 req/s, cached, generic User-Agent); only public signatures / addresses are sent."""
import sys, glob, os, time, calendar, argparse
sys.path.insert(0, "./todo_diag")
import numpy as np, pandas as pd, duckdb
PROJ = "."; OUT = f"{PROJ}/out/coverage"; os.makedirs(f"{OUT}/census", exist_ok=True)
ROOT1 = glob.glob(f"{PROJ}/hf_cache/datasets--Slinky21--Pumpfun_v2_dataset/snapshots/*/p01_2026-08_to_2026-11")[0]
PUMP = "6EF8rrecthR5Dkzon8Nwu78hRvfCKubJ14M5uBEwF6P"; DDS = ["2026-08_d01-12", "2026-08_d13-24", "2026-08_d25-end", "2026-09_d01-12", "2026-09_d13-24", "2026-09_d25-end", "2026-10_d01-12"]
WIN = 30 * 60; MARGIN = 2 * 3600; SEED = 20261208; MAX_PAGES = 250
ap = argparse.ArgumentParser(); ap.add_argument("--draw", action="store_true"); ap.add_argument("--probe", action="store_true"); ap.add_argument("--run", action="store_true"); a = ap.parse_args()
LOG = open(f"{OUT}/c1b_census.txt", "a")
def P(*x):
    s = " ".join(str(v) for v in x); print(s, flush=True); LOG.write(s + "\n"); LOG.flush()
def epoch(ts): return int(pd.Timestamp(ts).timestamp())
def intervals():
    m = pd.read_csv(f"{PROJ}/out/improvements/coverage_manifest.csv", parse_dates=["tmin", "tmax"]); m = m[m.table == "trade"]
    dd_of = {}
    for dd in DDS:
        for f in glob.glob(f"{ROOT1}/{dd}/trade/*.parquet"): dd_of[os.path.basename(f)] = dd
    m["dd"] = m.file.map(dd_of)
    # union of covered time for trade -> holes > 30 min
    s = m.sort_values("tmin"); cur = None; holes = []
    for x, y in zip(s.tmin, s.tmax):
        if cur is None: cur = [x, y]
        elif x <= cur[1]: cur[1] = max(cur[1], y)
        else: holes.append((epoch(cur[1]), epoch(x))); cur = [x, y]
    ends = (epoch(s.tmin.min()), epoch(s.tmax.max()))
    rng = {dd: (epoch(g.tmin.min()), epoch(g.tmax.max())) for dd, g in m.groupby("dd")}
    return holes, ends, rng
def draw():
    holes, ends, rng = intervals(); gen = np.random.default_rng(SEED); rows = []
    forbid = [(h0 - MARGIN - WIN, h1 + MARGIN) for h0, h1 in holes] + [(ends[0] - 10**9, ends[0] + MARGIN), (ends[1] - MARGIN - WIN, ends[1] + 10**9)]
    for dd in DDS:
        lo, hi = rng[dd]
        for si, h0 in enumerate((0, 6, 12, 18)):
            for _ in range(10000):
                t = int(gen.integers(lo, hi - WIN)); hod = (t % 86400) / 3600.0
                if not (h0 <= hod and hod + WIN / 3600.0 <= h0 + 6): continue
                if any(f0 <= t < f1 for f0, f1 in forbid): continue
                rows.append({"wid": f"{dd[:7]}_{dd[8:]}_h{h0:02d}", "dd": dd, "stratum": f"{h0:02d}-{h0+6:02d}", "t0": t, "t1": t + WIN, "t0_utc": time.strftime("%Y-%m-%d %H:%M:%S", time.gmtime(t))}); break
            else: P(f"WARNING: no valid window for {dd} stratum {h0}")
    df = pd.DataFrame(rows); df.to_csv(f"{OUT}/census_windows.csv", index=False); return df
if a.draw:
    df = draw(); P(f"# c1b draw {time.strftime('%Y-%m-%d %H:%M:%S UTC', time.gmtime())}: {len(df)} windows, seed {SEED}, window {WIN}s, margin {MARGIN}s from holes (>30 min) and corpus ends"); P(df.to_string(index=False)); sys.exit()
import rpc_lib as R
con = duckdb.connect(); con.execute(f"SET TimeZone='UTC'; SET memory_limit='3GB'; SET threads=3; SET preserve_insertion_order=false; SET temp_directory='{PROJ}/duckdb_tmp'")
W = pd.read_csv(f"{OUT}/census_windows.csv")
def anchor(dd, t1):
    fs = sorted(glob.glob(f"{ROOT1}/{dd}/trade/*.parquet"))
    r = con.execute(f"""SELECT signature, epoch(block_time) FROM read_parquet({fs!r}) WHERE block_time >= to_timestamp({t1}) AND block_time < to_timestamp({t1 + 900})
                        ORDER BY block_time, slot, tx_index LIMIT 1""").fetchone()
    if r is None: r = con.execute(f"""SELECT signature, epoch(block_time) FROM read_parquet({fs!r}) WHERE block_time >= to_timestamp({t1}) ORDER BY block_time, slot, tx_index LIMIT 1""").fetchone()
    return r
def fetch(w, max_pages):
    sig, bt = anchor(w.dd, w.t1); before = sig; rows = []; pages = 0; reached = False; err = None; t_a = time.time()
    while pages < max_pages:
        r = R.rpc("getSignaturesForAddress", [PUMP, {"limit": 1000, "before": before, "commitment": "finalized"}]); pages += 1
        if "error" in r: err = r["error"]; break
        res = r.get("result") or []; rows += res
        if len(res) < 1000: reached = True; break
        before = res[-1]["signature"]
        if (res[-1].get("blockTime") or 0) < w.t0: reached = True; break
    return dict(anchor_sig=sig, anchor_bt=bt, rows=rows, pages=pages, reached=reached, error=err, secs=time.time() - t_a)
if a.probe:
    w = W.iloc[0]; P(f"# probe {time.strftime('%Y-%m-%d %H:%M:%S UTC', time.gmtime())} window {w.wid} {w.t0_utc}"); r = fetch(w, 3)
    d = pd.DataFrame(r["rows"]); P(f"anchor block_time {r['anchor_bt']}; pages {r['pages']}; rows {len(d)}; error {r['error']}; seconds {r['secs']:.1f}; requests sent {R.N_SENT[0]}, cached {R.N_CACHED[0]}")
    if len(d): P(f"first row blockTime {d.blockTime.iloc[0]}, last {d.blockTime.iloc[-1]}; seconds per 1000-signature page ~ {(d.blockTime.iloc[0]-d.blockTime.iloc[-1])/max(r['pages'],1):.1f}; err != null share {d.err.notna().mean():.3f}")
    sys.exit()
if a.run:
    P(f"# c1b run {time.strftime('%Y-%m-%d %H:%M:%S UTC', time.gmtime())}; {len(W)} windows")
    for _, w in W.iterrows():
        cp = f"{OUT}/census/truth_{w.wid}.csv"
        if os.path.exists(cp): continue
        r = fetch(w, MAX_PAGES); d = pd.DataFrame(r["rows"])
        if r["error"] or not len(d): P(f"  {w.wid}: ERROR {r['error']} rows {len(d)} pages {r['pages']} -- not written, will be retried"); continue
        t_eff = max(int(w.t0), int(d.blockTime.min())) if not r["reached"] else int(w.t0)
        d = d[(d.blockTime >= t_eff) & (d.blockTime < w.t1)].drop_duplicates("signature"); d["wid"] = w.wid; d["t0_eff"] = t_eff
        d[["wid", "signature", "slot", "blockTime", "err", "t0_eff"]].assign(err=d.err.notna()).to_csv(cp, index=False)
        P(f"  {w.wid}: truth {len(d):,} signatures in [{t_eff}, {w.t1}) ({'complete' if r['reached'] else 'TRUNCATED at page cap'}), failed {100*d.err.notna().mean():.1f}%, pages {r['pages']}, {r['secs']:.0f}s, sent {R.N_SENT[0]} cached {R.N_CACHED[0]}")
    P("run finished")
