#!/usr/bin/env python3
"""c1b_slots.py -- (D39: maxSupportedTransactionVersion 0 -> 1 after window 17 stalled; see extended_validation.txt section 14) Round 5, Part 1, step 1B as AMENDED (extended_validation.txt section 11, A1): slot-sampled RPC census.
Modes: --draw (40 slots per census window, seed 20261208; NO RPC) | --run (getBlock per slot; compact per-window files; resumable).  Public RPC only, <= 2.9 req/s, 3 worker threads, generic User-Agent.
Nothing but public slot numbers is sent.  Full block responses are not stored (6-8 MB each)."""
import sys, glob, os, time, json, argparse, threading, urllib.request, urllib.error, queue
import numpy as np, pandas as pd, duckdb
PROJ = "."; OUT = f"{PROJ}/out/coverage"; os.makedirs(f"{OUT}/census", exist_ok=True)
ROOT1 = glob.glob(f"{PROJ}/hf_cache/datasets--Slinky21--Pumpfun_v2_dataset/snapshots/*/p01_2026-08_to_2026-11")[0]
PUMP = "6EF8rrecthR5Dkzon8Nwu78hRvfCKubJ14M5uBEwF6P"; URL = "https://api.mainnet-beta.solana.com"; SPACING = 0.35; NSLOT = 40; SEED = 20261208
ap = argparse.ArgumentParser(); ap.add_argument("--draw", action="store_true"); ap.add_argument("--run", action="store_true"); a = ap.parse_args()
LOG = open(f"{OUT}/c1b_census.txt", "a")
def P(*x):
    s = " ".join(str(v) for v in x); print(s, flush=True); LOG.write(s + "\n"); LOG.flush()
W = pd.read_csv(f"{OUT}/census_windows.csv")
if a.draw:
    con = duckdb.connect(); con.execute(f"SET TimeZone='UTC'; SET memory_limit='3GB'; SET threads=3"); gen = np.random.default_rng(SEED); rows = []
    for _, w in W.iterrows():
        fs = sorted(glob.glob(f"{ROOT1}/{w.dd}/trade/*.parquet"))
        lo, hi = con.execute(f"SELECT min(slot), max(slot) FROM read_parquet({fs!r}) WHERE block_time >= to_timestamp({w.t0}) AND block_time < to_timestamp({w.t1})").fetchone()
        sl = np.sort(gen.choice(np.arange(lo, hi + 1), size=NSLOT, replace=False))
        rows += [{"wid": w.wid, "dd": w.dd, "stratum": w.stratum, "slot": int(x), "slot_lo": int(lo), "slot_hi": int(hi)} for x in sl]
    df = pd.DataFrame(rows); df.to_csv(f"{OUT}/census_slots.csv", index=False); P(f"# c1b_slots draw {time.strftime('%Y-%m-%d %H:%M:%S UTC', time.gmtime())}: {len(df)} slots in {df.wid.nunique()} windows, seed {SEED}, {NSLOT} per window"); P(df.groupby("wid").agg(slot_lo=("slot_lo", "first"), slot_hi=("slot_hi", "first"), n=("slot", "count")).to_string()); sys.exit()
S = pd.read_csv(f"{OUT}/census_slots.csv"); lock = threading.Lock(); last = [0.0]; sent = [0]
def call(slot):
    body = json.dumps({"jsonrpc": "2.0", "id": 1, "method": "getBlock", "params": [int(slot), {"transactionDetails": "accounts", "maxSupportedTransactionVersion": 1, "rewards": False}]}).encode(); delay = 1.0
    for attempt in range(6):
        with lock:
            w = SPACING - (time.monotonic() - last[0])
            if w > 0: time.sleep(w)
            last[0] = time.monotonic(); sent[0] += 1
        try:
            req = urllib.request.Request(URL, data=body, headers={"Content-Type": "application/json", "User-Agent": "research-client/1.0"})
            with urllib.request.urlopen(req, timeout=90) as r: out = json.load(r)
        except urllib.error.HTTPError as e:
            if e.code == 429: time.sleep(delay); delay = min(delay * 2, 30); continue
            out = {"error": {"message": f"http {e.code}"}}; time.sleep(delay); delay = min(delay * 2, 30); continue
        except Exception as e:
            out = {"error": {"message": repr(e)[:160]}}; time.sleep(delay); delay = min(delay * 2, 30); continue
        err = out.get("error")
        if err and err.get("code") in (429, -32005): time.sleep(delay); delay = min(delay * 2, 30); continue
        if err and err.get("code") in (-32007, -32009, -32004): return {"status": "skipped_or_missing", "code": err.get("code"), "msg": str(err.get("message"))[:80]}
        if err and err.get('code') == -32015: return {'status': 'error', 'msg': 'unsupported tx version: ' + str(err.get('message'))[:90]}
        if err:
            if attempt >= 2: return {'status': 'error', 'msg': str(err)[:120]}
            time.sleep(delay); delay = min(delay * 2, 30); continue
        res = out.get("result")
        if res is None: return {"status": "null_result"}
        rows = []
        for x in res.get("transactions", []):
            keys = [k["pubkey"] if isinstance(k, dict) else k for k in x["transaction"]["accountKeys"]]
            if PUMP in keys: rows.append((x["transaction"]["signatures"][0], x["meta"]["err"] is not None))
        return {"status": "ok", "blockTime": res.get("blockTime"), "n_txs": len(res.get("transactions", [])), "pump": rows}
    return {"status": "error", "msg": str(out.get("error"))[:120]}
if a.run:
    P(f"# c1b_slots run {time.strftime('%Y-%m-%d %H:%M:%S UTC', time.gmtime())}; {len(S)} slots, 3 workers, spacing {SPACING}s")
    todo = [(w, g) for w, g in S.groupby("wid", sort=False) if not os.path.exists(f"{OUT}/census/truth_{w}.csv")]
    P(f"windows to do: {len(todo)}")
    for wid, g in todo:
        t_w = time.time(); q = queue.Queue(); res = {}
        for s in g.slot: q.put(int(s))
        def work():
            while True:
                try: s = q.get_nowait()
                except queue.Empty: return
                res[s] = call(s)
        th = [threading.Thread(target=work) for _ in range(3)]; [t.start() for t in th]; [t.join() for t in th]
        sl = pd.DataFrame([{"wid": wid, "slot": s, "status": r["status"], "blockTime": r.get("blockTime"), "n_txs": r.get("n_txs"), "msg": r.get("msg", r.get("code"))} for s, r in sorted(res.items())])
        tr = pd.DataFrame([{"wid": wid, "slot": s, "signature": sg, "failed": f} for s, r in sorted(res.items()) for sg, f in r.get("pump", [])])
        sl.to_csv(f"{OUT}/census/slots_{wid}.csv", index=False); tr.to_csv(f"{OUT}/census/truth_{wid}.csv", index=False)
        st = sl.status.value_counts().to_dict(); P(f"  {wid}: slots {st}, pump txs {len(tr):,} (successful {int((~tr.failed).sum()) if len(tr) else 0:,}), {time.time()-t_w:.0f}s, requests so far {sent[0]}")
    P("run finished")
