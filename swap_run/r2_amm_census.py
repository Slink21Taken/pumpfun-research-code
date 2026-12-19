#!/usr/bin/env python3
"""r2_amm_census.py -- 20.2 R2: PumpSwap coverage census against the chain (public RPC, generic User-Agent, public slot numbers only).  Resumable per slot."""
import sys, os, json, time, threading, queue, urllib.request, urllib.error; sys.path.insert(0, "./claims_suite"); import swap_lib as L, pandas as pd, numpy as np
AMM = "pAMMBay6oceH9fJKBRHGP5D4bD4sWpmSwMn52FMfXEA"; URL = "https://api.mainnet-beta.solana.com"; SP = 0.4; O = f"{L.OUT}/r2"; os.makedirs(O, exist_ok=True); P = L.Log(f"{L.OUT}/r2_amm_census.txt"); lock = threading.Lock(); last = [0.]
def rpc(method, params, tries=7):
    body = json.dumps({"jsonrpc": "2.0", "id": 1, "method": method, "params": params}).encode(); d = 1.
    for k in range(tries):
        with lock:
            w = SP - (time.monotonic() - last[0]); time.sleep(max(w, 0)); last[0] = time.monotonic()
        try:
            with urllib.request.urlopen(urllib.request.Request(URL, data=body, headers={"Content-Type": "application/json", "User-Agent": "research-client/1.0"}), timeout=90) as r: o = json.load(r)
        except Exception as e: o = {"error": {"message": repr(e)[:120]}}
        e = o.get("error")
        if not e: return o
        if e.get("code") in (-32007, -32009, -32004): return o
        time.sleep(d); d = min(2 * d, 30)
    return o
S = pd.read_csv(f"{L.PROJ}/out/coverage/census_slots.csv"); g = np.random.default_rng(20261212); S = pd.concat([x.iloc[g.permutation(len(x))[:20]] for _, x in S.groupby("wid", sort=False)]); q = queue.Queue(); [q.put(int(s)) for s in S.slot if not os.path.exists(f"{O}/{int(s)}.json")]; P(f"slots {len(S)}, to fetch {q.qsize()}")
def work():
    while True:
        try: s = q.get_nowait()
        except queue.Empty: return
        o = rpc("getBlock", [s, {"transactionDetails": "accounts", "maxSupportedTransactionVersion": 1, "rewards": False}]); r = o.get("result")
        if r is None: z = {"status": "skipped" if (o.get("error") or {}).get("code") in (-32007, -32009, -32004) else "error", "msg": str(o.get("error"))[:120]}
        else: z = {"status": "ok", "tx": [(x["transaction"]["signatures"][0], x["meta"]["err"] is not None) for x in r["transactions"] if AMM in [k["pubkey"] if isinstance(k, dict) else k for k in x["transaction"]["accountKeys"]]]}
        json.dump(z, open(f"{O}/{s}.json", "w"))
T = [threading.Thread(target=work) for _ in range(3)]; [t.start() for t in T]; [t.join() for t in T]
C = pd.read_parquet(f"{L.OUT}/r2_corpus_signatures.parquet"); cs = C.groupby("slot").signature.apply(set).to_dict(); rows = []; miss = []; hit = []; st = {}
for r in S.itertuples():
    z = json.load(open(f"{O}/{r.slot}.json")); st[z["status"]] = st.get(z["status"], 0) + 1
    if z["status"] != "ok": continue
    t = {a for a, f in z["tx"] if not f}; c = cs.get(r.slot, set()); rows.append({"wid": r.wid, "dd": r.dd, "slot": r.slot, "truth": len(t), "failed": sum(f for _, f in z["tx"]), "corpus": len(c), "hit": len(t & c), "corpus_failed": len(c & {a for a, f in z["tx"] if f}), "corpus_outside": len(c - {a for a, _ in z["tx"]})}); miss += [(r.wid, r.slot, a) for a in sorted(t - c)]; hit += [(r.wid, r.slot, a) for a in sorted(t & c)]
B = pd.DataFrame(rows); B.to_csv(f"{L.OUT}/r2_slots.csv", index=False); P("status", st); P(f"truth successful {B.truth.sum():,}, failed {B.failed.sum():,}; corpus {B.corpus.sum():,}, of them failed on chain {B.corpus_failed.sum()}, outside the truth {B.corpus_outside.sum()}; raw recall {B.hit.sum() / B.truth.sum():.4f}; whole-slot losses (truth >= 3, hit 0): {int(((B.truth >= 3) & (B.hit == 0)).sum())} in {sorted(set(B[(B.truth >= 3) & (B.hit == 0)].wid))}")
def cls(sig):
    f = f"{O}/tx_{sig}.json"
    if not os.path.exists(f):
        o = rpc("getTransaction", [sig, {"encoding": "jsonParsed", "maxSupportedTransactionVersion": 1}]); r = (o.get("result") or {}).get("meta") or {}; json.dump(r.get("logMessages"), open(f, "w"))
    g_ = json.load(open(f))
    if g_ is None: return None
    stack = []; names = set(); inv = False
    for x in g_:
        w = x.split()
        if x.startswith("Program ") and " invoke " in x: stack.append(w[1]); inv |= w[1] == AMM
        elif x.startswith("Program ") and (" success" in x or " failed" in x) and len(w) >= 3 and stack: stack.pop()
        elif "Instruction: " in x and stack and stack[-1] == AMM: names.add(x.split("Instruction: ")[1].split()[0])
    return {"invoked": inv, "names": sorted(names), "swap": any(n.lower().startswith(("buy", "sell")) for n in names)}
M = pd.DataFrame(miss, columns=["wid", "slot", "sig"]); H = pd.DataFrame(hit, columns=["wid", "slot", "sig"]); ms = M.iloc[g.permutation(len(M))[:400]].copy(); hs = H.iloc[g.permutation(len(H))[:100]].copy()
for d in (ms, hs): x = [cls(s) for s in d.sig]; d["swap"] = [None if y is None else y["swap"] for y in x]; d["inv"] = [None if y is None else y["invoked"] for y in x]; d["names"] = ["" if y is None else "+".join(y["names"]) for y in x]
P(f"controls (captured): readable {hs.swap.notna().sum()}, with a PumpSwap Buy*/Sell* {int(hs.swap.fillna(False).astype(bool).sum())}"); P("missed sample: readable", int(ms.swap.notna().sum()), "; invoke the AMM", int(ms.inv.fillna(False).astype(bool).sum()), "; real swaps", int(ms.swap.fillna(False).astype(bool).sum())); P(ms.names.value_counts().head(15).to_string())
ms.to_csv(f"{L.OUT}/r2_missed_sample.csv", index=False); ms = ms[ms.swap.notna()]; wt = len(M) / max(len(ms), 1); e = ms[ms.swap.astype(bool)].groupby("wid").size().reindex(B.wid.unique(), fill_value=0) * wt; h = B.groupby("wid").hit.sum(); rec = lambda i: h.loc[i].sum() / (h.loc[i].sum() + e.loc[i].sum()); ids = list(h.index); bs = [rec([ids[k] for k in g.integers(0, len(ids), len(ids))]) for _ in range(2000)]
P(f"RECALL OF PUMPSWAP SWAPS {rec(ids):.4f} [{np.percentile(bs, 2.5):.4f}, {np.percentile(bs, 97.5):.4f}]"); dd = B.drop_duplicates("wid").set_index("wid").dd
for d in sorted(set(dd)): i = [w for w in ids if dd[w] == d]; P(f"  {d}: {rec(i):.4f}  (hits {int(h.loc[i].sum())}, estimated missed swaps {e.loc[i].sum():.0f})")
P("FINISHED")
