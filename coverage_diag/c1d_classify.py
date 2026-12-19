#!/usr/bin/env python3
"""c1d_classify.py -- Round 5, Part 1, step 1C (extended_validation.txt 5.3): classify the transactions that are on chain but NOT in the corpus, with 300 captured controls.
Frozen rules (section 5.3): sample = min(|M|, 1,500) missing signatures (proportional per window, >= 20 per window where available, seed 20261208) + 300 random controls from the captured ones;
getTransaction(jsonParsed); the pump program's "Program log: Instruction: <name>" lines give the instruction names.  An instruction name is EVENT-PRODUCING iff it occurs in >= 1% of the controls.
A missing transaction is an EVENT MISS iff it contains an event-producing instruction name, otherwise NON-EVENT.  The full name table is printed.  Recall per class = H*q_c / (H*q_c + |M|*p_c): H = captured count,
q_c = share of class c among controls, p_c = share among the sampled misses (weights by window size).  Output: out/coverage/census_classes.txt, census_class_sample.csv.
Public RPC only (rpc_lib: <= 3.5 req/s, cached); only public signatures are sent."""
import sys, glob, os, time, json
sys.path.insert(0, "./todo_diag")
import numpy as np, pandas as pd
PROJ = "."; OUT = f"{PROJ}/out/coverage"; PUMP = "6EF8rrecthR5Dkzon8Nwu78hRvfCKubJ14M5uBEwF6P"; SEED = 20261208
LOG = open(f"{OUT}/census_classes.txt", "w")
def P(*a):
    s = " ".join(str(x) for x in a); print(s, flush=True); LOG.write(s + "\n"); LOG.flush()
miss = pd.read_csv(f"{OUT}/census_missing.csv"); win = pd.read_csv(f"{OUT}/census_by_window.csv")
tr = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(f"{OUT}/census/truth_*.csv"))], ignore_index=True); tr = tr[~tr.failed]
hits = tr[~tr.signature.isin(set(miss.signature))].drop_duplicates("signature")
rng = np.random.default_rng(SEED)
# sample of misses: proportional per window, >= 20 per window (if available), total <= 1,500
if len(miss) <= 1500: ms = miss.copy()
else:
    parts = []
    for wid, g in miss.groupby("wid"):
        k = max(min(len(g), 20), int(round(1500 * len(g) / len(miss)))); parts.append(g.sample(n=min(k, len(g)), random_state=SEED))
    ms = pd.concat(parts)
ctr = hits.sample(n=min(300, len(hits)), random_state=SEED)
P(f"# c1d_classify {time.strftime('%Y-%m-%d %H:%M:%S UTC', time.gmtime())}: missing successful transactions {len(miss):,} (sampled {len(ms):,}), captured {len(hits):,} (controls {len(ctr):,})")
import threading, urllib.request, urllib.error
_lock = threading.Lock(); _last = [0.0]; _sent = [0]; CACHE = f"{OUT}/c1d_cache.json"
_cache = json.load(open(CACHE)) if os.path.exists(CACHE) else {}
def _fetch(sig):
    body = json.dumps({"jsonrpc": "2.0", "id": 1, "method": "getTransaction", "params": [sig, {"maxSupportedTransactionVersion": 1, "encoding": "jsonParsed"}]}).encode(); delay = 1.0
    for attempt in range(5):
        with _lock:
            w = 0.35 - (time.monotonic() - _last[0])
            if w > 0: time.sleep(w)
            _last[0] = time.monotonic(); _sent[0] += 1
        try:
            req = urllib.request.Request("https://api.mainnet-beta.solana.com", data=body, headers={"Content-Type": "application/json", "User-Agent": "research-client/1.0"})
            with urllib.request.urlopen(req, timeout=60) as r: return json.load(r)
        except urllib.error.HTTPError as e: time.sleep(delay); delay = min(delay * 2, 30)
        except Exception: time.sleep(delay); delay = min(delay * 2, 30)
    return {"error": "failed"}
def parse(sig):
    if sig in _cache: return _cache[sig]
    r = _fetch(sig)
    if "error" in r or not r.get("result"): return {"sig": sig, "status": "unavailable", "names": [], "err": None, "pump_invoked": None}
    x = r["result"]; logs = (x.get("meta") or {}).get("logMessages") or []; stack = []; names = []; invoked = False
    for l in logs:
        if l.startswith("Program ") and " invoke [" in l:
            stack.append(l.split()[1]); invoked = invoked or stack[-1] == PUMP
        elif l.startswith("Program ") and (" success" in l or " failed" in l):
            if stack: stack.pop()
        elif l.startswith("Program log: Instruction: ") and stack and stack[-1] == PUMP: names.append(l.split("Instruction: ", 1)[1].strip())
    nm = sorted(set(names)) or (["(pump invoked, no instruction log)"] if invoked else ["(pump not invoked: account only)"])
    return {"sig": sig, "status": "ok", "names": nm, "err": (x.get("meta") or {}).get("err"), "pump_invoked": invoked}
from concurrent.futures import ThreadPoolExecutor
rows = []
for kind, df in (("miss", ms), ("control", ctr)):
    sigs = list(zip(df.signature, df.wid)); done = 0
    with ThreadPoolExecutor(3) as ex:
        for (sig, wid), d in zip(sigs, ex.map(lambda t: parse(t[0]), sigs)):
            d = dict(d); d.update(kind=kind, wid=wid); rows.append(d); _cache[sig] = {k: v for k, v in d.items() if k not in ("kind", "wid")}; done += 1
            if done % 100 == 0: P(f"  {kind}: {done}/{len(sigs)} (sent {_sent[0]})"); json.dump(_cache, open(CACHE, "w"))
json.dump(_cache, open(CACHE, "w"))
C = pd.DataFrame(rows); C["names_s"] = C.names.map(lambda n: "+".join(n)); C.drop(columns=["names"]).to_csv(f"{OUT}/census_class_sample.csv", index=False)
P(f"\npump NOT invoked (account only) among readable: misses {int(((C.kind=='miss')&(C.pump_invoked==False)).sum())} of {int(((C.kind=='miss')&(C.status=='ok')).sum())}; controls {int(((C.kind=='control')&(C.pump_invoked==False)).sum())} of {int(((C.kind=='control')&(C.status=='ok')).sum())}")
P(f"\nunavailable getTransaction results: {(C.status != 'ok').sum()} of {len(C)} ({C[C.status != 'ok'].kind.value_counts().to_dict()})")
Cc = C[(C.status == "ok") & (C.kind == "control")]; Cm = C[(C.status == "ok") & (C.kind == "miss")]
# one row per instruction NAME for controls
from collections import Counter
cn = Counter(n for ns in Cc.names for n in ns); mn = Counter(n for ns in Cm.names for n in ns)
EVENT = {n for n, c in cn.items() if c / max(len(Cc), 1) >= 0.01}
P(f"\nEVENT-PRODUCING instruction names (>= 1% of {len(Cc)} controls): {sorted(EVENT)}")
tab = pd.DataFrame({"controls": pd.Series(cn), "controls_share": pd.Series(cn) / max(len(Cc), 1), "missing_sample": pd.Series(mn), "missing_share": pd.Series(mn) / max(len(Cm), 1)}).fillna(0).sort_values("controls", ascending=False)
tab["event_producing"] = tab.index.isin(EVENT); P("\nINSTRUCTION NAMES (pump program), controls vs sampled misses:"); P(tab.to_string(float_format=lambda x: f"{x:.4f}"))
Cm = Cm.assign(event_miss=Cm.names.map(lambda ns: any(n in EVENT for n in ns))); p_ev = Cm.event_miss.mean() if len(Cm) else float("nan")
H, M = len(hits), len(miss)
def wilson(k, n, z=1.96):
    if n == 0: return (float("nan"),) * 2
    p = k / n; d = 1 + z * z / n; c = (p + z * z / (2 * n)) / d; h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d; return c - h, c + h
k = int(Cm.event_miss.sum()); lo, hi = wilson(k, len(Cm)); M_ev = M * p_ev
P(f"\nMISSES: {M:,} successful pump transactions not in the corpus; sampled {len(Cm)} readable; EVENT MISS share {100*p_ev:.1f}% (Wilson 95% [{100*lo:.1f}, {100*hi:.1f}]); NON-EVENT {100*(1-p_ev):.1f}%")
P(f"RECALL of EVENT-producing transactions = H / (H + M_event) = {H:,} / ({H:,} + {M_ev:,.1f}) = {100*H/(H+M_ev):.3f}%   range from the sample interval: [{100*H/(H+M*hi):.3f}, {100*H/(H+M*lo):.3f}]%")
P(f"(all successful pump transactions, event or not: {100*H/(H+M):.3f}%)")
P("\nRECALL PER INSTRUCTION CLASS (class = pump instruction name set; H*q_c / (H*q_c + M*p_c)):")
cls_c = Cc.names_s.value_counts(); cls_m = Cm.names_s.value_counts(); rows = []
for c in sorted(set(cls_c.index) | set(cls_m.index), key=lambda x: -(cls_c.get(x, 0) + cls_m.get(x, 0))):
    q = cls_c.get(c, 0) / max(len(Cc), 1); p = cls_m.get(c, 0) / max(len(Cm), 1); h = H * q; m = M * p
    rows.append({"class": c, "controls": int(cls_c.get(c, 0)), "missing_sample": int(cls_m.get(c, 0)), "est_captured": round(h), "est_missing": round(m, 1), "recall": h / (h + m) if h + m else float("nan"), "event_producing": any(n in EVENT for n in c.split("+"))})
P(pd.DataFrame(rows).head(25).to_string(index=False, float_format=lambda x: f"{x:.4f}"))
LOG.close()
