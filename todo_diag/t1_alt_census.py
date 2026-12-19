#!/usr/bin/env python3
"""t1_alt_census.py -- T1 descriptive extra (PREREG A5): address-lookup-table census of the cached H7 decodes (264 SEP txmeta transactions; getTransaction served from the cache) + <= 60 getAccountInfo for table authorities.  Output out/todo/t1_alt_census.txt"""
import sys, time, collections
sys.path.insert(0, "."); sys.path.insert(0, "./todo_diag")
import pandas as pd
import rpc_lib as R
PROJ = "."; LOG = open(f"{PROJ}/out/todo/t1_alt_census.txt", "w")
def P(*a):
    s = " ".join(str(x) for x in a); print(s, flush=True); LOG.write(s + "\n"); LOG.flush()
H = pd.read_csv(f"{PROJ}/out/todo/h7_decode.csv"); P(f"# t1_alt_census {time.strftime('%Y-%m-%d %H:%M:%S UTC', time.gmtime())}; H7 sample {len(H)} signatures")
tabs = collections.Counter(); ntx = 0; nver0 = 0; per = []
for s in H.signature:
    tx = R.get_tx(s).get("result")
    if not tx: continue
    ntx += 1; msg = tx["transaction"]["message"]; lk = msg.get("addressTableLookups") or []
    if tx.get("version") == 0: nver0 += 1
    for l in lk: tabs[l["accountKey"]] += 1
    per.append(len(lk) > 0)
P(f"decoded {ntx}; version-0 transactions {nver0} ({nver0 / max(ntx, 1):.1%}); transactions that use >= 1 lookup table {sum(per)} ({sum(per) / max(ntx, 1):.1%}); distinct tables {len(tabs)}")
auth = collections.Counter(); rows = []
for t, c in tabs.most_common(60):
    r = R.rpc("getAccountInfo", [t, {"encoding": "jsonParsed"}]).get("result"); v = (r or {}).get("value") or {}
    d = v.get("data") if isinstance(v.get("data"), dict) else {}; info = (d.get("parsed") or {}).get("info") or {}; a = info.get("authority") or ("(frozen / no authority)" if d else "(account not parseable)"); auth[a] += c; rows.append((t[:10], c, a if isinstance(a, str) else str(a)))
P("tables by use (top 15): " + "; ".join(f"{t}={c} auth {a[:8]}" for t, c, a in rows[:15]))
P("authority -> transactions using one of its tables (top 10): " + "; ".join(f"{a[:10]}={c}" for a, c in auth.most_common(10)))
P(f"share of ALT-using transactions whose tables belong to the top-3 authorities: {sum(c for _, c in auth.most_common(3)) / max(sum(auth.values()), 1):.1%} (descriptive; a 60%-unlabelled-by-program population can only be attributed by authority if authorities map to products, which is not established here)")
P(f"RPC sent {R.N_SENT[0]}, cached {R.N_CACHED[0]}"); LOG.close()
