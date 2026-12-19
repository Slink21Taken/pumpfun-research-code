#!/usr/bin/env python3
"""d3_unsold_chain.py -- what happened to tokens without any sale in our data?  Follow the wallet's own token account on chain (its history is short, so the public RPC reaches it).
 Group NEW: positions 1-5 of wallets first seen 09-13..09-22 that make <= 20 positions in all (they carry the 'bad wallets leave' result of P6).  Group OLD: positions 1-100 of wallets that reach 100.   Sampled by hash, 60 + 30, before any chain read.
 Classes by the first token outflow after the purchase: held (never left), sold <= 24 h / sold later (tokens leave and the wallet receives SOL or a quote token in the same transaction), moved (plain transfer to another owner), burned, unknown."""
import sys; sys.path.insert(0, "./newideas"); sys.path.insert(0, "./todo_diag")
from nlib import *; import rpc_lib as R, collections
from ata import ata
P = L.Log(f"{PROJ}/out/recheck/d3_unsold_chain.txt"); c = con("3GB", 2); A = ms("2026-09-13")
c.execute("CREATE TABLE mk AS SELECT wid, max(k) mk, min(f0) f0 FROM (" + " UNION ALL ".join(f"SELECT wid, k, f0 FROM '{BASE}/kk_{b}.parquet' WHERE f0 >= {A}" for b in CONF) + ") GROUP BY 1")
c.execute("CREATE TABLE a AS " + " UNION ALL ".join(f"SELECT q.wid, q.mid, q.t, q.ns, q.buy, (q.cash + q.mk) / q.buy ret, kk.k, '{b}' b FROM '{BASE}/rl_{b}.parquet' q JOIN '{BASE}/kk_{b}.parquet' kk USING (wid, mid) WHERE role NOT IN ('a creator', 'g pool only') AND NOT xfer AND buy >= .01 AND kk.f0 >= {A}" for b in CONF))
P("unsold share and mean return by group\n" + c.execute(f"SELECT CASE WHEN mk <= 5 THEN 'a 1-5' WHEN mk <= 20 THEN 'b 6-20' WHEN mk < 100 THEN 'c 21-99' ELSE 'd >= 100' END lifetime, count(*) positions_1_5, avg((ns = 0)::INT) unsold, avg(ret) FILTER (ns = 0) ret_unsold, avg(ret) FILTER (ns > 0) ret_sold FROM a JOIN mk USING (wid) WHERE k <= 5 AND mk.f0 < {A + 10 * 86400000} GROUP BY 1 ORDER BY 1").df().round(3).to_string(index=False))
d = c.execute(f"""WITH u AS (SELECT a.*, mk.mk, CASE WHEN mk <= 20 AND k <= 5 THEN 'NEW' WHEN mk >= 100 AND k <= 100 THEN 'OLD' END g FROM a JOIN mk USING (wid) WHERE ns = 0 AND mk.f0 < {A + 10 * 86400000}), s AS (SELECT *, row_number() OVER (PARTITION BY g ORDER BY hash(wid, mid, 21)) i FROM u WHERE g IS NOT NULL) SELECT s.*, w.wallet, la.mint, la.t22 FROM s JOIN '{X}/wallets.parquet' w USING (wid) JOIN '{BASE}/la.parquet' la USING (mid) WHERE (g = 'NEW' AND i <= 60) OR (g = 'OLD' AND i <= 30) ORDER BY g, i""").df(); P("sample", d.groupby("g").size().to_dict()); o = []
def bal(t, k, who, mint): return sum(float(x["uiTokenAmount"]["amount"]) for x in t["meta"][k] if x.get("owner") == who and (mint is None or x["mint"] == mint))
for r in d.itertuples():
    a = ata(r.wallet, r.mint, bool(r.t22)); q = R.rpc("getSignaturesForAddress", [a, {"limit": 50}]); sg = q.get("result"); cl, when, par = "unknown", None, None
    if sg is None: o.append(dict(g=r.g, cls="rpc error")); continue
    sg = [x for x in reversed(sg) if not x.get("err")]; bought = False
    for x in sg:
        t = R.get_tx(x["signature"]).get("result")
        if not t: continue
        pre, post = bal(t, "preTokenBalances", r.wallet, r.mint), bal(t, "postTokenBalances", r.wallet, r.mint)
        if post > pre: bought = True; continue
        if pre > post:
            keys = [k["pubkey"] for k in t["transaction"]["message"]["accountKeys"]]; i = keys.index(r.wallet) if r.wallet in keys else None; gain = (t["meta"]["postBalances"][i] - t["meta"]["preBalances"][i]) / 1e9 if i is not None else 0; when = (x["blockTime"] * 1000 - r.t) / 3600000
            ins = t["transaction"]["message"]["instructions"] + [y for z in t["meta"]["innerInstructions"] for y in z["instructions"]]; ty = {y["parsed"]["type"] for y in ins if isinstance(y.get("parsed"), dict) and "type" in y["parsed"]}; logs = " ".join(t["meta"]["logMessages"] or [])
            recv = [y.get("owner") for y in t["meta"]["postTokenBalances"] if y["mint"] == r.mint and y.get("owner") != r.wallet and float(y["uiTokenAmount"]["amount"]) > sum(float(z["uiTokenAmount"]["amount"]) for z in t["meta"]["preTokenBalances"] if z["accountIndex"] == y["accountIndex"])]
            trade = any(s in logs for s in ("Instruction: Sell", "Instruction: Swap", "Instruction: Route", "Instruction: SharedAccountsRoute", "6EF8rrecthR5Dkzon8Nwu78hRvfCKubJ14M5uBEwF6P invoke", "pAMMBay6oceH9fJKBRHGP5D4bD4sWpmSwMn52FMfXEA invoke"))
            cl = "burned" if ty & {"burn", "burnChecked"} and not trade else ("sold <= 24 h" if when <= 24 else "sold later") if trade else "moved" if recv else "unknown"; par = recv[0] if recv else None; break
    else: cl = "held" if bought else ("no history" if not sg else "unknown")
    o.append(dict(g=r.g, cls=cl, hours=when, ret=r.ret, buy=r.buy, b=r.b, to=par, wallet=r.wallet, mint=r.mint)); pd.DataFrame(o).to_csv(f"{PROJ}/out/recheck/d3_unsold_chain.csv", index=False)
o = pd.DataFrame(o); P(f"sent {R.N_SENT[0]}, cached {R.N_CACHED[0]}"); P(pd.crosstab(o.cls, o.g).to_string()); P("hours until the tokens leave and booked return\n" + o.groupby(["g", "cls"]).agg(n=("ret", "size"), med_hours=("hours", "median"), mean_booked_return=("ret", "mean")).round(2).to_string()); P("# FINISHED")
