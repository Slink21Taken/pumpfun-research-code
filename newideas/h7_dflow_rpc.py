#!/usr/bin/env python3
"""h7_dflow_rpc.py -- POST HOC: DFlow positions of B11 without any sale in our data: does the wallet still hold the tokens on chain today? 30 DFlow and 15 Axiom positions (first curve buy by that label, no sale within 24 h, no curve sale later). Public RPC, token balance of (wallet, mint)."""
import sys; sys.path.insert(0, "./newideas"); sys.path.insert(0, "./todo_diag")
from nlib import *; import rpc_lib as R
P = L.Log(f"{PROJ}/out/newideas4/h7_dflow_rpc.txt"); c = con("2GB", 2)
d = c.execute(f"""WITH a AS (SELECT a.mid, a.wid, a.app, po.tbc + po.tbp tb FROM '{BASE}/ap_B11.parquet' a JOIN '{BASE}/po_B11.parquet' po USING (mid, wid) WHERE a.app IN ('DFlow', 'Axiom') AND po.tsc + po.tsp = 0 AND a.sol > .02), s AS (SELECT a.* FROM a ANTI JOIN (SELECT mid, wid FROM '{BASE}/tr_B11.parquet' WHERE NOT b) t USING (mid, wid)), r AS (SELECT *, row_number() OVER (PARTITION BY app ORDER BY hash(mid, wid, 9)) i FROM s) SELECT r.*, w.wallet, la.mint FROM r JOIN '{X}/wallets.parquet' w USING (wid) JOIN '{BASE}/la.parquet' la USING (mid) WHERE (app = 'DFlow' AND i <= 30) OR (app = 'Axiom' AND i <= 15)""").df(); P("sample", d.groupby("app").size().to_dict()); o = []
for r in d.itertuples():
    q = R.rpc("getTokenAccountsByOwner", [r.wallet, {"mint": r.mint}, {"encoding": "jsonParsed"}]); v = (q.get("result") or {}).get("value")
    if v is None: continue
    bal = sum(int(x["account"]["data"]["parsed"]["info"]["tokenAmount"]["amount"]) for x in v); o.append(dict(app=r.app, accounts=len(v), share_held=bal / r.tb))
o = pd.DataFrame(o); P(o.groupby("app").agg(read=("share_held", "size"), still_holds_99=("share_held", lambda x: (x >= .99).sum()), part=("share_held", lambda x: ((x > 0) & (x < .99)).sum()), gone=("share_held", lambda x: (x == 0).sum()), no_account=("accounts", lambda x: (x == 0).sum())).to_string()); P("# FINISHED")
