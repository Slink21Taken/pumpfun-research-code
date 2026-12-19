"""x_boost3.py -- who pays the 17.58 SOL of the boost vault?  SOL balance changes of the migration transaction (cached RPC answers of x_boost2.py)."""
import sys; sys.path.insert(0,"./newideas"); sys.path.insert(0,"./todo_diag")
from nlib import *; import rpc_lib as R
P=Log("x_boost3")
for w in ('HRCcufJy2LKFLMD6WuxNr6mpH8LbnJKdW6YSBNcKpF2f','BUndSPJfGgf8Apx6ndS97aENfKWmuA9pZHoF7eTmuaip'):
    r=R.rpc("getSignaturesForAddress",[w,{"limit":1000}])["result"]; t=R.get_tx(r[-1]["signature"])["result"]; k=[a["pubkey"] for a in t["transaction"]["message"]["accountKeys"]]; m=t["meta"]
    P(w, "migration tx"); [P(f"   {k[i]}  {(b-a)/1e9:+.4f} SOL") for i,(a,b) in enumerate(zip(m["preBalances"],m["postBalances"])) if abs(b-a)>1e7]
    P("   token balances after:", [(x["owner"][:8],x["mint"][:6],x["uiTokenAmount"]["uiAmount"]) for x in m["postTokenBalances"]])
P.done()
