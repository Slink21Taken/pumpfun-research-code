"""x_boost2.py -- is the 17.58 SOL buyer a program address (off the ed25519 curve), and which program signs for it?  Curve test for all B07 wallets; public RPC for 3 pools (public addresses only)."""
import sys; sys.path.insert(0,"./newideas"); sys.path.insert(0,"./todo_diag")
from nlib import *; import rpc_lib as R, json
P=Log("x_boost2"); AL="123456789ABCDEFGHJKLMNPQRSTUVWXYZabcdefghijkmnopqrstuvwxyz"; p=2**255-19; d=(-121665*pow(121666,p-2,p))%p
def oncurve(a):
    n=0
    for ch in a: n=n*58+AL.index(ch)
    y=int.from_bytes(n.to_bytes(32,"big"),"little")&((1<<255)-1); u=(y*y-1)%p; v=(d*y*y+1)%p; x2=u*pow(v,p-2,p)%p; return x2==0 or pow(x2,(p-1)//2,p)==1
c=con("3GB"); b="B07"; sp=c.execute(f"SELECT mid, wallets FROM '{BASE}/sp_{b}.parquet' WHERE k='scripted'").df()
W=[('HRCcufJy2LKFLMD6WuxNr6mpH8LbnJKdW6YSBNcKpF2f','2abneGCt5fSS8dxd2azxSb2kxxRFbdthBCj8QsWBpump'),('BUndSPJfGgf8Apx6ndS97aENfKWmuA9pZHoF7eTmuaip','eZDFNTLFesogsiHtfoNMjvK5kwJsifbXfnSTeFapump'),('98EVuiDY8WFoq9JNy1yHpRveDjjTc7i6UUA5haUSaJvN','LCWXEtmmAiDEauJuK5q1nF5uvcEVXcEzkFDQHHKpump')]
for w,m in W:
    P("\n",w,"on curve:",oncurve(w)); s=R.rpc("getSignaturesForAddress",[w,{"limit":1000}]); r=s.get("result") or []; P("signatures:",len(r), s.get("error")); 
    if not r: continue
    ai=R.rpc("getAccountInfo",[w,{"encoding":"base64"}]); P("account:",str(ai.get("result",{}).get("value"))[:200])
    for k in (len(r)-1, len(r)//2, 0):
        t=R.get_tx(r[k]["signature"]); t=t.get("result")
        if not t: P("  no tx"); continue
        msg=t["transaction"]["message"]; P("  time",t.get("blockTime"),"signer",[a["pubkey"] for a in msg["accountKeys"] if a["signer"]],"programs",[i.get("programId") for i in msg["instructions"]]); P("   logs:", [l for l in t["meta"].get("logMessages",[]) if "Instruction" in l or "Program log" in l][:14])
kn=c.execute(f"SELECT wallet, on_curve FROM '{X}/addr_oncurve_y5.parquet' a JOIN (SELECT '{AG}' wallet) ON false").fetchall() if False else None; P.done()
