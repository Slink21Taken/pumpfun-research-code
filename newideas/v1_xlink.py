#!/usr/bin/env python3
"""v1_xlink.py -- on-chain check of class X (wallets that sell tokens they never bought, counted as the operator's).  40 random class-X positions of discovery blocks (seed 20261212; 20 instant buyouts, 20 others), drawn before any call.
 For each: the wallet's associated token account for the mint, its oldest transactions, the first transaction in which the account receives tokens without a swap by the wallet: whose token account loses them?  Public RPC, public addresses only."""
import sys, hashlib; sys.path.insert(0, "./newideas"); sys.path.insert(0, "./todo_diag")
from nlib import *; import rpc_lib as R
P = Log("v1_xlink"); AL = "123456789ABCDEFGHJKLMNPQRSTUVWXYZabcdefghijkmnopqrstuvwxyz"; p_ = 2**255 - 19; d_ = (-121665 * pow(121666, p_ - 2, p_)) % p_
def dec(a): n = 0; [n := n * 58 + AL.index(ch) for ch in a]; return n.to_bytes(32, "big")
def enc(b):
    n = int.from_bytes(b, "big"); s = ""
    while n: n, r = divmod(n, 58); s = AL[r] + s
    return "1" * (len(b) - len(b.lstrip(b"\0"))) + s
def on(b): y = int.from_bytes(b, "little") & ((1 << 255) - 1); u = (y * y - 1) % p_; v = (d_ * y * y + 1) % p_; x = u * pow(v, p_ - 2, p_) % p_; return x == 0 or pow(x, (p_ - 1) // 2, p_) == 1
ATAP = "ATokenGPvbdGVxr1b2hvZbsiqW5xWH25efTNsLJA8knL"
def ata(o, m, t22):
    tp = "TokenzQdBNbLqP5VEhdkAS6EPFLC1PHnBqCXEpPxuEb" if t22 else "TokenkegQfeZyiNwAJbNbGKPFXCWuBvf9Ss623VQ5DA"
    for bump in range(255, -1, -1):
        h = hashlib.sha256(dec(o) + dec(tp) + dec(m) + bytes([bump]) + dec(ATAP) + b"ProgramDerivedAddress").digest()
        if not on(h): return enc(h)
c = con("3GB"); D = DISC[1:]
S = c.execute(f"""WITH x AS (SELECT g.mid, g.wid FROM read_parquet({[f'{BASE}/gp_{b}.parquet' for b in D]!r}) g WHERE g.g = 'X'), y AS (SELECT x.*, la.mint, la.t22, coalesce(la."gt" - la.ct <= 1000, false) inst, la.cwid, row_number() OVER (PARTITION BY coalesce(la."gt" - la.ct <= 1000, false) ORDER BY hash(x.mid, x.wid, 20261212)) r FROM x JOIN '{BASE}/la.parquet' la USING (mid)) SELECT y.*, w.wallet, cw.wallet creator FROM y JOIN '{X}/wallets.parquet' w ON w.wid = y.wid LEFT JOIN '{X}/wallets.parquet' cw ON cw.wid = y.cwid WHERE r <= 20 ORDER BY inst, r""").df(); P("sample", len(S)); res = []
grp = {}
for r in S.itertuples():
    fs = [f"{BASE}/{k}_{b}.parquet" for b in D for k in ("gp",)]; link = set(c.execute(f"SELECT w.wallet FROM read_parquet({fs!r}) g JOIN '{X}/wallets.parquet' w USING (wid) WHERE g.mid = {r.mid} AND g.g IN ('C', 'T', 'M', 'B', 'X')").df().wallet) | {r.creator}
    a = ata(r.wallet, r.mint, r.t22); sg = R.rpc("getSignaturesForAddress", [a, {"limit": 1000}]).get("result") or []; out = "no history"
    for s in sg[::-1][:6]:
        if s.get("err"): continue
        t = (R.get_tx(s["signature"]) or {}).get("result")
        if not t: out = "tx not available"; continue
        pre = {x["accountIndex"]: x for x in t["meta"].get("preTokenBalances", []) if x["mint"] == r.mint}; post = {x["accountIndex"]: x for x in t["meta"].get("postTokenBalances", []) if x["mint"] == r.mint}; ch = {}
        for i in set(pre) | set(post): o = (post.get(i) or pre.get(i)).get("owner"); ch[o] = ch.get(o, 0) + int(post[i]["uiTokenAmount"]["amount"] if i in post else 0) - int(pre[i]["uiTokenAmount"]["amount"] if i in pre else 0)
        if ch.get(r.wallet, 0) <= 0: out = "no inflow yet"; continue
        src = min(ch, key=lambda k: ch[k]); pr = [i.get("programId") for i in t["transaction"]["message"]["instructions"]] + [j.get("programId") for q in t["meta"].get("innerInstructions", []) for j in q["instructions"]]; swap = any(q in ("pAMMBay6oceH9fJKBRHGP5D4bD4sWpmSwMn52FMfXEA", "6EF8rrecthR5Dkzon8Nwu78hRvfCKubJ14M5uBEwF6P") for q in pr); lg = [l for l in t["meta"].get("logMessages") or [] if "Instruction: Buy" in l or "Instruction: Sell" in l]
        out = "swap (a buy the corpus does not show)" if swap and lg else "transfer from the creator" if src == r.creator else "transfer from another linked wallet" if src in link else "transfer from an unlinked wallet" if ch[src] < 0 else "mint / other"; break
    res.append(dict(inst=r.inst, mid=r.mid, result=out)); P(r.inst, r.mid, r.wallet[:8], out, len(sg))
Q = pd.DataFrame(res); P("\n" + Q.groupby(["inst", "result"]).size().to_string()); k = Q.result.str.contains("creator|linked wallet") & ~Q.result.str.contains("unlinked"); n = ~Q.result.isin(["no history", "tx not available", "no inflow yet"]); P(f"first tokens came from the linked group: {int((k & n).sum())} of {int(n.sum())} with a readable origin; Wilson 95% {np.round(wilson((k & n).sum(), n.sum()), 2).tolist()}"); P(f"RPC calls sent {R.N_SENT[0]}, cached {R.N_CACHED[0]}"); P.done()
