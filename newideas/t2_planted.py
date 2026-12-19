#!/usr/bin/env python3
"""t2_planted.py -- planted test of b1_pos.py and b2_labels.py: ten synthetic launches with known truth are written in the format of the base tables and run through the UNCHANGED scripts (block B07, separate folder)."""
import os, sys, shutil, subprocess; R = "./out/newideas/planted"; shutil.rmtree(R, ignore_errors=True); os.makedirs(f"{R}/base"); os.makedirs(f"{R}/x/rows"); os.environ["NI_BASE"] = f"{R}/base"; os.environ["NI_X"] = f"{R}/x"; sys.path.insert(0, "./newideas")
from nlib import *
T0 = ms("2026-09-09 12:00:00"); S0 = 445_600_000; la, tr, rw = [], [], []
class Curve:
    def __init__(s, mid, cre): s.mid, s.c, s.vs, s.vt, s.q, s.gr = mid, cre, 30_000_000_000, 1_073_000_000_000_000, 0, None; la.append(dict(mid=mid, mint=f"m{mid}", csig=f"s{mid}", cwid=cre, ct=T0, cslot=S0, may=False, t22=True, host="h", token_name="", symbol="", uri="", gt=None, gslot=None, seed=None, trigw=None, pid=None, gsol=None, gtok=None, qsol=None, lb="B07"))
    def trade(s, w, sec, buy, sol=None, tok=None, insig=False, slot=None):
        s.q += 1; k = s.vs * s.vt
        if buy: ds = int(sol * 1e9); nvs = s.vs + ds; nvt = k // nvs + 1; dt = s.vt - nvt; s.vs, s.vt = nvs, nvt
        else: dt = int(tok); nvt = s.vt + dt; nvs = k // nvt + 1; ds = s.vs - nvs; s.vs, s.vt = nvs, nvt
        fe, cf = int(ds * .0095), int(ds * .003); tr.append(dict(mid=s.mid, seq=s.q, wid=w, t=T0 + int(sec * 1000), slot=slot or S0 + int(sec / .317), txi=s.q, b=buy, ix="buy" if buy else "sell", sol=ds, tok=dt, vs=s.vs, vt=s.vt, fee=fe, cfee=cf, fb=95, cfb=30, ok=True, insig=insig)); return dt
    def grad(s, sec): la[-1].update(gt=T0 + int(sec * 1000), gslot=S0 + int(sec / .317), seed=84.99, pid=s.mid, gsol=84_990_000_000, gtok=206_900_000_000_000, qsol=True); s.ps, s.pt = 84.99e9, 206.9e12
    def swap(s, w, sec, buy, sol=None, tok=None):
        k = s.ps * s.pt
        if buy: s.ps += sol * 1e9; n = k / s.ps; dt = s.pt - n; s.pt = n; ds = sol * 1e9
        else: dt = tok; s.pt += dt; n = k / s.pt; ds = s.ps - n; s.ps = n
        s.q += 1; rw.append(dict(pid=s.mid, slot=S0 + int(sec / .317), tx_index=s.q, t=T0 + int(sec * 1000), wid=w, buy=buy, qa=int(ds), ta=int(dt), net_sol=ds / 1e9, is_atomic=False)); return dt
E = {}
# 1 extraction: creator buys 2 SOL in the create tx, 20 outsiders buy 1 SOL each, creator dumps, outsiders sell into nothing -> ext, insider dump
c = Curve(1, 10); a = c.trade(10, 0, True, 2, insig=True); h = [c.trade(100 + i, 5 + i, True, 1) for i in range(20)]; c.trade(10, 30, False, tok=a); [c.trade(100 + i, 40 + i, False, tok=h[i]) for i in range(20)]; E[1] = dict(ext=True, dump=True)
# 2 crowd exit, creator never holds -> no ext, crowd dump
c = Curve(2, 11); h = [c.trade(200 + i, 5 + i, True, 1) for i in range(20)]; [c.trade(200 + i, 40 + i, False, tok=h[i]) for i in range(20)]; E[2] = dict(ext=False, dump=True, insd=False)
# 3 insider dump: creator bought 10 SOL in the create tx, outsiders 4 x 0.5 SOL after; creator sells everything, outsiders hold -> insider dump
c = Curve(3, 12); a = c.trade(12, 0, True, 10, insig=True); [c.trade(300 + i, 5 + i, True, .5) for i in range(4)]; c.trade(12, 60, False, tok=a); E[3] = dict(ext=True, dump=True, insd=True)
# 4 organic pump on the curve (25 outsiders x 2 SOL; price x7 from the first), no dump
c = Curve(4, 13); [c.trade(400 + i, 5 + 60 * i, True, 2) for i in range(27)]; E[4] = dict(ext=False, pump5=True, org=True, dump=False)
# 5 manufactured pump on the curve: an outsider buys 0.1, then the creator alone buys 55 SOL
c = Curve(5, 14); c.trade(500, 3, True, .1); [c.trade(14, 10 + i, True, 11) for i in range(5)]; E[5] = dict(pump5=True, org=False, dump=False)
# 6 transfer recipient: creator buys 5 SOL, a wallet that never bought sells all of it after 10 outsiders x 1 SOL -> class X, ext through provenance
c = Curve(6, 15); a = c.trade(15, 0, True, 5, insig=True); [c.trade(600 + i, 5 + i, True, 1) for i in range(10)]; c.trade(699, 40, False, tok=a); E[6] = dict(ext=True, dump=False)   # by hand: 15 SOL at the peak, 7.05 SOL left after the sale = 47% > 20%, so no dump (my first expectation, dump=True, was wrong)
# 7 instant buyout + megabuy 1,000 SOL + recipient drains -> graduated instantly, never 'organic', linked net is small against the megabuy, pool dump by insiders
c = Curve(7, 16); a = c.trade(16, 0, True, 85, insig=True); c.grad(0); m = c.swap(700, .4, True, sol=1000); [c.swap(701 + i, 5 + i, True, sol=1) for i in range(5)]; c.swap(16, 60, False, tok=a); E[7] = dict(org=False, dump=True, insd=True, ext=True)
# 8 organic graduation that holds: outsiders buy 85 SOL over an hour, pool buys, no dump
c = Curve(8, 17); [c.trade(800 + i, 30 * (i + 1), True, 1) for i in range(85)]; c.grad(3000); [c.swap(900 + i, 3100 + 60 * i, True, sol=1) for i in range(10)]; E[8] = dict(ext=False, pump5=True, org=True, dump=False)
# 9 slow decline: value falls 80% but over 3 h -> no dump by the 30-min rule
c = Curve(9, 18); h = [c.trade(1000 + i, 5 + i, True, 1) for i in range(20)]; [c.trade(1000 + i, 600 + 1200 * i, False, tok=h[i]) for i in range(20)]; E[9] = dict(ext=False, dump=False)
# 10 create-slot sniper (not in the creation transaction) earns, creator does not hold -> S class, no ext
c = Curve(10, 19); a = c.trade(1101, 0, True, 3); [c.trade(1110 + i, 5 + i, True, 1) for i in range(15)]; c.trade(1101, 25, False, tok=a); E[10] = dict(ext=False)
k = con("1GB", 2); D = pd.DataFrame(la); D["gt"] = D["gt"].astype("Int64"); D["gslot"] = D.gslot.astype("Int64"); D["pid"] = D.pid.astype("Int32"); D["trigw"] = D.trigw.astype("Int32"); D["gsol"] = D.gsol.astype("Int64"); D["gtok"] = D.gtok.astype("Int64"); D["qsol"] = D.qsol.astype("boolean"); D["seed"] = D.seed.astype(float); D.to_parquet(f"{BASE}/la.parquet"); T = pd.DataFrame(tr); T.to_parquet(f"{BASE}/tr_B07.parquet")
Rr = pd.DataFrame(rw); f0 = [os.path.basename(f) for f, (x, z) in L.ranges("swap").items() if z >= L.ts(L.WIN["B07"][0]) and x <= L.ts(L.WIN["B07"][1]) + pd.Timedelta(hours=25)]; [(Rr if i == 0 else Rr.iloc[:0]).to_parquet(f"{X}/rows/{f}") for i, f in enumerate(f0)]
pd.DataFrame({"pid": [-1], "slot": [-1], "tx_index": [-1]}).to_parquet(f"{X}/oddrows.parquet"); pd.DataFrame({"mid": [-1], "wid": [-1]}).to_parquet(f"{BASE}/boost.parquet"); pd.DataFrame({"wid": [999999], "wallet": [AG]}).to_parquet(f"{X}/wallets.parquet")
for s in ("b1_pos.py", "b2_labels.py"): subprocess.run([sys.executable, "-W", "ignore", f"{PROJ}/newideas/{s}", "B07"], check=True)
Y = pd.read_parquet(f"{BASE}/lab_B07.parquet").set_index("mid"); ok = 0; P = Log("t2_planted")
P(Y[["pnl_l", "pnl_s", "pnl_o", "xs", "ext", "pump5", "org", "dump", "insd", "no10", "dev0", "slot0"]].round(3).to_string()); P(k.execute(f"SELECT mid, g, count(*) n FROM '{BASE}/gp_B07.parquet' GROUP BY 1, 2 ORDER BY 1, 2").df().to_string(index=False))
n = 0
for m, e in E.items():
    for q, v in e.items(): n += 1; g = bool(Y.loc[m, q]) == v; ok += g; (P(f"   launch {m} {q}: expected {v}, got {Y.loc[m, q]}  <-- MISMATCH") if not g else None)
# exact PnL check: launch 1 creator and outsiders recomputed by hand from the trade list
t = T[T.mid == 1]; cre = t[t.wid == 10]; hand = (np.where(cre.b, -(cre.sol + cre.fee + cre.cfee), cre.sol - cre.fee - cre.cfee)).sum() / 1e9; P(f"creator PnL launch 1: by hand {hand:.6f}, label table {Y.loc[1, 'pnl_c']:.6f}"); P(f"PLANTED TEST: {ok} of {n} expected labels reproduced; PnL equal: {abs(hand - Y.loc[1, 'pnl_c']) < 1e-6}"); P.done()
