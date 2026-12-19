#!/usr/bin/env python3
"""t5_checks.py -- independent recomputation (pandas, different logic) of the Part IV tables for random rows: crowding counts and copy classes (c1_panel), experience counter and timing (e1_learn), app label against the raw transaction (b11_cli), forward prices (i4_base). Also the composition of the old label 675kPX9M."""
from nlib import *; import json
P = L.Log(f"{PROJ}/out/newideas4/t5_checks.txt"); c = con("1500MB", 2); rng = np.random.default_rng(5); bad = 0
# 1 crowding + copy class, B04
l = c.execute(f"SELECT la.mid, ct, coalesce(lw, cwid) lw, token_name a, symbol z FROM '{BASE}/la.parquet' la LEFT JOIN '{BASE}/ln.parquet' USING (mid) WHERE NOT may AND lb IN ('B03', 'B04', 'B05') ORDER BY ct").df(); import re
nk = lambda a, z: "".join(ch for ch in (a if isinstance(a, str) else "") if ch.isalnum()) .lower() + "|" + "".join(ch for ch in (z if isinstance(z, str) else "") if ch.isalnum()).lower()
l["k"] = [nk(a, z) for a, z in zip(l.a, l.z)]; w = c.execute(f"SELECT * FROM '{BASE}/cw_B04.parquet'").df(); s = w.sample(300, random_state=1); s = pd.concat([s, w[w.cp == "hot"].sample(60, random_state=2), w[w.cp == "early"].sample(40, random_state=3)]); li = l.set_index("mid"); e = dict(n0=0, s0=0, f60=0, b60=0, p20=0, cp=0); n_cp = 0
ob = {}
def buyers(m):
    if m not in ob: lb = "B04" if c.execute(f"SELECT count(*) FROM '{BASE}/lab_B04.parquet' WHERE mid = {m}").fetchall()[0][0] else "B03"; ob[m] = np.sort(c.execute(f"SELECT least(coalesce(tb0, 9e15), coalesce(ptb0, 9e15)) t FROM '{BASE}/po_{lb}.parquet' p JOIN '{BASE}/gp_{lb}.parquet' g USING (mid, wid) WHERE mid = {m} AND g = 'O' AND nbc + nbp > 0").df().t.to_numpy())
    return ob[m]
ct = l.ct.to_numpy()
for r in s.itertuples():
    q = l.iloc[np.searchsorted(ct, r.ct - 21600000 - 1):np.searchsorted(ct, r.ct + 1300000)]; sm = q[q.ct // 60000 == r.ct // 60000]; e["n0"] += (sm.lw != r.lw).sum() != r.n0; e["s0"] += (sm.lw == r.lw).sum() - 1 != r.s0; o = q[q.lw != r.lw]; e["f60"] += ((o.ct > r.ct) & (o.ct <= r.ct + 60000)).sum() != r.f60; e["b60"] += ((o.ct < r.ct) & (o.ct >= r.ct - 60000)).sum() != r.b60; e["p20"] += ((o.ct // 60000) == r.ct // 60000 + 20).sum() != (0 if pd.isna(r.n_p20) else r.n_p20)
    k = li.k[r.mid]
    if len(k) > 4 and n_cp < 250:
        n_cp += 1; h = q[(q.k == k) & (q.ct < r.ct) & (q.ct >= r.ct - 21600000)]; oh = h[h.lw != r.lw]; cl = "new" if len(h) == 0 else "self"
        if len(oh): t = [buyers(int(m)) for m in oh.mid]; cl = "hot" if any((x <= r.ct).sum() >= 100 for x in t) else "early" if any(len(x) >= 100 for x in t) else "cold"
        e["cp"] += cl != r.cp
P(f"c1_panel: {len(s)} launches; disagreements {e} (copy class on {n_cp})"); bad += sum(v > 2 for v in e.values())
# 2 experience counter
k = c.execute(f"SELECT wid, mid, t, k, f0 FROM '{BASE}/kk_B05.parquet' USING SAMPLE reservoir(40 ROWS) REPEATABLE (3)").df(); trs = [f"{BASE}/tr_B{i:02d}.parquet" for i in range(6)]; x = c.execute(f"SELECT wid, mid, min(t) t FROM read_parquet({trs!r}) WHERE b AND wid IN ({','.join(map(str, k.wid))}) GROUP BY 1, 2").df(); d = sum(((x.wid == r.wid) & ((x.t < r.t) | ((x.t == r.t) & (x.mid <= r.mid)))).sum() != r.k for r in k.itertuples()); P(f"experience counter: {len(k)} positions, {d} disagreements"); bad += d > 0
# 3 forward prices of ap_B07 from raw curve trades (tokens that never graduated)
a = c.execute(f"SELECT ap.* FROM '{BASE}/ap_B07.parquet' ap JOIN '{BASE}/la.parquet' la USING (mid) WHERE la.\"gt\" IS NULL USING SAMPLE reservoir(150 ROWS) REPEATABLE (4)").df(); T = c.execute(f"SELECT mid, slot, t, seq, vs::DOUBLE / vt p FROM '{BASE}/tr_B07.parquet' WHERE ok AND mid IN ({','.join(map(str, a.mid.unique()))}) ORDER BY mid, seq").df(); g = dict(tuple(T.groupby("mid"))); dd = [0, 0]
for r in a.itertuples(): q = g[r.mid]; dd[0] += abs(q[q.slot <= r.slot].p.iloc[-1] / r.pe - 1) > 1e-9; sl = q.groupby("slot").agg(t=("t", "max"), p=("p", "last")); dd[1] += abs(sl[sl.t <= r.t + 60000].p.iloc[-1] / r.p60 - 1) > 1e-9 if (sl.t <= r.t + 60000).any() else 0
P(f"forward prices: 150 buys; wrong end-of-slot {dd[0]}, wrong 60-s price {dd[1]}"); bad += sum(dd) > 3
# 4 label against the chain: the sampled transactions must call the labelled program
import sys as _s; _s.path.insert(0, f"{PROJ}/todo_diag"); import rpc_lib as R; S = pd.read_parquet(f"{PROJ}/out/newideas4/n4_sample.parquet"); S = S[~S.lab.str.startswith("d:") & (S.lab != "DIRECT")]; ok = nn = 0
for r in S.itertuples():
    t = R.get_tx(r.signature).get("result")
    if not t: continue
    nn += 1; tl = t["transaction"]["message"]["instructions"]; pf = "6EF8rrecthR5Dkzon8Nwu78hRvfCKubJ14M5uBEwF6P"; ok += any(tl[x["index"]]["programId"][:12] == r.lab and any(y["programId"] == pf for y in x["instructions"]) for x in t["meta"]["innerInstructions"])
P(f"label on chain: in {ok} of {nn} sampled transactions the labelled program calls pump.fun"); bad += ok < .98 * nn
z = c.execute(f"SELECT c.par, count(*) n FROM '{BASE}/tx_B07.parquet' x JOIN '{BASE}/cl_B07.parquet' c USING (mid, seq) WHERE x.cli = '675kPX9M' GROUP BY 1 ORDER BY 2 DESC").df(); P("old label 675kPX9M (Raydium) by calling program:", {p: round(v, 3) for p, v in zip(z.par[:4], z.n[:4] / z.n.sum())}); P("CHECKS", "PASS" if not bad else f"{bad} PROBLEMS")
