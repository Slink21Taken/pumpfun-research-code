#!/usr/bin/env python3
"""b3_lamports.py <blocks...> -- per-buy preset flags of idea #1 and wallet aggregates. Writes lm_<b>.parquet (wallet level) and mn_<b>.parquet (menu: wid, total in milli-SOL, n), lt_<b>.parquet (trade-level shares by rule, stage, placebo).
 A buy is PRESET if one of three totals is a multiple of 0.001 SOL (+-3 lamports) and >= 0.01 SOL: the raw amount, amount + the row's own fees, amount x 1.0125. PLACEBO: the same three rules with the grid moved by 10 fixed offsets."""
from nlib import *
OFF = [123457, 211111, 317003, 401009, 468017, 531121, 622513, 701503, 811907, 911341]
def g(x, o=0): return f"(abs(({x}) + {o} - round((({x}) + {o}) / 1e6) * 1e6) <= 3 AND ({x}) >= 1e7)"
R = {"raw": "sol", "row": "sol + fee + cfee", "x125": "sol * 1.0125"}
for b in sys.argv[1:]:
    if os.path.exists(f"{BASE}/lt_{b}.parquet"): continue
    t0 = time.time(); c = con("5GB"); ag = c.execute(f"SELECT wid FROM '{X}/wallets.parquet' WHERE wallet = '{AG}'").fetchall()[0][0]
    c.execute(f"""CREATE TABLE t AS SELECT t.mid, wid, seq, t.slot, sol, (t.slot = la.cslot) s0, t.slot - la.cslot ds, la.may, t.ix, {g(R['raw'])} r0, {g(R['row'])} r1, {g(R['x125'])} r2, CASE WHEN {g(R['row'])} THEN round((sol + fee + cfee) / 1e6) WHEN {g(R['x125'])} THEN round(sol * 1.0125 / 1e6) WHEN {g(R['raw'])} THEN round(sol / 1e6) END::BIGINT m,
        {' + '.join('(' + ' OR '.join(g(v, o) for v in R.values()) + ')::INT' for o in OFF)} pl, sol % 10 ld, left(sol::VARCHAR, 1)::INT fd, coalesce(t.wid = la.cwid, false) cre FROM '{BASE}/tr_{b}.parquet' t JOIN '{BASE}/la.parquet' la USING (mid) WHERE b AND ok AND sol >= 1e6 AND wid <> {ag} AND la.lb = '{b}'""")
    put(c, "SELECT may, CASE WHEN cre THEN '0 creator' WHEN ds = 0 THEN '1 create slot' WHEN ds <= 25 THEN '2 1-25 slots' WHEN ds <= 200 THEN '3 26-200 slots' ELSE '4 later' END stage, ix, sol < 1e7 AS tiny, ld, fd, (m IS NOT NULL) preset, count(*) n, sum(sol) / 1e9 s, sum(r0::INT) r0, sum(r1::INT) r1, sum(r2::INT) r2, sum(pl) / 10.0 pl FROM t GROUP BY ALL", f"{BASE}/lt_{b}.parquet")
    put(c, "SELECT wid, count(*) n, sum((m IS NOT NULL)::INT) np, sum((m IS NOT NULL)::INT) FILTER (hash(mid) % 2 = 0) np0, count(*) FILTER (hash(mid) % 2 = 0) n0, sum(sol) / 1e9 s, sum(sol) FILTER (m IS NOT NULL) / 1e9 sp, median(ds) mds, count(DISTINCT mid) nm, count(DISTINCT m) nmenu, count(DISTINCT sol) nsol, entropy(ld) eld FROM t WHERE sol >= 1e7 GROUP BY 1", f"{BASE}/lm_{b}.parquet")
    put(c, "SELECT wid, m, count(*) n FROM t WHERE m IS NOT NULL GROUP BY 1, 2", f"{BASE}/mn_{b}.parquet"); print(b, f"{time.time() - t0:.0f}s", flush=True); c.close()
print("b3 FINISHED", flush=True)
