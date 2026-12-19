#!/usr/bin/env python3
"""e1_learn.py -- P6 tables.  (1) kk_<b>.parquet: experience counter: every first curve buy of a (token, wallet) in ALL blocks B00-B12 incl. B06, mayhem and non-SOL tokens, k = number of this wallet's positions up to and including it, nx = time of its next position, f0 = first time the wallet is seen anywhere (curve or pool).
 (2) le_<b>.parquet: positions of wallets first seen on or after 08-19 (10 days of burn-in): abnormal 24-h return x (as in s_p2: cell = day, entry-age band, stake > 0.5 SOL; creators of the token excluded), timing against a LOCAL own clock: the holding time is exchanged only between neighbouring positions of the wallet
 (groups of 10 consecutive closed or 24-h positions, cyclic shift in random order), so a slow drift of the holding time with experience cannot look like learning. dL = log price just before the own sale - log price at first buy + holding time of the neighbour."""
from nlib import *
ALL = ["B%02d" % i for i in range(13)]
if not os.path.exists(f"{BASE}/kk_B12.parquet"):
    c = con("5GB", 3); t0 = time.time()
    for b in ALL:
        if not os.path.exists(f"{O}/../newideas4/fb_{b}.parquet"): put(c, f"SELECT wid, mid, min(t) t FROM '{BASE}/tr_{b}.parquet' WHERE b GROUP BY 1, 2", f"{O}/../newideas4/fb_{b}.parquet")
    put(c, "SELECT wid, min(f) f0 FROM (" + " UNION ALL ".join([f"SELECT wid, min(t) f FROM '{BASE}/tr_{b}.parquet' GROUP BY 1" for b in ALL] + [f"SELECT wid, min(least(coalesce(tb0, 9e15), coalesce(ptb0, 9e15), coalesce(ts0, 9e15), coalesce(pts0, 9e15)))::BIGINT f FROM '{BASE}/po_{b}.parquet' GROUP BY 1" for b in VALID]) + ") GROUP BY 1", f"{O}/../newideas4/f0.parquet")
    # the counter is built in 8 wallet shards to keep the window functions small
    F = [f"{O}/../newideas4/fb_{b}.parquet" for b in ALL]
    for s in range(8): put(c, f"SELECT a.*, f0.f0 FROM (SELECT wid, mid, t, row_number() OVER (PARTITION BY wid ORDER BY t, mid) k, count(*) OVER (PARTITION BY wid) nu, lead(t) OVER (PARTITION BY wid ORDER BY t, mid) nx FROM read_parquet({F!r}) WHERE wid % 8 = {s}) a JOIN '{O}/../newideas4/f0.parquet' f0 USING (wid) WHERE f0.f0 >= {ms('2026-08-19')}", f"{O}/../newideas4/ks_{s}.parquet", "mid")
    for b in VALID: A, Z = c.execute(f"SELECT min(mid), max(mid) FROM '{BASE}/la.parquet' WHERE lb = '{b}'").fetchall()[0]; put(c, f"SELECT * FROM read_parquet({[f'{O}/../newideas4/ks_{s}.parquet' for s in range(8)]!r}) WHERE mid BETWEEN {A} AND {Z}", f"{BASE}/kk_{b}.parquet", "mid")
    print("counter", f"{time.time() - t0:.0f}s", flush=True); c.close()
for b in VALID[2:]:
    if os.path.exists(f"{BASE}/le_{b}.parquet"): continue
    c = con("5GB", 3); t0 = time.time()
    c.execute(f"CREATE TABLE q AS SELECT wid, mid, t, slot, ds, r, buy, hold, role, x, w300 FROM (SELECT *, least(greatest((cash + mk) / buy, -1), 10) r, least(greatest((cash + mk) / buy, -1), 10) - avg(least(greatest((cash + mk) / buy, -1), 10)) OVER (PARTITION BY d, ab, big) x FROM (SELECT * EXCLUDE (r), (t // 86400000) d, CASE WHEN ds = 0 THEN 0 WHEN ds <= 2 THEN 1 WHEN ds <= 25 THEN 2 WHEN ds <= 200 THEN 3 WHEN ds <= 2000 THEN 4 ELSE 5 END ab, buy > .5 big FROM '{BASE}/rl_{b}.parquet' WHERE role NOT IN ('a creator', 'g pool only') AND NOT xfer AND buy >= .01))")
    c.execute(f"CREATE TABLE a AS SELECT q.*, kk.k, kk.nu, kk.nx, kk.f0 FROM q JOIN '{BASE}/kk_{b}.parquet' kk USING (wid, mid)"); c.execute("DROP TABLE q")
    c.execute(f"CREATE TABLE e AS SELECT e.wid, e.mid, e.tb0, e.ts0, e.ts0 - e.tb0 hd, e.lb, e.le, (e.lx IS NULL) nosale, kk.k, (row_number() OVER (PARTITION BY e.wid ORDER BY kk.k) - 1) // 10 gr FROM '{BASE}/ex_{b}.parquet' e JOIN '{BASE}/kk_{b}.parquet' kk USING (wid, mid)")
    c.execute("CREATE TABLE e2 AS SELECT *, coalesce(lead(hd) OVER w, first_value(hd) OVER w) hq, count(*) OVER (PARTITION BY wid, gr) ng FROM e WINDOW w AS (PARTITION BY wid, gr ORDER BY hash(mid, 7) ROWS BETWEEN UNBOUNDED PRECEDING AND UNBOUNDED FOLLOWING)"); c.execute("DROP TABLE e")
    c.execute(f"CREATE TABLE px AS SELECT mid, t, ln(p) l FROM '{BASE}/px_{b}.parquet'"); c.execute("CREATE TABLE e3 AS SELECT e2.*, px.l lq FROM e2 ASOF LEFT JOIN px ON px.mid = e2.mid AND px.t < e2.tb0 + e2.hq WHERE ng >= 3"); c.execute("DROP TABLE px")
    put(c, "SELECT a.*, e3.lb - e3.lq dL, e3.lq - e3.le clockL, e3.hd, e3.nosale FROM a LEFT JOIN e3 USING (wid, mid)", f"{BASE}/le_{b}.parquet", "wid, k"); n = c.execute(f"SELECT count(*), count(DISTINCT wid), avg((dL IS NOT NULL)::INT) FROM '{BASE}/le_{b}.parquet'").fetchall()[0]; print(b, f"positions {n[0]:,} wallets {n[1]:,} with timing {n[2]:.3f}", f"{time.time() - t0:.0f}s", flush=True); c.close()
print("e1 FINISHED", flush=True)
