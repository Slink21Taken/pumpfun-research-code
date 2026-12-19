#!/usr/bin/env python3
"""b6_follow.py <blocks...> -- follower test of P14. First curve buys later than 25 slots after creation. K(f, l) = tokens in which f's first buy lies 1-3 slots after l's. Null: f's buy replaced by a random other first buyer (> 25 slots) of the same token: expected = sum over the tokens both bought of
 (other first buyers within 1-3 slots after l) / (other first buyers). VALIDATED pair: K >= 5, K >= 3 x expected, Poisson P(>= K) < 1e-6. PLACEBO: the same after shuffling the buy slots among the first buyers of a token (> 25 slots). Writes fp_<b>.parquet (f, l, k, e)."""
from nlib import *; from scipy import stats
for b in sys.argv[1:]:
    t0 = time.time(); c = con("5GB"); ag = c.execute(f"SELECT wid FROM '{X}/wallets.parquet' WHERE wallet = '{AG}'").fetchall()[0][0]
    c.execute(f"CREATE TABLE f0 AS SELECT e.mid, e.wid, e.slot FROM '{BASE}/en_{b}.parquet' e JOIN '{BASE}/la.parquet' la USING (mid) WHERE e.slot > la.cslot + 25 AND e.wid <> {ag}"); c.execute("SELECT setseed(.42)")
    c.execute("CREATE TABLE f1 AS SELECT a.mid, a.wid, b.slot FROM (SELECT *, row_number() OVER (PARTITION BY mid ORDER BY hash(wid, mid, 42)) i FROM f0) a JOIN (SELECT *, row_number() OVER (PARTITION BY mid ORDER BY slot, wid) i FROM f0) b USING (mid, i)")
    for nm, T in (("real", "f0"), ("placebo", "f1")):
        c.execute(f"CREATE OR REPLACE TABLE k AS SELECT a.wid f, l.wid l, count(*) k FROM {T} a JOIN {T} l ON l.mid = a.mid AND l.slot >= a.slot - 3 AND l.slot <= a.slot - 1 WHERE a.wid <> l.wid GROUP BY 1, 2 HAVING count(*) >= 5")
        c.execute(f"CREATE OR REPLACE TABLE ls AS SELECT l.mid, l.wid, (SELECT 0) z, n.n, l.slot FROM {T} l JOIN (SELECT mid, count(*) n FROM {T} GROUP BY 1) n USING (mid) WHERE l.wid IN (SELECT DISTINCT l FROM k)")
        c.execute(f"CREATE OR REPLACE TABLE lw AS SELECT ls.mid, ls.wid, any_value(ls.n) n, any_value(ls.slot) slot, count(a.wid) w FROM ls LEFT JOIN {T} a ON a.mid = ls.mid AND a.slot > ls.slot AND a.slot <= ls.slot + 3 GROUP BY 1, 2")
        D = c.execute(f"SELECT k.f, k.l, any_value(k.k) k, sum((w.w - (a.slot > w.slot AND a.slot <= w.slot + 3)::INT) / greatest(w.n - 2, 1)) e, count(*) nboth FROM k JOIN {T} a ON a.wid = k.f JOIN lw w ON w.wid = k.l AND w.mid = a.mid GROUP BY 1, 2").df(); D["p"] = stats.poisson.sf(D.k - 1, D.e.clip(lower=1e-9)); V = D[(D.k >= 3 * D.e) & (D.p < 1e-6)]
        print(f"{b} {nm}: candidate pairs (K >= 5) {len(D):,}; validated {len(V):,}; followers {V.f.nunique():,}, leaders {V.l.nunique():,}; median K {V.k.median()}, median K / expected {(V.k / V.e.clip(lower=1e-9)).median():.1f}; {time.time() - t0:.0f}s", flush=True)
        if nm == "real": V.to_parquet(f"{BASE}/fp_{b}.parquet")
    c.close()
print("b6 FINISHED", flush=True)
