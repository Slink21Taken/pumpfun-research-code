#!/usr/bin/env python3
"""b9_pool.py <blocks...> -- pools of SOL-quoted graduates that graduated inside the block (by graduation time), 24 h after graduation. gd_<b>.parquet: one row per pool with covariates known at graduation + 5 slots and survival times; mh_<b>.parquet: 128-hash MinHash signature of the traders of every pool with >= 300 traders."""
from nlib import *
H24 = 86_400_000
for b in sys.argv[1:]:
    if os.path.exists(f"{BASE}/mh_{b}.parquet"): continue
    t0 = time.time(); c = con("5GB"); a, z = bw(b); c.execute(f"CREATE TABLE g AS SELECT mid, pid, cwid, ct, cslot, \"gt\" g, gslot, gsol::DOUBLE gsol, gtok::DOUBLE gtok, may, trigw, seed, lb FROM '{BASE}/la.parquet' WHERE pid IS NOT NULL AND qsol AND \"gt\" >= {a} AND \"gt\" < {z} AND \"gt\" + {H24} <= {END_MS}")
    rf = [f"{X}/rows/{os.path.basename(f)}" for f, (x, y) in L.ranges("swap").items() if y >= L.ts(L.WIN[b][0]) and x <= L.ts(L.WIN[b][1]) + pd.Timedelta(hours=25)]; lo, hi = c.execute("SELECT min(pid), max(pid) FROM g").fetchall()[0]
    c.execute(f"CREATE TABLE r AS SELECT g.mid, r.slot - g.gslot ds, coalesce(r.tx_index, 0) x, r.t - g.g dt, r.wid, r.buy, r.qa::DOUBLE / 1e9 q, r.ta::DOUBLE ta FROM read_parquet({rf!r}) r JOIN g USING (pid) WHERE r.pid BETWEEN {lo} AND {hi} AND r.t <= g.g + {H24} AND r.ta > 0 AND r.qa > 0")
    # curve holders at graduation
    tr = [f"{BASE}/tr_{q}.parquet" for q in ["B00"] + BL if q <= b and os.path.exists(f"{BASE}/tr_{q}.parquet")]; c.execute(f"CREATE TABLE h AS SELECT t.mid, t.wid, sum(CASE WHEN b THEN tok ELSE -tok END)::DOUBLE hd, count(*) FILTER (WHERE b) nb FROM read_parquet({tr[-3:]!r}) t JOIN g USING (mid) WHERE t.ok GROUP BY 1, 2")
    c.execute("CREATE TABLE hh AS SELECT h.mid, count(*) FILTER (WHERE nb > 0) curve_buyers, sum(hd) FILTER (WHERE hd > 0) tot, max(hd) mx, sum(hd) FILTER (WHERE wid = g.cwid AND hd > 0) cre, sum(hd * hd) FILTER (WHERE hd > 0) h2 FROM h JOIN g USING (mid) GROUP BY 1")
    c.execute("CREATE TABLE p AS SELECT mid, ds, max(dt) dt, arg_max(q * 1e9 / ta, x) pr FROM r WHERE q >= .001 GROUP BY 1, 2")
    c.execute("CREATE TABLE e AS SELECT mid, max(q) FILTER (WHERE buy AND ds <= 5) mega, sum(q) FILTER (WHERE buy AND ds <= 5) b5, count(DISTINCT wid) ntr, count(*) nsw, sum(q) vol, max(dt) last, count(DISTINCT wid) FILTER (WHERE dt <= 600000) ntr10 FROM r GROUP BY 1")
    c.execute("CREATE TABLE s AS SELECT p.mid, min(dt) FILTER (WHERE pr < .1 * g.gsol / g.gtok) td10, min(dt) FILTER (WHERE pr < .5 * g.gsol / g.gtok) td50, max(pr) / any_value(g.gsol / g.gtok) pk, arg_max(pr, ds) / any_value(g.gsol / g.gtok) p24, arg_max(pr, ds) FILTER (WHERE dt <= 3600000) / any_value(g.gsol / g.gtok) p1h FROM p JOIN g USING (mid) GROUP BY 1")
    mk = MASKTAB(); c.register("mb", mk)
    put(c, f"SELECT g.*, hh.* EXCLUDE (mid), e.* EXCLUDE (mid), s.* EXCLUDE (mid), {MSKSQL('g.gslot')} msk FROM g LEFT JOIN hh USING (mid) LEFT JOIN e USING (mid) LEFT JOIN s USING (mid)", f"{BASE}/gd_{b}.parquet", "mid")
    c.execute("CREATE TABLE w AS SELECT DISTINCT mid, wid FROM r WHERE mid IN (SELECT mid FROM e WHERE ntr >= 300)")
    put(c, "SELECT mid, count(*) n, " + ", ".join(f"min(hash(wid, {k + 1000})) h{k}" for k in range(128)) + " FROM w GROUP BY 1", f"{BASE}/mh_{b}.parquet")
    print(b, c.execute(f"SELECT count(*), sum(may::INT), sum((ntr >= 300)::INT), sum((tot IS NULL)::INT) FROM '{BASE}/gd_{b}.parquet'").fetchall(), f"{time.time() - t0:.0f}s", flush=True); c.close()
print("b9 FINISHED", flush=True)
