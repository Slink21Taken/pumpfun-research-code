#!/usr/bin/env python3
"""b5_px.py <blocks...> -- px_<b>.parquet: last price per (mint, slot), curve then PumpSwap, up to 24 h after creation and 24 h after graduation (mid, slot, t ms, p, r = SOL in the curve or NULL, pool); en_<b>.parquet: first curve buy of every (mid, wid): paid price incl. fees, order inside the slot, earlier buyers, curve position, prices 60 / 300 / 900 s later."""
from nlib import *
H24 = 86_400_000
for b in sys.argv[1:]:
    if os.path.exists(f"{BASE}/en_{b}.parquet"): continue
    t0 = time.time(); c = con("5GB"); c.execute(f"CREATE TABLE la AS SELECT * FROM '{BASE}/la.parquet' WHERE lb = '{b}'"); TR = f"'{BASE}/tr_{b}.parquet'"; lo, hi = c.execute("SELECT min(pid), max(pid) FROM la").fetchall()[0]
    tg = c.execute('SELECT max("gt") FROM la').fetchall()[0][0]; rf = [f"{X}/rows/{os.path.basename(f)}" for f, (a, z) in L.ranges("swap").items() if z >= L.ts(L.WIN[b][0]) and a <= pd.Timestamp(tg, unit="ms", tz="UTC") + pd.Timedelta(hours=25)]
    put(c, f"""SELECT mid, slot, max(t.t) t, arg_max(vs::DOUBLE / vt, seq) p, (arg_max(vs, seq) / 1e9 - 30)::FLOAT r, false pool FROM {TR} t JOIN la USING (mid) WHERE ok AND (t.t <= la.ct + {H24} OR t.t <= la.gt) AND (la.gslot IS NULL OR t.slot <= la.gslot) GROUP BY 1, 2
        UNION ALL SELECT mid, r.slot, max(r.t), arg_max(qa::DOUBLE / ta, tx_index), NULL, true FROM read_parquet({rf!r}) r JOIN la USING (pid) WHERE la.qsol AND r.pid BETWEEN {lo} AND {hi} AND r.t <= greatest(la.ct, la.gt) + {H24} AND ta > 0 AND qa >= 1e6 AND r.slot > la.gslot GROUP BY 1, 2""", f"{BASE}/px_{b}.parquet", "mid, slot")
    c.execute(f"CREATE TABLE px AS SELECT mid, t, slot, p FROM '{BASE}/px_{b}.parquet'")
    c.execute(f"""CREATE TABLE e AS SELECT t.mid, t.wid, t.seq, t.t, t.slot, t.txi, (t.sol + t.fee + t.cfee)::DOUBLE / t.tok paid, t.sol / 1e9 sol, t.vs / 1e9 - 30 r, ks, nks FROM (SELECT *, row_number() OVER (PARTITION BY mid, slot ORDER BY seq) ks, count(*) OVER (PARTITION BY mid, slot) nks FROM {TR} WHERE b AND ok AND tok > 0) t JOIN '{BASE}/po_{b}.parquet' p ON p.mid = t.mid AND p.wid = t.wid AND p.q0 = t.seq""")
    put(c, f"""WITH a AS (SELECT e.*, row_number() OVER (PARTITION BY mid ORDER BY seq) rk FROM e), b1 AS (SELECT a.*, x.p p60 FROM a ASOF LEFT JOIN px x ON x.mid = a.mid AND x.t <= a.t + 60000), b2 AS (SELECT b1.*, x.p p300 FROM b1 ASOF LEFT JOIN px x ON x.mid = b1.mid AND x.t <= b1.t + 300000) SELECT b2.*, x.p p900 FROM b2 ASOF LEFT JOIN px x ON x.mid = b2.mid AND x.t <= b2.t + 900000""", f"{BASE}/en_{b}.parquet", "mid, seq")
    print(b, "px rows", f"{c.execute('SELECT count(*) FROM px').fetchall()[0][0]:,}", "entries", f"{c.execute('SELECT count(*) FROM e').fetchall()[0][0]:,}", f"{time.time() - t0:.0f}s {os.path.getsize(f'{BASE}/px_{b}.parquet') / 1e9:.2f} GB", flush=True); c.close()
print("b5 FINISHED", flush=True)
