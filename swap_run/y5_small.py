#!/usr/bin/env python3
"""y5_small.py -- last three items of 20.11: (a) W1 follow-up: are the curve swaps missing from the trade table whole-slot losses? (b) C22: what do the receivers of #21's on-curve fan-out wallets do? (c) X4: how much of the pool-leg money sits in the top 10 tokens?"""
import sys, glob, shutil; sys.path.insert(0, "./swap_run"); sys.path.insert(0, "./improvements_diag"); from i_lib import *; import imp_curve
P = L.Log(f"{O}/y5_small.txt"); c = con("4GB"); pd.set_option("display.width", 300); Q = lambda s: c.execute(s).df()
imp_curve.CACHE = f"{X}/addr_oncurve_y5.parquet"; os.path.exists(imp_curve.CACHE) or shutil.copy(f"{L.PROJ}/out/validation/addr_oncurve_val15.parquet", imp_curve.CACHE)
R = []
for b in B:
    t0, t1 = L.WIN[b]; tf = L.files("trade", t0, t1); w = f"block_time BETWEEN TIMESTAMPTZ '{t0}' AND TIMESTAMPTZ '{t1}'"
    c.execute(f"CREATE OR REPLACE TABLE u AS SELECT DISTINCT signature, mint, slot, block_time FROM read_parquet('{X}/all/pf_unmatched/*.parquet') WHERE {w}"); c.execute(f"CREATE OR REPLACE TABLE sl AS SELECT DISTINCT slot FROM read_parquet({tf!r}) WHERE slot IN (SELECT slot FROM u)")
    n = c.execute(f"SELECT count(*) FROM read_parquet({tf!r}) WHERE {w}").fetchall()[0][0]; R.append(Q(f"SELECT '{b}' b, {n} trade_rows, count(*) extra, count(*) / {n} extra_vs_trade, avg((sl.slot IS NULL)::INT) in_slots_without_any_trade_row FROM u LEFT JOIN sl USING (slot)"))
P("(a) curve trades found only in the swap table:\n" + pd.concat(R).round(5).to_string(index=False))
c.execute(f"CREATE TABLE wa AS SELECT wid, wallet FROM {WAL}"); c.execute(f"CREATE TABLE wh AS SELECT wid, min(h) h0, max(h) h1, sum(n) n FROM read_parquet('{X}/whour/*.parquet') GROUP BY 1")
BLK = pd.Timedelta(hours=19.65); W = [("SEP-T", L.ts("2026-09-07 16:30:00"))] + [(f"AUG-{k + 1}", L.ts("2026-08-16") + k * BLK) for k in range(6)]; OT = sorted(glob.glob(f"{L.ROOT}/*/other/*.parquet")); R = []
for nme, t0 in W:
    t1 = min(t0 + BLK, L.ts("2026-09-08 12:09:00")) if nme == "SEP-T" else t0 + BLK
    c.execute(f"CREATE OR REPLACE TABLE tr AS SELECT DISTINCT ON (payload_hash) from_wallet f, to_wallet t, block_time bt FROM read_parquet({OT!r}) WHERE block_time BETWEEN TIMESTAMPTZ '{t0}' AND TIMESTAMPTZ '{t1}' AND from_wallet <> to_wallet")
    c.execute("CREATE OR REPLACE TABLE hub AS SELECT w FROM (SELECT f w, t cp FROM tr UNION ALL SELECT t, f FROM tr) GROUP BY w HAVING count(DISTINCT cp) >= 100"); c.execute("CREATE OR REPLACE TABLE t2 AS SELECT * FROM tr WHERE f NOT IN (SELECT w FROM hub) AND t NOT IN (SELECT w FROM hub)")
    r = [x[0] for x in c.execute("SELECT f FROM t2 GROUP BY 1 HAVING count(DISTINCT t) >= 50").fetchall()]; oc = imp_curve.oncurve_map(r, nproc=3); on = pd.DataFrame({"f": [x for x in r if oc.get(x) is True or oc.get(x) == True]}); c.execute("SELECT 1").fetchall(); c.register("onv", on); c.execute("CREATE OR REPLACE TABLE ro AS SELECT * FROM onv")
    R.append(Q(f"""WITH k AS (SELECT t2.f, t2.t, (epoch(min(bt)) // 3600)::INT h FROM t2 JOIN ro USING (f) GROUP BY 1, 2), a AS (SELECT k.*, wh.h0, wh.n FROM k LEFT JOIN wa ON wa.wallet = k.t LEFT JOIN wh USING (wid))
        SELECT '{nme}' w, count(DISTINCT f) senders, count(*) receivers, avg((h0 IS NOT NULL)::INT) ever_swap, avg(coalesce(h0 >= h, false)::INT) first_swap_after, avg(coalesce(h0 < h, false)::INT) already_active, median(n) med_swaps FROM a"""))
P("\n(b) receivers of #21's on-curve fan-out wallets (>= 50 receivers, hubs out):\n" + pd.concat(R).round(3).to_string(index=False))
sc = [r[0] for r in c.execute(f"DESCRIBE SELECT * FROM read_parquet('{X}/ledger/pool_*.parquet')").fetchall()]; P("\nledger columns", sc)
P("FINISHED")
