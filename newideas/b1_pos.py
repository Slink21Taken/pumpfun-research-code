#!/usr/bin/env python3
"""b1_pos.py <blocks...> -- positions and launch states, 24 h after creation. No study outcome is printed. Writes per block
 po_<b>.parquet  one row per (mid, wid): curve legs and PumpSwap legs with fees (curve: fees on top, as in f1_ledger; pool buys x 1.0102), first buy slot / time / order, first and last sell, flags cre (creator), itx (bought in the creation transaction),
                 cs (bought in the creation slot), ag (mayhem agent), mega (single pool buy >= 300 SOL within 5 slots after graduation), mk = executable value of the tokens left at 24 h (own sale into curve / pool, fees off; in pools with a boost vault 17.5845 SOL of the pricing reserve are virtual and can never be paid out, x_boost3 / x_seed2)
 st_<b>.parquet  one row per launch: zr (non-SOL / zero reserves), number of curve rows, curve state at 24 h, pool price at 24 h"""
from nlib import *
H24 = 86_400_000
for b in sys.argv[1:]:
    if os.path.exists(f"{BASE}/po_{b}.parquet"): continue
    t0 = time.time(); c = con("5GB"); c.execute(f"CREATE TABLE la AS SELECT * FROM '{BASE}/la.parquet' WHERE lb = '{b}'"); TR = f"'{BASE}/tr_{b}.parquet'"
    c.execute(f"CREATE TABLE zr AS SELECT mid, bool_and(NOT ok) z, count(*) n20 FROM {TR} WHERE seq <= 20 GROUP BY 1")
    c.execute(f"""CREATE TABLE cv AS SELECT t.mid, t.wid, min(t.t) FILTER (WHERE b) tb0, min(t.slot) FILTER (WHERE b) s0, min(t.seq) FILTER (WHERE b) q0, min(t.t) FILTER (WHERE NOT b) ts0, max(t.t) FILTER (WHERE NOT b) ts1, max(t.t) FILTER (WHERE b) tb1, count(*) FILTER (WHERE b)::INTEGER nbc, count(*) FILTER (WHERE NOT b)::INTEGER nsc,
        coalesce(sum(t.sol + t.fee + t.cfee) FILTER (WHERE b), 0)::DOUBLE cc, coalesce(sum(t.tok) FILTER (WHERE b), 0)::DOUBLE tbc, coalesce(sum(t.sol - t.fee - t.cfee) FILTER (WHERE NOT b), 0)::DOUBLE prc, coalesce(sum(t.tok) FILTER (WHERE NOT b), 0)::DOUBLE tsc, sum(t.fee)::DOUBLE fee, sum(t.cfee)::DOUBLE cfee,
        bool_or(t.insig AND b) itx, bool_or(t.slot = la.cslot AND b) cs FROM {TR} t JOIN la USING (mid) WHERE t.ok AND t.t <= la.ct + {H24} GROUP BY 1, 2""")
    c.execute(f"CREATE TABLE sc AS SELECT mid, max(seq) lq, arg_max(vs, seq)::DOUBLE vs, arg_max(vt, seq)::DOUBLE vt, count(*) n_curve, max(t.t) tlast FROM {TR} t JOIN la USING (mid) WHERE t.ok AND t.t <= la.ct + {H24} GROUP BY 1")
    rf = []   # extract files overlapping the block + 24 h
    for f, (a, z) in L.ranges("swap").items():
        if z >= L.ts(L.WIN[b][0]) and a <= L.ts(L.WIN[b][1]) + pd.Timedelta(hours=25): rf.append(f"{X}/rows/{os.path.basename(f)}")
    c.execute(f"CREATE TABLE od AS SELECT DISTINCT pid, slot, tx_index FROM '{X}/oddrows.parquet'"); c.execute("CREATE TABLE pp AS SELECT pid, mid, ct, gt, gslot, gsol::DOUBLE gsol, gtok::DOUBLE gtok FROM la WHERE pid IS NOT NULL AND qsol"); lo, hi = c.execute("SELECT min(pid), max(pid) FROM pp").fetchall()[0]
    P1 = f"(SELECT r.*, pp.mid, pp.gslot FROM read_parquet({rf!r}) r JOIN pp USING (pid) WHERE r.pid BETWEEN {lo} AND {hi} AND r.t <= pp.ct + {H24} AND r.ta > 0 AND r.qa > 0 AND NOT EXISTS (SELECT 1 FROM od WHERE od.pid = r.pid AND od.slot = r.slot AND od.tx_index = r.tx_index))"
    c.execute(f"""CREATE TABLE pv AS SELECT mid, wid, min(t) FILTER (WHERE buy) ptb0, min(slot) FILTER (WHERE buy) ps0, min(t) FILTER (WHERE NOT buy) pts0, max(t) FILTER (WHERE NOT buy) pts1, count(*) FILTER (WHERE buy)::INTEGER nbp, count(*) FILTER (WHERE NOT buy)::INTEGER nsp, coalesce(sum(qa) FILTER (WHERE buy), 0)::DOUBLE * 1.0102 cp, coalesce(sum(ta) FILTER (WHERE buy), 0)::DOUBLE tbp,
        coalesce(sum(qa) FILTER (WHERE NOT buy), 0)::DOUBLE prp, coalesce(sum(ta) FILTER (WHERE NOT buy), 0)::DOUBLE tsp, coalesce(bool_or(buy AND qa >= 300e9 AND slot <= gslot + 5), false) mega FROM {P1} GROUP BY 1, 2""")
    c.execute(f"CREATE TABLE sp AS SELECT mid, arg_max(qa::DOUBLE / ta, (slot, tx_index)) FILTER (WHERE qa >= 1e6) pp24, count(*) n_pool, max(t) ptlast FROM {P1} GROUP BY 1")
    put(c, "SELECT la.mid, coalesce(zr.z, true) zr, coalesce(sc.n_curve, 0) n_curve, sc.vs, sc.vt, sp.pp24, coalesce(sp.n_pool, 0) n_pool, sc.tlast, sp.ptlast FROM la LEFT JOIN zr USING (mid) LEFT JOIN sc USING (mid) LEFT JOIN sp USING (mid)", f"{BASE}/st_{b}.parquet", "mid")
    agw = c.execute(f"SELECT wid FROM '{X}/wallets.parquet' WHERE wallet = '{AG}'").fetchall()[0][0]
    put(c, f"""WITH j AS (SELECT coalesce(cv.mid, pv.mid) mid, coalesce(cv.wid, pv.wid) wid, cv.* EXCLUDE (mid, wid), pv.* EXCLUDE (mid, wid) FROM cv FULL JOIN pv ON pv.mid = cv.mid AND pv.wid = cv.wid),
        k AS (SELECT j.mid, j.wid, tb0, s0, q0, ts0, ts1, tb1, coalesce(nbc, 0) nbc, coalesce(nsc, 0) nsc, coalesce(cc, 0) cc, coalesce(tbc, 0) tbc, coalesce(prc, 0) prc, coalesce(tsc, 0) tsc, coalesce(fee, 0) fee, coalesce(cfee, 0) cfee, ptb0, ps0, pts0, pts1, coalesce(nbp, 0) nbp, coalesce(nsp, 0) nsp, coalesce(cp, 0) cp, coalesce(tbp, 0) tbp,
          coalesce(prp, 0) prp, coalesce(tsp, 0) tsp, coalesce(mega, false) mega, coalesce(itx, false) itx, coalesce(cs, false) cs, coalesce(j.wid = la.cwid, false) cre, (j.wid = {agw}) ag, greatest(coalesce(tbc, 0) + coalesce(tbp, 0) - coalesce(tsc, 0) - coalesce(tsp, 0), 0) hold, (la.gt IS NOT NULL AND la.gt <= la.ct + {H24}) gr, la.gsol::DOUBLE * la.gtok kk, CASE WHEN NOT la.may AND la.gsol BETWEEN 84e9 AND 86e9 THEN 17.5845e9 ELSE 0 END vv, s.vs, s.vt, s.pp24 FROM j JOIN la USING (mid) LEFT JOIN '{BASE}/st_{b}.parquet' s USING (mid))
        SELECT * EXCLUDE (vs, vt, pp24, kk, vv, gr), CASE WHEN hold <= 0 THEN 0 WHEN gr THEN coalesce(0.9875 * least(sqrt(kk * pp24) * hold / (sqrt(kk / pp24) + hold), greatest(sqrt(kk * pp24) - vv, 0)), 0) ELSE coalesce(0.9875 * least(vs * hold / (vt + hold), greatest(vs - 30e9, 0)), 0) END mk FROM k""", f"{BASE}/po_{b}.parquet", "mid")
    n = c.execute(f"SELECT count(*), count(DISTINCT mid), count(DISTINCT wid) FROM '{BASE}/po_{b}.parquet'").fetchall()[0]; print(f"{b}: positions {n[0]:,} mints {n[1]:,} wallets {n[2]:,}; pool files {len(rf)}; {time.time() - t0:.0f}s", flush=True); c.close()
print("b1 FINISHED", flush=True)
