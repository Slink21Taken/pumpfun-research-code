#!/usr/bin/env python3
"""y2_extract_claims.py -- claims of idea15b / idea25b / quote classifier that were only ever measured on SEP 1-12 (extended_validation.txt 20.11, part E). From the compact extract."""
import sys; sys.path.insert(0, "./swap_run"); from i_lib import *; import glob
P = L.Log(f"{O}/y2_extract_claims.txt"); c = con("4GB"); pd.set_option("display.width", 300); pd.set_option("display.max_columns", 40); H48 = 172800000
c.execute(f"CREATE TABLE p AS SELECT *, epoch_ms(gt) g, epoch_ms(ct) cms, coalesce(quote_mint, '') = '{WS}' ws FROM {POOLS}"); c.execute(f"CREATE TABLE w AS SELECT wid, wallet FROM {WAL}")
def mega(name, pairs, t0, t1, hard=None):
    """pairs: relation (mint, trader); follow-up = 48 h after graduation, or to the fixed time `hard` (gate)"""
    end = f"{int(L.ts(hard).timestamp() * 1000)}" if hard else f"p.g + {H48}"; z = L.ts(hard) if hard else L.ts(t1) + pd.Timedelta(hours=48); fs = rows(t0, z)
    c.execute(f"CREATE OR REPLACE TABLE mb AS SELECT DISTINCT p.pid, w.wid FROM {pairs} x JOIN p USING (mint) JOIN w ON w.wallet = x.trader")
    if not hard: c.execute(f"DELETE FROM mb WHERE pid IN (SELECT pid FROM p WHERE g + {H48} > {int(L.ts('2026-10-08 03:30:00').timestamp() * 1000)})")
    c.execute(f"CREATE OR REPLACE TABLE s AS SELECT r.pid, r.slot, r.tx_index, r.t, r.wid, r.buy, r.qa / 1e9 sol, r.ta / 1e6 tok FROM read_parquet({fs!r}) r JOIN p USING (pid) WHERE r.pid IN (SELECT pid FROM mb) AND p.ws AND r.t <= {end}")
    c.execute("CREATE OR REPLACE TABLE m0 AS SELECT s.pid, min(s.slot) ms, max(s.sol) leg, arg_max(s.sol / nullif(s.tok, 0), s.sol) px, arg_max(s.t, s.sol) mt FROM s JOIN mb USING (pid, wid) JOIN p USING (pid) WHERE s.buy AND s.slot <= p.gslot + 5 GROUP BY 1")
    c.execute("""CREATE OR REPLACE TABLE a AS WITH pw AS (SELECT pid, wid, sum(sol) FILTER (buy) b, sum(tok) FILTER (buy) bt, coalesce(sum(sol) FILTER (NOT buy), 0) x, coalesce(sum(tok) FILTER (NOT buy), 0) xt, count(*) FILTER (NOT buy) ns, min(t) FILTER (NOT buy) fs FROM s GROUP BY 1, 2),
        me AS (SELECT pw.* FROM pw JOIN mb USING (pid, wid)), ot AS (SELECT pw.pid, sum(x) x, max(x) top, arg_max(wid, x) tw FROM pw ANTI JOIN mb USING (pid, wid) GROUP BY 1), cr AS (SELECT pw.pid, pw.x, pw.ns FROM pw JOIN p USING (pid) JOIN w ON w.wallet = p.creator AND w.wid = pw.wid),
        lp AS (SELECT pid, arg_max(sol / nullif(tok, 0), (slot, coalesce(tx_index, 0))) FILTER (sol >= 0.01 AND tok > 0) lastp FROM s GROUP BY 1)
        SELECT me.pid, me.wid, me.b, me.bt, me.x, me.xt, me.ns, (me.fs - m0.mt) / 3.6e6 h1, m0.leg, m0.px, lp.lastp, ot.x ox, ot.top, (tw.wallet = p.creator) top_is_creator, coalesce(cr.ns, 0) cns, coalesce(cr.x, 0) cx, (p.trig = mw.wallet) is_trig, (p.g - p.cms <= 1000) inst, p.creator IS NOT NULL hc
        FROM me JOIN m0 USING (pid) LEFT JOIN ot USING (pid) LEFT JOIN cr USING (pid) LEFT JOIN lp USING (pid) JOIN p USING (pid) JOIN w mw ON mw.wid = me.wid LEFT JOIN w tw ON tw.wid = ot.tw""")
    d = c.execute("""SELECT count(*) n, count(DISTINCT wid) wallets, sum(b) buy_sol, sum(x) / sum(b) sol_back, avg((ns = 0)::INT) never_sold, avg((xt >= .9 * bt)::INT) sold90, avg((lastp < .1 * px)::INT) pool_end_lt10, avg((ox >= .8 * leg)::INT) others_ge80, avg((top >= .5 * leg)::INT) single_ge50,
        avg(coalesce(top_is_creator, false)::INT) top_is_creator, avg((cns > 0)::INT) FILTER (hc) creator_sells, avg((cx >= .5 * leg)::INT) FILTER (hc) creator_ge50, avg(is_trig::INT) mega_is_trigger, avg(inst::INT) FILTER (hc) instant, median(h1) h_first_sell, sum(x - b) net_sol FROM a""").df(); d.insert(0, "window", name); return d
P("GATE: idea15b's own 1,140 pairs, followed to 2026-09-12 15:14:36 (logged: sol_back .051, never_sold .475, sold90 .023, pool_end_lt10 .969, others_ge80 .862, single_ge50 .549, top_is_creator .138, creator_sells .855, creator_ge50 .097, trigger .097)")
g = mega("GATE", f"'{L.PROJ}/out/idea15/idea15b_megabuy_pairs.parquet'", "2026-08-31 19:00:00", None, "2026-09-12 15:14:36"); P(g.round(3).to_string(index=False)); T = []
for b in ["SEP"] + B:
    T.append(mega(b, f"'{L.OUT}/sw2_pairs_{b}.parquet'", *L.WIN[b]))
    if b != "SEP": c.execute(f"CREATE {'TABLE' if b == 'B01' else 'OR REPLACE TEMP TABLE'} {'allmb' if b == 'B01' else 'tmpmb'} AS SELECT '{b}' b, pid, wid FROM a"); b == "B01" or c.execute("INSERT INTO allmb SELECT * FROM tmpmb")
T = pd.concat(T); T.to_csv(f"{O}/y2_megabuy_sellside.csv", index=False); P("\nE1 megabuy sell side, equal 48-h follow-up:\n" + T.round(3).to_string(index=False))
P("\nE2 megabuy wallets seen in an earlier block:\n" + c.execute("WITH f AS (SELECT wid, min(b) fb FROM allmb GROUP BY 1) SELECT b, count(DISTINCT wid) wallets, count(DISTINCT wid) FILTER (fb < b) seen_before, count(*) megabuys, count(*) FILTER (fb < b) by_known FROM allmb JOIN f USING (wid) GROUP BY 1 ORDER BY 1").df().to_string(index=False))
# E3 curve holders
q = []
for b in ["SEP"] + B:
    t0, t1 = L.WIN[b]; ds = [f"{X}/ledger/curve_{d.date()}.parquet" for d in pd.date_range(L.ts(t0).floor("D") - pd.Timedelta(days=1), L.ts(t1).floor("D"))]; ds = [x for x in ds if os.path.exists(x)]
    q.append(c.execute(f"""WITH n AS (SELECT mint, gt FROM '{L.OUT}/sw2_permint_{b}.parquet' WHERE normal_seed), m AS (SELECT DISTINCT mint FROM '{L.OUT}/sw2_pairs_{b}.parquet'), h AS (SELECT mint, max(tb - ts) / 1e6 top FROM read_parquet({ds!r}) WHERE mint IN (SELECT mint FROM n) GROUP BY 1)
        SELECT '{b}' w, count(*) FILTER (m.mint IS NOT NULL) n_mega, avg((top >= 700e6)::INT) FILTER (m.mint IS NOT NULL) mega_single_holder, count(*) FILTER (m.mint IS NULL) n_other, avg((top >= 700e6)::INT) FILTER (m.mint IS NULL) other_single_holder FROM n JOIN h USING (mint) LEFT JOIN m USING (mint)""").df())
P("\nE3 share with ONE wallet holding >= 700M curve tokens (logged 98.3% vs 38.4%):\n" + pd.concat(q).round(3).to_string(index=False))
# E4 size cut-off
q = [c.execute(f"SELECT '{b}' w, count(*) n, avg((max_buy_sol >= 300)::INT) ge300, avg((max_buy_sol >= 500)::INT) ge500, avg((max_buy_sol >= 1000)::INT) ge1000, avg((max_buy_sol >= 2000)::INT) ge2000, avg((max_mult5 >= 20)::INT) x20, avg((max_mult5 >= 20 AND max_buy_sol < 1000)::INT) x20_no_mega FROM '{L.OUT}/sw2_permint_{b}.parquet' WHERE normal_seed").df() for b in ["SEP"] + B]
P("\nE4 does the September peak depend on the 1,000 SOL cut-off?\n" + pd.concat(q).round(3).to_string(index=False))
# E5 pool activity by seed class, E6 quote x mayhem
q = []
for b in ["SEP"] + B:
    t0, t1 = L.WIN[b]; fs = rows(t0, L.ts(t1) + pd.Timedelta(hours=24)); i0, i1 = [int(L.ts(x).timestamp() * 1000) for x in (t0, t1)]
    q.append(c.execute(f"""WITH k AS (SELECT pid, g, CASE WHEN NOT ws THEN 'NONSOL' WHEN gsol < 1e9 THEN 'TINY' WHEN gsol BETWEEN 50e9 AND 120e9 THEN 'NORMAL' ELSE 'OTHER' END k FROM p WHERE g BETWEEN {i0} AND {i1} AND g <= {int(L.ts('2026-10-07 03:30:00').timestamp() * 1000)}), n AS (SELECT pid, count(*) n, min(t) f FROM read_parquet({fs!r}) JOIN k USING (pid) WHERE t <= g + 86400000 GROUP BY 1)
        SELECT '{b}' w, median(coalesce(n, 0)) FILTER (k = 'NORMAL') normal_med, median(coalesce(n, 0)) FILTER (k = 'TINY') tiny_med, median(coalesce(n, 0)) FILTER (k = 'NONSOL') nonsol_med, quantile_cont((f - g) / 1000, .9) FILTER (k = 'NORMAL') normal_p90_s, quantile_cont((f - g) / 1000, .9) FILTER (k = 'TINY') tiny_p90_s FROM k LEFT JOIN n USING (pid)""").df())
P("\nE5 swaps per pool in the first 24 h, seconds to the first swap (logged over the whole date_dir: NORMAL 5,503 / TINY 104):\n" + pd.concat(q).round(1).to_string(index=False))
U = "EPjFWdd5AufqSSqeM2qN1xzybapC8G4wEGGkZwyTDt1v"
q = [c.execute(f"SELECT '{b}' w, count(*) FILTER (quote_mint = '{U}') usdc, avg(is_may::INT) FILTER (quote_mint = '{U}') usdc_mayhem, count(*) FILTER (NOT ws AND quote_mint <> '{U}') other_quote, avg(is_may::INT) FILTER (NOT ws AND quote_mint <> '{U}') other_mayhem FROM p WHERE gt BETWEEN TIMESTAMPTZ '{L.WIN[b][0]}' AND TIMESTAMPTZ '{L.WIN[b][1]}'").df() for b in ["SEP"] + B]
P("\nE6 mayhem share by quote (logged: USDC 66%, other quotes 0%):\n" + pd.concat(q).round(3).to_string(index=False)); P("FINISHED")
