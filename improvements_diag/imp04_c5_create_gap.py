#!/usr/bin/env python3
"""
imp04_c5_create_gap.py -- improvements.md C5 (+X2, X21, T9 groundwork): what are the 23-30% of traded mints without a create row?
READ-ONLY. Output: out/improvements/imp04_c5_create_gap.txt
 1. classify every mint traded in 2026-09_d01-12 by where its create row is (same window / EARLIER date_dir = pre-window token / none anywhere / later)
 2. launch-state test on the first captured trade (default 30 SOL curve: pre-trade reserves = 30e9 / 1.073e15)
 3. txmeta create-transaction reconstruction (pump create_v2 d6904cec5f8b31b4, create 181ec828051c0777): true capture rate per hour; gap mints whose first trade IS a create tx
 4. token-program split of gap vs non-gap mints (is a create variant ignored by the parser?)
 5. decomposition of the gap into: pre-window token / launched-in-window-create-missed / unresolved
 6. hourly gap-mint counts around the create-table hole (09-02 21:48 -> 09-03 14:56 UTC) and the gap rate over hole-free hours only
 7. mayhem leak through the gap (agent-presence proxy)
"""
import sys, time
sys.path.insert(0, "."); sys.path.insert(0, "./improvements_diag")
import numpy as np, pandas as pd
import imp_common as C

t = C.Tee("imp04_c5_create_gap")
con = C.connect()
trf = C.files("trade"); crall = C.files("create", "ALL"); crdd = C.files("create"); tmf = C.txmeta_files()
AGENT = "BwWK17cbHxwWBKZkUYvzxLcNQ1YVyaFezduWbtm2de6s"
HOLE0, HOLE1 = "2026-09-02 21:48:00", "2026-09-03 14:56:00"
t.p(f"inputs: trade files {len(trf)}; create files (all date_dirs) {len(crall)}; create files (this date_dir) {len(crdd)}; txmeta files {len(tmf)}")

# ------------------------------------------------------------------ first captured trade per mint
t0 = time.time()
con.execute(f"""CREATE TABLE ft AS SELECT mint,
    arg_min(signature, slot * 1000000 + coalesce(tx_index, 0)) sig, min(block_time) t_first, arg_min(ix_name, slot * 1000000 + coalesce(tx_index, 0)) ix,
    arg_min(CAST(sol_amount AS DOUBLE), slot * 1000000 + coalesce(tx_index, 0)) sol, arg_min(CAST(token_amount AS DOUBLE), slot * 1000000 + coalesce(tx_index, 0)) tok,
    arg_min(CAST(virtual_sol_reserves AS DOUBLE), slot * 1000000 + coalesce(tx_index, 0)) vsr, arg_min(CAST(virtual_token_reserves AS DOUBLE), slot * 1000000 + coalesce(tx_index, 0)) vtr,
    arg_min(trade_user, slot * 1000000 + coalesce(tx_index, 0)) u1, arg_min(creator, slot * 1000000 + coalesce(tx_index, 0)) creator_field, count(*) n_tr,
    max(CASE WHEN trade_user = '{AGENT}' AND block_time <= '2100-01-01' THEN 1 ELSE 0 END) has_agent
    FROM read_parquet({trf!r}) GROUP BY mint""")
nm = con.execute("SELECT count(*) FROM ft").fetchone()[0]
t.p(f"[1] traded mints in the 12-day trade table: {nm:,}  ({time.time() - t0:.0f}s)")
con.execute(f"""CREATE TABLE cr AS SELECT mint, min(block_time) ct, count(*) n_rows FROM read_parquet({crall!r}) GROUP BY mint""")
con.execute(f"CREATE TABLE crd AS SELECT mint, min(block_time) ct, arg_min(token_program, block_time) tp, arg_min(is_mayhem_mode, block_time) mayhem FROM read_parquet({crdd!r}) GROUP BY mint")
WIN0 = con.execute("SELECT min(block_time) FROM read_parquet(%r)" % (trf,)).fetchone()[0]
t.p(f"  window start (first trade in this date_dir) = {WIN0}")
con.execute(f"""CREATE TABLE cls AS SELECT ft.*, cr.ct, crd.tp, crd.mayhem,
    CASE WHEN cr.mint IS NULL THEN 'D no create row anywhere (08-08..10-08)'
         WHEN cr.ct < TIMESTAMPTZ '{WIN0}' THEN 'B created BEFORE this window (earlier date_dir)'
         WHEN cr.ct > ft.t_first + INTERVAL 1 MINUTE THEN 'C create row AFTER first trade'
         ELSE 'A create row inside window' END cls FROM ft LEFT JOIN cr USING (mint) LEFT JOIN crd USING (mint)""")
t.q(con, """SELECT cls, count(*) mints, round(count(*) / sum(count(*)) OVER (), 4) share, sum(n_tr) trades, median(n_tr) med_trades FROM cls GROUP BY 1 ORDER BY 2 DESC""", title="[1] mints by create-row location")
gap_share = con.execute("SELECT avg(CASE WHEN cls NOT LIKE 'A%' THEN 1.0 ELSE 0 END) FROM cls").fetchone()[0]
t.p(f"  => traded mints with NO create row inside this date_dir: {gap_share:.1%} (the log's 'create gap'); the rest of this section decomposes it.")

# ------------------------------------------------------------------ 2. launch-state test
t.p("\n[2] LAUNCH-STATE TEST on the first captured trade (post-trade reserves convention verified in imp02: rho = 1)")
t.p("    default curve at launch: vsr = 30e9 lamports, vtr = 1.073e15. A buy as the first trade is 'at launch state' iff (vsr - sol, vtr + tok) equals that.")
LS = """CASE WHEN vsr = 0 THEN 'zero-reserve row (custom / non-SOL curve; state unobserved)'
         WHEN ix LIKE 'buy%' AND abs((vsr - sol) - 30e9) < 2e6 AND abs((vtr + tok) - 1.073e15) < 2e9 THEN 'buy at launch state'
         WHEN ix LIKE 'buy%' THEN 'buy, state not launch (token already traded)'
         ELSE 'sell (token pre-existed)' END"""
t.q(con, f"""SELECT cls, {LS} first_trade_state, count(*) n, round(count(*) / sum(count(*)) OVER (PARTITION BY cls), 4) share_within_class FROM cls GROUP BY 1, 2 ORDER BY 1, 3 DESC""", 40)

# ------------------------------------------------------------------ 3. txmeta create reconstruction
t0 = time.time()
con.execute(f"""CREATE TABLE txc AS SELECT signature, block_time, slot,
    CASE WHEN contains(parent_program_discriminants, '{C.PUMP_PROGRAM}:d6904cec5f8b31b4') THEN 'create_v2' ELSE 'create' END kind
    FROM read_parquet({tmf!r}) WHERE contains(parent_program_discriminants, '{C.PUMP_PROGRAM}:d6904cec5f8b31b4') OR contains(parent_program_discriminants, '{C.PUMP_PROGRAM}:181ec828051c0777')""")
t.p(f"\n[3] txmeta create transactions (pump create_v2 / legacy create discriminants): {con.execute('SELECT count(*) FROM txc').fetchone()[0]:,}  ({time.time() - t0:.0f}s)")
t.q(con, "SELECT kind, count(*) txs FROM txc GROUP BY 1", title="txmeta create txs by variant")
con.execute(f"CREATE TABLE cesig AS SELECT DISTINCT signature FROM read_parquet({crdd!r})")
con.execute("CREATE TABLE txc2 AS SELECT txc.*, (cesig.signature IS NOT NULL) in_create_events FROM txc LEFT JOIN cesig USING (signature)")
t.q(con, "SELECT kind, count(*) txs, sum(CASE WHEN in_create_events THEN 1 ELSE 0 END) captured_in_create_events, round(avg(CASE WHEN in_create_events THEN 1.0 ELSE 0 END), 4) capture_rate FROM txc2 GROUP BY 1 ORDER BY 1",
    title="create-event capture rate by variant, whole window (note: txmeta itself may have holes)")
t.q(con, """SELECT strftime(block_time, '%m-%d') d, count(*) create_txs, round(avg(CASE WHEN in_create_events THEN 1.0 ELSE 0 END), 4) capture_rate FROM txc2 GROUP BY 1 ORDER BY 1""", 20, "capture rate by day (UTC)")
t.q(con, f"""SELECT CASE WHEN block_time BETWEEN TIMESTAMPTZ '{HOLE0}' AND TIMESTAMPTZ '{HOLE1}' THEN 'inside create-table hole' ELSE 'outside hole' END part, count(*) create_txs,
    round(avg(CASE WHEN in_create_events THEN 1.0 ELSE 0 END), 4) capture_rate FROM txc2 GROUP BY 1""", title="capture rate inside vs outside the known hole")
t.p("  hourly capture rate around the hole (UTC):")
t.q(con, f"""SELECT date_trunc('hour', block_time) hr, count(*) create_txs, round(avg(CASE WHEN in_create_events THEN 1.0 ELSE 0 END), 3) capture_rate FROM txc2
    WHERE block_time BETWEEN TIMESTAMPTZ '2026-09-02 18:00:00' AND TIMESTAMPTZ '2026-09-03 18:00:00' GROUP BY 1 ORDER BY 1""", 30)
cr_out = con.execute(f"""SELECT round(avg(CASE WHEN in_create_events THEN 1.0 ELSE 0 END), 4) FROM txc2 WHERE NOT (block_time BETWEEN TIMESTAMPTZ '{HOLE0}' AND TIMESTAMPTZ '{HOLE1}')""").fetchone()[0]
t.p(f"  capture rate outside the hole = {cr_out}")

# gap mints whose first captured trade is a create transaction
t.q(con, f"""SELECT cls, count(*) mints, sum(CASE WHEN txc2.signature IS NOT NULL THEN 1 ELSE 0 END) first_trade_is_a_create_tx,
    round(avg(CASE WHEN txc2.signature IS NOT NULL THEN 1.0 ELSE 0 END), 4) share_first_trade_is_create_tx FROM cls LEFT JOIN txc2 ON txc2.signature = cls.sig GROUP BY 1 ORDER BY 1""",
    title="[3b] does the first captured trade sit INSIDE a create transaction (dev buy)? yes => the token was launched in the window; for class D that means the create ROW was missed by the collector")

# ------------------------------------------------------------------ 4. token program
t0 = time.time()
con.execute("CREATE TABLE sigs AS SELECT sig signature, mint, cls FROM cls")
con.execute(f"""CREATE TABLE tp AS SELECT s.mint, s.cls, contains(t.unique_programs, 'TokenzQdBNbLqP5VEhdkAS6EPFLC1PHnBqCXEpPxuEb') has_t22, contains(t.unique_programs, 'TokenkegQfeZyiNwAJbNbGKPFXCWuBvf9Ss623VQ5DA') has_legacy,
    contains(t.unique_programs, 'MAyhSmzXzV1pTf7LsNkrNwkWKTo4ougAJ1PPg47MD4e') has_mayhem_prog
    FROM sigs s JOIN (SELECT signature, unique_programs FROM read_parquet({tmf!r})) t USING (signature)""")
t.p(f"\n[4] token program of the first captured trade's transaction (from txmeta unique_programs), {time.time() - t0:.0f}s; joined mints {con.execute('SELECT count(*) FROM tp').fetchone()[0]:,} of {nm:,}")
t.q(con, """SELECT cls, count(*) mints, round(avg(CASE WHEN has_t22 THEN 1.0 ELSE 0 END), 4) share_token2022, round(avg(CASE WHEN has_legacy AND NOT has_t22 THEN 1.0 ELSE 0 END), 4) share_legacy_only,
    round(avg(CASE WHEN has_mayhem_prog THEN 1.0 ELSE 0 END), 4) share_tx_calls_mayhem_program FROM tp GROUP BY 1 ORDER BY 1""", title="token-program mix by create-row class (if legacy-SPL creates were being ignored, class D would be legacy-heavy)")
t.q(con, """SELECT tp, count(*) n, round(count(*) / sum(count(*)) OVER (), 4) share FROM crd GROUP BY 1""", title="captured creates, token program (log: 99.56% Token-2022)")

# ------------------------------------------------------------------ 5. decomposition
t.p("\n[5] DECOMPOSITION of the traded-mint gap (mints with no create row inside this date_dir)")
con.execute(f"""CREATE TABLE dec AS SELECT cls.*, (txc2.signature IS NOT NULL) first_is_create_tx,
    CASE WHEN vsr = 0 THEN 'zero' WHEN ix LIKE 'buy%' AND abs((vsr - sol) - 30e9) < 2e6 AND abs((vtr + tok) - 1.073e15) < 2e9 THEN 'launch' ELSE 'other' END st
    FROM cls LEFT JOIN txc2 ON txc2.signature = cls.sig""")
t.q(con, """SELECT CASE WHEN cls LIKE 'A%' THEN '0 has create row in window (not gap)'
    WHEN cls LIKE 'B%' THEN '1 gap: token created before the window (create row in an earlier date_dir)'
    WHEN cls LIKE 'C%' THEN '2 gap: create row after first trade (odd)'
    WHEN first_is_create_tx THEN '3 gap: launched in window, create ROW missed (first trade is inside a create tx)'
    WHEN st = 'launch' THEN '4 gap: launched in window, create row missed (first trade at launch state, not in a create tx)'
    WHEN st = 'zero' THEN '5 gap: unresolved (zero-reserve first row: custom/non-SOL curve)'
    ELSE '6 gap: pre-window token with no create row in the 2-month corpus (first trade not at launch state)' END grp,
    count(*) mints, round(count(*) / sum(count(*)) OVER (), 4) share_of_all_traded_mints FROM dec GROUP BY 1 ORDER BY 1""")
t.q(con, """WITH g AS (SELECT * FROM dec WHERE cls NOT LIKE 'A%') SELECT count(*) gap_mints,
    round(avg(CASE WHEN cls LIKE 'B%' THEN 1.0 ELSE 0 END), 4) pre_window_B,
    round(avg(CASE WHEN cls LIKE 'D%' AND (first_is_create_tx OR st = 'launch') THEN 1.0 ELSE 0 END), 4) launched_in_window_create_missed,
    round(avg(CASE WHEN cls LIKE 'D%' AND NOT first_is_create_tx AND st = 'other' THEN 1.0 ELSE 0 END), 4) pre_window_older_than_corpus,
    round(avg(CASE WHEN cls LIKE 'D%' AND NOT first_is_create_tx AND st = 'zero' THEN 1.0 ELSE 0 END), 4) unresolved_zero_reserve FROM g""", title="share of the GAP by cause")

# ------------------------------------------------------------------ 6. hourly around the hole + hole-free rate
t.p("\n[6] gap mints by hour of FIRST capture, around the create-table hole")
con.execute(f"""CREATE TABLE hh AS SELECT date_trunc('hour', t_first) hr, count(*) n_first_seen,
    sum(CASE WHEN cls NOT LIKE 'A%' THEN 1 ELSE 0 END) n_gap,
    sum(CASE WHEN cls LIKE 'D%' AND (first_is_create_tx OR st = 'launch') THEN 1 ELSE 0 END) n_launched_missed,
    sum(CASE WHEN cls LIKE 'B%' OR (cls LIKE 'D%' AND NOT first_is_create_tx AND st = 'other') THEN 1 ELSE 0 END) n_pre_existing FROM dec GROUP BY 1""")
t.q(con, f"""SELECT hr, n_first_seen, n_gap, round(n_gap * 1.0 / n_first_seen, 3) gap_share, n_launched_missed, n_pre_existing FROM hh
    WHERE hr BETWEEN TIMESTAMPTZ '2026-09-02 15:00:00' AND TIMESTAMPTZ '2026-09-03 18:00:00' ORDER BY hr""", 40)
t.q(con, f"""SELECT CASE WHEN hr BETWEEN TIMESTAMPTZ '{HOLE0}' AND TIMESTAMPTZ '{HOLE1}' THEN 'inside create hole' ELSE 'outside create hole' END part, sum(n_first_seen) mints,
    sum(n_gap) gap, round(sum(n_gap) * 1.0 / sum(n_first_seen), 4) gap_share, sum(n_launched_missed) launched_missed, sum(n_pre_existing) pre_existing,
    round(sum(n_launched_missed) * 1.0 / sum(n_first_seen), 4) share_create_missed, round(sum(n_pre_existing) * 1.0 / sum(n_first_seen), 4) share_pre_existing FROM hh GROUP BY 1""",
    title="gap rate inside vs outside the 17.1 h create hole (the log's steady-state verdict ignored the hole)")
t.q(con, """SELECT strftime(hr, '%m-%d') d, sum(n_first_seen) mints, round(sum(n_gap) * 1.0 / sum(n_first_seen), 4) gap_share, round(sum(n_launched_missed) * 1.0 / sum(n_first_seen), 4) create_missed_share,
    round(sum(n_pre_existing) * 1.0 / sum(n_first_seen), 4) pre_existing_share FROM hh GROUP BY 1 ORDER BY 1""", 20, "by day (first-capture time)")

# ------------------------------------------------------------------ 7. mayhem leak via gap
t.p("\n[7] MAYHEM LEAK through the gap (ELO/PnL exclude mayhem by create row; gap mints cannot be flagged). Proxy: the mayhem agent BwWK17 trades the mint.")
t.q(con, """SELECT CASE WHEN cls LIKE 'A%' THEN 'A has create row' WHEN cls LIKE 'B%' THEN 'B pre-window' ELSE 'D no create anywhere' END cls, count(*) mints,
    round(avg(has_agent), 4) share_with_agent_trades, sum(has_agent) mints_with_agent FROM dec GROUP BY 1 ORDER BY 1""")
t.q(con, """SELECT mayhem, count(*) mints, round(avg(has_agent), 4) share_with_agent_trades FROM dec WHERE cls LIKE 'A%' GROUP BY 1""", title="calibration: agent presence among mints WITH create rows, by true mayhem flag")
ag = con.execute("SELECT sum(has_agent) FROM dec WHERE cls LIKE 'D%' OR cls LIKE 'B%'").fetchone()[0]
tot_ag = con.execute("SELECT sum(has_agent) FROM dec").fetchone()[0]
t.p(f"  gap mints touched by the agent (mayhem proxy): {ag:,.0f} of {tot_ag:,.0f} agent-touched mints ({ag / max(tot_ag, 1):.1%}) pass the create-row mayhem exclusion")

# ------------------------------------------------------------------ verdict
row = con.execute("""SELECT avg(CASE WHEN cls LIKE 'B%' THEN 1.0 ELSE 0 END), avg(CASE WHEN cls LIKE 'D%' AND (first_is_create_tx OR st = 'launch') THEN 1.0 ELSE 0 END),
    avg(CASE WHEN cls LIKE 'D%' AND NOT first_is_create_tx AND st = 'other' THEN 1.0 ELSE 0 END) FROM dec WHERE cls NOT LIKE 'A%'""").fetchone()
t.verdict("C5", "MATERIAL (verdict was under-tested)", f"of the gap: {row[0]:.1%} created before the window (pre-window tokens), {row[1]:.1%} launched in window with create ROW missed, {row[2]:.1%} older than the corpus; txmeta create capture rate outside the hole = {cr_out}; the 'collector misses creates' explanation holds only for the launched-in-window share")
t.close()
