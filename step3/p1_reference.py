#!/usr/bin/env python3
"""step3/p1_reference.py -- Round 5 step 3, PICK 1: the REFERENCE side, built AFTER the independent outputs of p1_layer.py were hashed (prereg_log 07:56:46), and the comparison.
Reference = todo_diag/universe.py's own SQL (create_dedup_sql, trade_flags_sql) run in DuckDB, scoped to the same day by substituting its read_parquet(<files>) with the day-filtered rows of the same files; universe.py has NO trade dedup,
so the trade dedup of the val scripts (one row per payload_hash) is applied on top; graduates use the create_dedup_sql pattern (universe.py has no graduate helper); ordering = universe's order_key_u, ties by payload_hash.
Same definitions as A3 L1-L5.  PASS: L1 / L3 counts exactly equal, L2 / L4 flag counts equal, L5 per-mint aggregates equal for >= 99.9% of mints; every difference listed.
Output: out/step3/p1_reference/<day>_summary.json, <day>_mints.parquet; out/step3/p1_compare.txt."""
import sys, json, time, os
import pandas as pd, duckdb
sys.path.insert(0, "./step3"); sys.path.insert(0, "./todo_diag")
import common as C, universe as U
OD = f"{C.OUT}/p1_reference"; os.makedirs(OD, exist_ok=True)
LOG = open(f"{C.OUT}/p1_compare.txt", "w")
def P(*a):
    s = " ".join(str(x) for x in a); print(s, flush=True); LOG.write(s + "\n"); LOG.flush()
con = U.connect("4GB", 3)
def scoped(sql_fn, fs, t0, t1):
    s = sql_fn(fs); src = f"read_parquet({fs!r})"; assert s.count(src) == 1
    return s.replace(src, f"(SELECT * FROM read_parquet({fs!r}) WHERE block_time >= TIMESTAMPTZ '{t0}' AND block_time < TIMESTAMPTZ '{t1}')")
P(f"# p1_reference {time.strftime('%Y-%m-%d %H:%M:%S UTC', time.gmtime())}")
allcf = [C.PATH[("create", f)] for f in sorted(C.MAN[C.MAN.table == "create"].file)]
con.execute(f"CREATE TABLE may AS SELECT mint, is_mayhem_mode FROM ({U.create_dedup_sql(allcf)})")
T22 = "TokenzQdBNbLqP5VEhdkAS6EPFLC1PHnBqCXEpPxuEb"; allpass = True
for day in ["2026-08-16", "2026-09-10", "2026-09-15"]:
    t0 = pd.Timestamp(day, tz="UTC"); t1 = t0 + pd.Timedelta(days=1); t6 = t1 + pd.Timedelta(hours=6); S = {"day": day}
    tf = C.files("trade", t0, t6 - pd.Timedelta(microseconds=1)); cf = C.files("create", t0, t1 - pd.Timedelta(microseconds=1)); gf = C.files("graduate", t0, t1 - pd.Timedelta(microseconds=1))
    for tb in ("tr", "trd", "k", "g"): con.execute(f"DROP TABLE IF EXISTS {tb}")
    con.execute(f"CREATE TABLE tr AS {scoped(U.trade_flags_sql, tf, t0, t6)}")
    con.execute("CREATE TABLE trd AS SELECT * EXCLUDE (rn) FROM (SELECT *, row_number() OVER (PARTITION BY payload_hash ORDER BY block_time) rn FROM tr) WHERE rn = 1")
    q = lambda s: con.execute(s).fetchone()[0]
    S["L1_trade_rows_raw"] = q(f"SELECT count(*) FROM tr WHERE block_time < TIMESTAMPTZ '{t1}'"); D = f"(SELECT * FROM trd WHERE block_time < TIMESTAMPTZ '{t1}')"
    S["L1_trade_rows_dedup"] = q(f"SELECT count(*) FROM {D}")
    r = con.execute(f"""SELECT sum((is_buy = true)::INT), sum((is_buy = false)::INT), sum((is_buy IS NULL)::INT), sum((ix_name LIKE 'buy%')::INT), sum((ix_name = 'sell')::INT), sum((NOT (ix_name LIKE 'buy%') AND ix_name <> 'sell')::INT),
        sum((tx_index IS NULL)::INT), sum(zero_reserve_u::INT), sum(is_agent_u::INT), sum(is_sell_u::INT) FROM {D}""").fetchone()
    S.update(dict(zip(["L2_is_buy_true", "L2_is_buy_false", "L2_is_buy_null", "L2_ix_buy", "L2_ix_sell", "L2_ix_other", "L2_null_tx_index", "L2_zero_reserve", "L2_agent_rows"], [int(x or 0) for x in r[:9]])))
    S["ref_only_is_sell_u"] = int(r[9] or 0)
    S["L3_create_rows_raw"] = q(f"SELECT count(*) FROM read_parquet({cf!r}) WHERE block_time >= TIMESTAMPTZ '{t0}' AND block_time < TIMESTAMPTZ '{t1}'")
    con.execute(f"CREATE TABLE k AS {scoped(U.create_dedup_sql, cf, t0, t1)}")
    r = con.execute(f"SELECT count(*), sum((is_mayhem_mode = true)::INT), sum((token_program = '{T22}')::INT) FROM k").fetchone(); S.update({"L3_mints": r[0], "L3_mayhem": int(r[1] or 0), "L3_token2022": int(r[2] or 0)})
    S["L4_graduate_rows_raw"] = q(f"SELECT count(*) FROM read_parquet({gf!r}) WHERE block_time >= TIMESTAMPTZ '{t0}' AND block_time < TIMESTAMPTZ '{t1}'")
    con.execute(f"CREATE TABLE g AS {scoped(U.create_dedup_sql, gf, t0, t1)}"); S["L4_graduate_mints"] = q("SELECT count(*) FROM g")
    for c, m, n in con.execute("""SELECT CASE WHEN sol_amount IS NULL THEN 'NULL' WHEN sol_amount / 1e9 < 1 THEN 'TINY' WHEN sol_amount / 1e9 < 80 THEN 'MID' WHEN sol_amount / 1e9 <= 90 THEN 'NORMAL' ELSE 'HIGH' END c,
            CASE WHEN may.mint IS NULL THEN 'unknown' WHEN may.is_mayhem_mode THEN 'mayhem' ELSE 'normal' END m, count(*) FROM g LEFT JOIN may USING (mint) GROUP BY 1, 2""").fetchall(): S[f"L4_{c}_{m}"] = int(n)
    M = con.execute("""WITH t AS (SELECT trd.*, row_number() OVER (PARTITION BY trd.mint, (is_buy = true) ORDER BY trd.order_key_u, trd.payload_hash) bn FROM trd JOIN k USING (mint)),
        a AS (SELECT mint, count(*) n_trades, sum((is_buy = true)::INT) n_buys, count(DISTINCT CASE WHEN is_buy = true THEN trade_user END) distinct_buyers,
                     count(DISTINCT CASE WHEN is_buy = true AND bn <= 20 THEN trade_user END) first20_wallets, coalesce(sum(CASE WHEN is_buy = true AND bn <= 20 THEN sol_amount END), 0) first20_sol FROM t GROUP BY 1),
        s AS (SELECT DISTINCT t.mint FROM t JOIN k ON k.mint = t.mint AND t.signature = k.signature AND t.trade_user = k.creator),
        cl AS (SELECT creator, count(*) n FROM k GROUP BY 1)
        SELECT k.mint, k.creator, coalesce(a.n_trades, 0) n_trades, coalesce(a.n_buys, 0) n_buys, coalesce(a.distinct_buyers, 0) distinct_buyers, coalesce(a.first20_wallets, 0) first20_wallets,
               coalesce(a.first20_sol, 0) first20_sol, (s.mint IS NOT NULL) self_trade_in_create_sig, coalesce(cl.n, 0) creator_launches_day
        FROM k LEFT JOIN a USING (mint) LEFT JOIN s USING (mint) LEFT JOIN cl ON cl.creator = k.creator""").df()
    M.to_parquet(f"{OD}/{day}_mints.parquet", index=False)
    S["L5_mints"] = len(M); S["L5_sum_n_trades"] = int(M.n_trades.sum()); S["L5_self_trade_mints"] = int(M.self_trade_in_create_sig.sum())
    json.dump(S, open(f"{OD}/{day}_summary.json", "w"), indent=1)
    # ---- compare
    I = json.load(open(f"{C.OUT}/p1/{day}_summary.json")); keys = sorted((set(I) | set(S)) - {"day", "ref_only_is_sell_u"})
    P(f"\n=== {day}  (reference is_sell_u = {S['ref_only_is_sell_u']:,} vs independent is_buy False + NULL = {I.get('L2_is_buy_false', 0) + I.get('L2_is_buy_null', 0):,})")
    diff = [(k, I.get(k), S.get(k)) for k in keys if I.get(k, 0) != S.get(k, 0)]
    for k in keys: P(f"  {k:24s} independent {I.get(k, 0):>12,}   reference {S.get(k, 0):>12,}   {'EQUAL' if I.get(k, 0) == S.get(k, 0) else 'DIFF'}")
    A = pd.read_parquet(f"{C.OUT}/p1/{day}_mints.parquet").set_index("mint"); B = M.set_index("mint")
    common_m = A.index.intersection(B.index); cols = ["n_trades", "n_buys", "distinct_buyers", "first20_wallets", "first20_sol", "self_trade_in_create_sig", "creator_launches_day"]
    eq = pd.DataFrame({c: A.loc[common_m, c].astype("int64").values == B.loc[common_m, c].astype("int64").values for c in cols}, index=common_m); allc = eq.all(axis=1)
    P(f"  L5 mints: independent {len(A):,}, reference {len(B):,}, common {len(common_m):,}; all 7 aggregates equal for {allc.mean():.5%} of common mints; per column: " + ", ".join(f"{c} {eq[c].mean():.5%}" for c in cols))
    bad = eq[~allc]
    if len(bad): P("  L5 differing mints (first 15):\n" + pd.concat([A.loc[bad.index[:15], cols].add_suffix("_I"), B.loc[bad.index[:15], cols].add_suffix("_R")], axis=1).to_string())
    ok = not diff and len(A) == len(B) == len(common_m) and allc.mean() >= 0.999
    P(f"  -> day {day}: {'PASS' if ok else 'FAIL'} (count/flag differences {len(diff)}; L5 equality {allc.mean():.5%})"); allpass &= ok
P(f"\nPICK 1 overall: {'PASS' if allpass else 'FAIL -> differences listed above, to be explained'}"); LOG.close()
