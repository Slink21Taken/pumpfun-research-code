"""Second look: dev-buy split of our launches in the window, trades per launch, and per-hour ratio of creates, to see which tokens the other dataset has and we do not."""
import sys, glob, duckdb
sys.path.insert(0, "./todo_diag")
import universe as U
con = duckdb.connect(); con.execute("SET TimeZone='UTC'; SET memory_limit='4GB'; SET threads=3; SET temp_directory='./out/tmp_ext'")
A, Z = "2026-09-26 19:00:23+00", "2026-09-30 11:16:00+00"; R = U.root(); allf = lambda t: sorted(glob.glob(f"{R}/*/{t}/*.parquet"))
def P(h, s): print(h); print(con.execute(s).df().to_string(index=False), "\n")
print([r[0] for r in con.execute(f"DESCRIBE SELECT * FROM read_parquet('{allf('create')[0]}')").fetchall()])
con.execute(f"CREATE TABLE c AS SELECT mint, min(block_time) ct, min(slot) cs, any_value(tx_signer) sg FROM read_parquet({allf('create')!r}) WHERE block_time BETWEEN TIMESTAMPTZ '{A}' AND TIMESTAMPTZ '{Z}' GROUP BY 1")
con.execute(f"CREATE TABLE t AS SELECT mint, count(*) n, arg_min(trade_user, (slot, coalesce(tx_index, 0))) u, min(slot) s0, count(DISTINCT trade_user) w FROM read_parquet({allf('trade')!r}) WHERE block_time BETWEEN TIMESTAMPTZ '{A}' AND TIMESTAMPTZ '{Z}' GROUP BY 1")
P("our launches: trades in window", "SELECT CASE WHEN n IS NULL THEN '0 trades' WHEN n = 1 THEN '1 trade' WHEN n <= 3 THEN '2-3' ELSE '>3' END k, count(*) launches, round(count(*) / sum(count(*)) OVER (), 4) share, round(avg((u = sg AND s0 = cs)::INT), 3) signer_buys_in_create_slot FROM c LEFT JOIN t USING (mint) GROUP BY 1 ORDER BY 1")
P("traded mints without a create row in the window: trades per mint", "SELECT CASE WHEN n = 1 THEN '1' WHEN n <= 3 THEN '2-3' ELSE '>3' END k, count(*) mints FROM t ANTI JOIN c USING (mint) GROUP BY 1 ORDER BY 1")
P("launches per hour, first and second half", f"SELECT (ct > TIMESTAMPTZ '2026-09-28 15:08:00+00') second_half, count(*) n, round(count(*) / 44.15) per_hour FROM c GROUP BY 1 ORDER BY 1")
