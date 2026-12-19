"""Why do launches / graduations differ from arXiv 2610.39458?  Same window; our create, graduate and trade tables."""
import sys, glob, duckdb
sys.path.insert(0, "./todo_diag")
import universe as U
con = duckdb.connect(); con.execute("SET TimeZone='UTC'; SET memory_limit='4GB'; SET threads=3; SET temp_directory='./out/tmp_ext'; SET preserve_insertion_order=false")
A, Z = "2026-09-26 19:00:23+00", "2026-09-30 11:16:00+00"
R = U.root(); allf = lambda t: sorted(glob.glob(f"{R}/*/{t}/*.parquet"))
W = f"block_time BETWEEN TIMESTAMPTZ '{A}' AND TIMESTAMPTZ '{Z}'"
P = lambda s: print(con.execute(s).df().to_string(index=False), "\n")
print([r[0] for r in con.execute(f"DESCRIBE SELECT * FROM read_parquet('{allf('trade')[0]}')").fetchall()])
print([r[0] for r in con.execute(f"DESCRIBE SELECT * FROM read_parquet('{allf('graduate')[0]}')").fetchall()])
con.execute(f"CREATE TABLE c AS SELECT mint, min(block_time) ct FROM read_parquet({allf('create')!r}) GROUP BY 1")
con.execute(f"CREATE TABLE g AS SELECT mint, min(block_time) gt FROM read_parquet({allf('graduate')!r}) GROUP BY 1")
con.execute(f"""CREATE TABLE t AS SELECT mint, count(*) n, min(block_time) t0, max(block_time) t1, min(real_token_reserves) rt, max(real_sol_reserves) rs, bool_or(virtual_sol_reserves = 0) zr
    FROM read_parquet({allf('trade')!r}) WHERE {W} GROUP BY 1""")
print("traded mints in window by create row"); P("""SELECT CASE WHEN ct IS NULL THEN 'no create row anywhere' WHEN ct < TIMESTAMPTZ '%s' THEN 'created before window' ELSE 'created in window' END k, count(*) mints, sum(n) rows_, sum((rt = 0)::INT) curve_complete FROM t LEFT JOIN c USING (mint) GROUP BY 1 ORDER BY 2 DESC""" % A)
print("curves completed in window (a trade row with real_token_reserves = 0) by graduate row"); P("SELECT zr AS zero_reserve, (gt IS NOT NULL) has_graduate_row, count(*) mints FROM t LEFT JOIN g USING (mint) WHERE rt = 0 GROUP BY 1, 2 ORDER BY 1, 2")
print("graduations in window per day"); P(f"SELECT date_trunc('day', gt) d, count(*) n FROM g WHERE gt BETWEEN TIMESTAMPTZ '{A}' AND TIMESTAMPTZ '{Z}' GROUP BY 1 ORDER BY 1")
print("graduations in window, traded in window?"); P(f"SELECT (t.mint IS NOT NULL) traded, count(*) n FROM g LEFT JOIN t USING (mint) WHERE gt BETWEEN TIMESTAMPTZ '{A}' AND TIMESTAMPTZ '{Z}' GROUP BY 1")
