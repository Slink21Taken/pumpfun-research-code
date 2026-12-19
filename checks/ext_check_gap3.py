"""Traded mints in the window with no create row anywhere: new tokens (create missed) or old ones?  A fresh standard curve has real_sol_reserves ~0 before its first trade."""
import sys, glob, duckdb
sys.path.insert(0, "./todo_diag")
import universe as U
con = duckdb.connect(); con.execute("SET TimeZone='UTC'; SET memory_limit='4GB'; SET threads=3; SET temp_directory='./out/tmp_ext'")
A, Z = "2026-09-26 19:00:23+00", "2026-09-30 11:16:00+00"; R = U.root(); allf = lambda t: sorted(glob.glob(f"{R}/*/{t}/*.parquet"))
con.execute(f"CREATE TABLE c AS SELECT DISTINCT mint FROM read_parquet({allf('create')!r})")
con.execute(f"CREATE TABLE f AS SELECT mint, min(block_time) t0, arg_min(real_sol_reserves - CASE WHEN coalesce(is_buy, false) THEN sol_amount ELSE -sol_amount END, (slot, coalesce(tx_index, 0))) / 1e9 pre FROM read_parquet({allf('trade')!r}) GROUP BY 1")
print(con.execute(f"""SELECT CASE WHEN t0 < TIMESTAMPTZ '{A}' THEN 'first trade in our data before the window' WHEN pre < 0.02 THEN 'first trade in window, curve empty before it (could be new)' ELSE 'first trade in window, curve already held SOL (older token)' END k,
    count(*) mints FROM f ANTI JOIN c USING (mint) SEMI JOIN (SELECT DISTINCT mint FROM read_parquet({allf('trade')!r}) WHERE block_time BETWEEN TIMESTAMPTZ '{A}' AND TIMESTAMPTZ '{Z}') w USING (mint) GROUP BY 1 ORDER BY 2 DESC""").df().to_string(index=False))
