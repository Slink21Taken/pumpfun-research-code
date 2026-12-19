"""External check: our corpus against arXiv 2610.39458 (Gafarov, Table 1) in the same window, 2026-09-26 19:00:23 -> 09-30 11:16:00 UTC.
Their counts: 200,443 tokens created (154,045 complete creation record), 15,854,121 curve trades, 5,862 graduations."""
import sys, glob, duckdb
sys.path.insert(0, "./todo_diag")
import universe as U
con = duckdb.connect(); con.execute("SET memory_limit='3GB'; SET threads=3; SET temp_directory='./out/tmp_ext'; SET preserve_insertion_order=false")
A, Z = "2026-09-26 19:00:23+00", "2026-09-30 11:16:00+00"
def fs(t): return sorted(glob.glob(f"{U.root()}/2026-09_d*/{t}/*.parquet"))
q = lambda s: con.execute(s).fetchall()
W = f"block_time >= TIMESTAMPTZ '{A}' AND block_time <= TIMESTAMPTZ '{Z}'"
c = q(f"SELECT count(*), count(DISTINCT mint) FROM read_parquet({fs('create')!r}) WHERE {W}")[0]
g = q(f"SELECT count(*), count(DISTINCT mint) FROM read_parquet({fs('graduate')!r}) WHERE {W}")[0]
t = q(f"SELECT count(*), count(DISTINCT mint), count(DISTINCT trade_user), sum((trade_user LIKE 'BwWK17%')::INT) FROM read_parquet({fs('trade')!r}) WHERE {W}")[0]
for n, ours, theirs in (("launches (mints created)", c[1], 200443), ("graduations (mints)", g[1], 5862), ("curve trade rows", t[0], 15854121)):
    print(f"{n:28s} ours {ours:>12,}   theirs {theirs:>12,}   ours/theirs {ours/theirs:.4f}")
print("create rows raw", c[0], "| traded mints", t[1], "| traders", t[2], "| agent rows", t[3], "| rows without agent", t[0] - t[3])
print("graduations per launch, ours %.4f theirs %.4f" % (g[1] / c[1], 5862 / 200443))
