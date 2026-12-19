"""Exact totals of the current corpus: event tables (raw rows, unique events, unique mints), compact swap extract."""
import sys, glob, duckdb
sys.path.insert(0, "./todo_diag")
import universe as U
con = duckdb.connect(); con.execute("SET TimeZone='UTC'; SET memory_limit='4GB'; SET threads=3; SET temp_directory='./out/tmp_ext'; SET preserve_insertion_order=false")
R = U.root()
for t in ("create", "graduate", "trade"):
    fs = sorted(glob.glob(f"{R}/*/{t}/*.parquet")); n = d = 0
    r = con.execute(f"SELECT count(*), count(DISTINCT mint), min(block_time), max(block_time) FROM read_parquet({fs!r})").fetchone()
    if t != "trade": d = con.execute(f"SELECT count(DISTINCT payload_hash) FROM read_parquet({fs!r})").fetchone()[0]
    else:
        # exact distinct count in 16 hash partitions, to stay inside 4 GB
        for k in range(16): d += con.execute(f"SELECT count(DISTINCT payload_hash) FROM read_parquet({fs!r}) WHERE hash(payload_hash) % 16 = {k}").fetchone()[0]
    print(f"{t:9s} files {len(fs):4d}  raw rows {r[0]:>13,}  unique events {d:>13,}  mints {r[1]:>10,}  {r[2]} -> {r[3]}", flush=True)
fs = sorted(glob.glob(f"{R}/*/trade/*.parquet"))
print("trade users", f"{con.execute(f'SELECT count(DISTINCT trade_user) FROM read_parquet({fs!r})').fetchone()[0]:,}", "| agent rows", f"{con.execute(f'''SELECT count(*) FROM read_parquet({fs!r}) WHERE trade_user = '{U.AGENT}' ''').fetchone()[0]:,}")
x = sorted(glob.glob("./out/swap_extract/rows/**/*.parquet", recursive=True)); print("swap extract files", len(x), "rows", f"{con.execute(f'SELECT count(*) FROM read_parquet({x!r})').fetchone()[0]:,}")
for t in ("txmeta", "program", "other", "swap"):
    for base in glob.glob("./hf_cache/**/p01_2026-08_to_2026-11", recursive=True):
        f = sorted(glob.glob(f"{base}/*/{t}/*.parquet"))
        if f: print(t, base.split('hf_cache/')[1][:40], "local files", len(f), "rows", f"{con.execute(f'SELECT count(*) FROM read_parquet({f!r})').fetchone()[0]:,}")
