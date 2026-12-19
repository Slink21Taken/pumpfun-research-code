#!/usr/bin/env python3
"""universe.py -- H4: ONE place that defines the analysis universe (flags and dedup rules that earlier scripts re-implemented separately), with unit tests that must reproduce stored numbers.
No existing script is changed.  Usage:  python universe.py --test [--full]     (full adds the corpus-wide NULL tx_index test, one column per file, one file at a time)
Rules encoded (each is a lesson of an earlier correction):
  * create rows: ~5.7% duplicates -> one row per mint (earliest block_time, then payload_hash)                         [create_events_duplicates]
  * is_buy NULL = sell (swap/trade direction)                                                                          [payer_bundles_groups_of_three]
  * zero-reserve row := virtual_sol_reserves = 0 (non-SOL quote or agent); never a price/volume row                      [zero_reserve_trade_rows]
  * mayhem agent := BwWK17cb... ; its rows carry no fee                                                                   [critical_review / imp02]
  * one ordering rule for 'first/last trade of a mint': (slot, coalesce(tx_index, 0), payload_hash)                       [trade_null_tx_index]
  * clean window 2026-09-07 16:30 -> 09-12 15:04 UTC (holes before; swap/graduate end 15:14)                             [corpus_coverage_gaps]
PASS criterion (PREREG A5): every test reproduces its stored number within 1% (counts) / 0.1 pp (shares)."""
import sys, glob
import duckdb
PROJ = "."; AGENT = "BwWK17cbHxwWBKZkUYvzxLcNQ1YVyaFezduWbtm2de6s"; WSOL = "So11111111111111111111111111111111111111112"
STD_TRIPLE = (30_000_000_000, 1_073_000_000_000_000, 793_100_000_000_000)
CLEAN = ("2026-09-07 16:30:00+00", "2026-09-12 15:04:00+00")
def root():
    return glob.glob(f"{PROJ}/hf_cache/datasets--Slinky21--Pumpfun_v2_dataset/snapshots/*/p01_2026-08_to_2026-11")[0]
def files(table, dd="2026-09_d01-12"):
    return sorted(glob.glob(f"{root()}/{dd}/{table}/*.parquet"))
def connect(mem="4GB", threads=3):
    c = duckdb.connect(); c.execute(f"SET TimeZone='UTC'; SET memory_limit='{mem}'; SET threads={threads}; SET temp_directory='{PROJ}/duckdb_tmp'; SET preserve_insertion_order=false"); return c
def create_dedup_sql(fs):
    """one row per mint: earliest block_time, ties by payload_hash"""
    return f"SELECT * EXCLUDE (rn) FROM (SELECT *, row_number() OVER (PARTITION BY mint ORDER BY block_time, payload_hash) rn FROM read_parquet({fs!r})) WHERE rn = 1"
def trade_flags_sql(fs):
    """trade rows with the universe flags; ordering key follows the single NULL-tx_index rule"""
    return (f"SELECT *, coalesce(is_buy, false) = false AS is_sell_u, (virtual_sol_reserves = 0) AS zero_reserve_u, (trade_user = '{AGENT}') AS is_agent_u, "
            f"(slot * 1000000 + coalesce(tx_index, 0)) AS order_key_u FROM read_parquet({fs!r})")
def holes_sql(fs, minutes=30):
    """minute buckets with rows -> gaps longer than `minutes`"""
    return (f"SELECT m0, m1, epoch(m1 - m0) / 3600.0 hrs FROM (SELECT m m0, lead(m) OVER (ORDER BY m) m1 FROM (SELECT DISTINCT date_trunc('minute', block_time) m FROM read_parquet({fs!r}))) "
            f"WHERE m1 - m0 > INTERVAL {minutes} MINUTE")
# ------------------------------------------------------------------ tests
def _chk(name, got, want, kind):
    ok = (abs(got - want) <= 0.01 * abs(want)) if kind == "count" else (abs(got - want) <= 0.001)
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}: got {got:,.6g} stored {want:,.6g} ({'1% rule' if kind == 'count' else '0.1 pp rule'})", flush=True); return ok
def run_tests(full=False):
    con = connect(); res = []
    cf = files("create"); n_raw = con.execute(f"SELECT count(*) FROM read_parquet({cf!r})").fetchone()[0]; d = con.execute(f"SELECT count(*), count(DISTINCT creator) FROM ({create_dedup_sql(cf)})").fetchone()
    res.append(_chk("SEP create rows removed by mint-dedup (log: 18,123 = 5.7%)", n_raw - d[0], 18123, "count")); res.append(_chk("SEP distinct mints (log: 301,432)", d[0], 301432, "count")); res.append(_chk("SEP distinct creators (log: 71,041)", d[1], 71041, "count"))
    one = con.execute(f"SELECT avg((n = 1)::INT) FROM (SELECT creator, count(*) n FROM ({create_dedup_sql(cf)}) GROUP BY 1)").fetchone()[0]; res.append(_chk("one-shot creator share (log: 71.28%)", one, 0.7128, "share"))
    tf = files("trade"); z = con.execute(f"SELECT sum(zero_reserve_u::INT), sum((zero_reserve_u AND is_agent_u)::INT), sum((is_agent_u AND ix_name IS NOT NULL AND fee = 0)::INT) FROM ({trade_flags_sql(tf)})").fetchone()
    res.append(_chk("SEP zero-reserve rows (imp03: 1,728,193)", z[0], 1728193, "count")); res.append(_chk("SEP zero-reserve rows by the mayhem agent (imp03: 788,855)", z[1], 788855, "count"))
    # imp02's 'day' is a FILE-day: the two trade files whose NAME carries that date (rows 1,648,605 + 1,326,326), not a UTC calendar day (first version of this test used a UTC day and failed)
    fd = [f for f in tf if f.split("_")[-1].startswith("20260909")]
    day = con.execute(f"SELECT count(*), sum(is_agent_u::INT) FROM ({trade_flags_sql(fd)})").fetchone()
    res.append(_chk("file-day 20260909 trade rows (imp02: 2,974,931)", day[0], 2974931, "count")); res.append(_chk("file-day 20260909 agent rows (imp02: 547,783)", day[1], 547783, "count"))
    lz = con.execute(f"""WITH c AS ({create_dedup_sql(cf)}), t AS (SELECT t.mint, bool_and(t.zero_reserve_u) allz FROM ({trade_flags_sql(tf)}) t JOIN c ON c.mint = t.mint WHERE t.block_time <= c.block_time + INTERVAL 60 SECOND GROUP BY 1) SELECT count(*), avg(allz::INT) FROM t""").fetchone()
    res.append(_chk("launches with a trade in the first 60 s (imp03: 21,216 + 253,681 = 274,897)", lz[0], 274897, "count")); res.append(_chk("share of those launches whose rows are all zero-reserve (imp03: 7.72%)", lz[1], 0.0772, "share"))
    for t in ("create", "graduate"):
        h = con.execute(holes_sql(files(t))).df(); big = float(h.hrs.max()) if len(h) else 0.0
        res.append(_chk(f"longest {t}-table hole in the SEP files, hours (log: {'17.1' if t == 'create' else '28.7'})", big, 17.1 if t == "create" else 28.7, "count") if False else (abs(big - (17.1 if t == "create" else 28.7)) <= 0.2) )
        print(f"  [{'PASS' if res[-1] else 'FAIL'}] longest {t}-table hole {big:.2f} h (log {'17.1' if t == 'create' else '28.7'} h, +-0.2 h)", flush=True)
    if full:
        n = nn = 0
        import glob as g
        for f in sorted(g.glob(f"{root()}/*/trade/*.parquet")):
            r = con.execute(f"SELECT count(*), sum((tx_index IS NULL)::INT) FROM read_parquet('{f}')").fetchone(); n += r[0]; nn += r[1] or 0
        res.append(_chk("corpus NULL tx_index rows (memory: 173,891)", nn, 173891, "count")); res.append(_chk("corpus trade rows (memory: 218,312,183)", n, 218312183, "count"))
    ok = all(res); print(f"\nH4 UNIVERSE TESTS: {sum(res)} of {len(res)} reproduce -> {'PASS' if ok else 'FAIL'}"); return ok
if __name__ == "__main__":
    if "--test" in sys.argv: sys.exit(0 if run_tests("--full" in sys.argv) else 1)
    print(__doc__)
