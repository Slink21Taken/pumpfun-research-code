#!/usr/bin/env python3
"""k2_t10_august.py -- second half of 19.3 k: T10's transfer-capture rate in AUGUST (todo_diag/t10_capture.py's definition, day by day).
Unit = deduplicated (payload_hash) curve trade / PumpSwap swap with a wSOL leg; captured = a transfer row with the same signature and token_address = mint. Hours without any transfer row or without any trade / swap row are left out."""
import glob, time, duckdb, pandas as pd
PROJ = "."; WS = "So11111111111111111111111111111111111111112"
ROOT = glob.glob(f"{PROJ}/hf_cache/datasets--Slinky21--Pumpfun_v2_dataset/snapshots/*/p01_2026-08_to_2026-11")[0]
LOG = open(f"{PROJ}/out/swap_run/k2_t10_august.txt", "w")
def P(*a): s = " ".join(map(str, a)); print(s, flush=True); LOG.write(s + "\n"); LOG.flush()
DD = ("2026-08_d13-24", "2026-08_d25-end", "2026-09_d01-12"); F = lambda t: sorted(sum((glob.glob(f"{ROOT}/{d}/{t}/*.parquet") for d in DD), []))
con = duckdb.connect(); con.execute("SET TimeZone='UTC'; SET memory_limit='4GB'; SET threads=3; SET preserve_insertion_order=false; SET temp_directory='./duckdb_tmp'")
other, trade, swap = F("other"), F("trade"), F("swap"); rows = []
def run(label, a, b):
    W = f"block_time >= TIMESTAMPTZ '{a}+00' AND block_time < TIMESTAMPTZ '{b}+00'"
    con.execute(f"CREATE OR REPLACE TABLE xf AS SELECT DISTINCT signature, token_address mint FROM read_parquet({other!r}) WHERE {W}")
    con.execute(f"CREATE OR REPLACE TABLE xh AS SELECT DISTINCT date_trunc('hour', block_time) h FROM read_parquet({other!r}) WHERE {W}")
    r = dict(window=label, transfer_hours=con.execute("SELECT count(*) FROM xh").fetchall()[0][0], transfer_pairs=con.execute("SELECT count(*) FROM xf").fetchall()[0][0])
    for k, src in (("curve", f"SELECT payload_hash, any_value(signature) signature, any_value(mint) mint, min(block_time) bt FROM read_parquet({trade!r}) WHERE {W} GROUP BY 1"),
                   ("pumpswap", f"SELECT payload_hash, any_value(signature) signature, any_value(CASE WHEN input_mint = '{WS}' THEN output_mint ELSE input_mint END) mint, min(block_time) bt FROM read_parquet({swap!r}) WHERE {W} AND dex = 'pumpswap' AND (input_mint = '{WS}' OR output_mint = '{WS}') GROUP BY 1")):
        n, c = con.execute(f"SELECT count(*), avg((x.mint IS NOT NULL)::INT) FROM ({src}) s JOIN xh ON xh.h = date_trunc('hour', s.bt) LEFT JOIN xf x ON x.signature = s.signature AND x.mint = s.mint").fetchall()[0]
        r[f"{k}_n"], r[f"{k}_capture"] = n, c
    rows.append(r); P(r); return r
P("# k2_t10_august", time.strftime("%Y-%m-%d %H:%M:%S UTC", time.gmtime()), f"files: other {len(other)}, trade {len(trade)}, swap {len(swap)}")
g = run("GATE SEP 09-07 16:30 -> 09-08 12:09:57", "2026-09-07 16:30:00", "2026-09-08 12:09:57.345007")
P("GATE:", "PASS" if abs(g["curve_capture"] - .0104) < .0002 and abs(g["pumpswap_capture"] - .0044) < .0002 else "FAIL", "(logged 0.0104 and 0.0044)")
for d in pd.date_range("2026-08-15", "2026-08-31"): run(str(d.date()), f"{d.date()} 00:00:00", f"{(d + pd.Timedelta(days=1)).date()} 00:00:00")
D = pd.DataFrame(rows); D.to_csv(f"{PROJ}/out/swap_run/k2_t10_august.csv", index=False); A = D.iloc[1:]; A = A[A.transfer_hours >= 12]
for k in ("curve", "pumpswap"):
    P(f"{k}: {len(A)} August days with >= 12 transfer hours; capture min {A[k + '_capture'].min():.4f}, max {A[k + '_capture'].max():.4f}, pooled {(A[k + '_capture'] * A[k + '_n']).sum() / A[k + '_n'].sum():.4f}; every day < 5%: {bool((A[k + '_capture'] < .05).all())}; any day >= 95%: {bool((A[k + '_capture'] >= .95).any())}")
