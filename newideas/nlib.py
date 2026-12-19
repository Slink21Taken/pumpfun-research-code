"""nlib.py -- shared helpers of the new-ideas run (new_ideas_results.txt). Blocks and file handling from claims_suite/swap_lib.py."""
import sys, os, glob, time, gc, hashlib; sys.path.insert(0, "./claims_suite"); import swap_lib as L, pandas as pd, numpy as np
PROJ = L.PROJ; O = f"{PROJ}/out/newideas"; BASE = os.environ.get("NI_BASE", f"{O}/base"); X = os.environ.get("NI_X", f"{PROJ}/out/swap_extract"); MV = f"{PROJ}/out/mv"; WS = L.WS
AG = "BwWK17cbHxwWBKZkUYvzxLcNQ1YVyaFezduWbtm2de6s"
BL = L.BLOCKS; DISC = ["B01", "B02", "B03", "B04", "B05", "B07"]; CONF = ["B08", "B09", "B10", "B11", "B12"]; VALID = DISC + CONF   # B06 is masked everywhere
END_MS = 1791430205000   # last trade in the corpus (2026-10-08 03:30:05)
os.makedirs(BASE, exist_ok=True)
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 60); pd.set_option("display.max_rows", 300); pd.set_option("display.max_colwidth", 60)
def con(mem="5GB", threads=4, db=None):
    import duckdb; c = duckdb.connect(db) if db else duckdb.connect(); c.execute(f"SET TimeZone='UTC'; SET temp_directory='{PROJ}/duckdb_tmp'; SET memory_limit='{mem}'; SET threads={threads}; SET preserve_insertion_order=false"); return c
def put(c, q, path, order=None):
    """atomic COPY to parquet; resumable callers test os.path.exists(path)"""
    c.execute(f"COPY ({q}{' ORDER BY ' + order if order else ''}) TO '{path}.tmp' (FORMAT PARQUET, COMPRESSION ZSTD)"); os.replace(path + ".tmp", path)
def ms(x): return int(L.ts(x).timestamp() * 1000)
def bw(b): return ms(L.WIN[b][0]), ms(L.WIN[b][1]) + 1000   # [start, end) in ms
class Log(L.Log):
    def __init__(self, name): super().__init__(f"{O}/{name}.txt"); self.t0 = time.time(); self(f"# {name}  started {time.strftime('%Y-%m-%d %H:%M:%S UTC', time.gmtime())}")
    def done(self): self(f"# FINISHED in {time.time() - self.t0:.0f}s")
def MASK():   # dropout bins (c1g + empty + guards); bin = slot // 150 (about 47 s), NOT a clock unit
    return np.array(sorted(pd.read_parquet(f"{PROJ}/out/coverage/d1_mask_bins.parquet").bin))
def MASKTAB():
    """bin, cb = number of masked bins up to and including it; a window [a, z] of bins holds cb(z) - cb(a - 1) masked bins"""
    m = MASK(); r = np.arange(m.min() - 100, max(m.max(), 451_900_000 // 150 + 9000) + 100); return pd.DataFrame({"bin": r, "cb": np.isin(r, m).cumsum()})
MSKSQL = lambda slot: f"(((SELECT cb FROM mb WHERE bin = {slot} // 150 + 13) - (SELECT cb FROM mb WHERE bin = {slot} // 150 - 1) > 0)::INT + ((SELECT cb FROM mb WHERE bin = {slot} // 150 + 76) - (SELECT cb FROM mb WHERE bin = {slot} // 150 - 1) > 15)::INT)"   # > 0 iff any masked bin in the first ~11 min or > 20% masked bins in the first hour
def wilson(k, n, z=1.96):
    if n == 0: return (np.nan, np.nan)
    p = k / n; d = 1 + z * z / n; c = p + z * z / (2 * n); h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)); return ((c - h) / d, (c + h) / d)
def cboot(df, cl, fn, B=1000, seed=0):
    """cluster bootstrap: fn(weights array aligned with df) -> statistic(s)"""
    g, u = pd.factorize(df[cl]); rng = np.random.default_rng(seed); n = len(u); r = [fn(np.bincount(rng.integers(0, n, n), minlength=n)[g]) for _ in range(B)]; return np.nanpercentile(np.array(r, float), [2.5, 97.5], axis=0)
