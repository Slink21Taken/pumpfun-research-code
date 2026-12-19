"""swap_lib.py -- shared helpers of the swap suite (extended_validation.txt section 19): blocks, file ranges, file lists, holes."""
import glob, json, os
import pandas as pd, duckdb
PROJ = "."; OUT = f"{PROJ}/out/swap_suite"; os.makedirs(OUT, exist_ok=True)
ROOT = glob.glob(f"{PROJ}/hf_cache/datasets--Slinky21--Pumpfun_v2_dataset/snapshots/*/p01_2026-08_to_2026-11")[0]; WS = "So11111111111111111111111111111111111111112"
STARTS = ["2026-08-09", "2026-08-14", "2026-08-19", "2026-08-24", "2026-08-29", "2026-09-03", "2026-09-08", "2026-09-13", "2026-09-18", "2026-09-23", "2026-09-28", "2026-10-03", "2026-10-08"]
F = "%Y-%m-%d %H:%M:%S+00"
WIN = {"SEP": ["2026-09-07 16:30:00+00", "2026-09-12 15:04:00+00"]}
WIN.update({f"B{i+1:02d}": [f"{STARTS[i]} 00:00:00+00", (pd.Timestamp(STARTS[i + 1], tz="UTC") - pd.Timedelta(seconds=1)).strftime(F)] for i in range(12)})
BLOCKS = [b for b in WIN if b != "SEP"]
def connect():
    con = duckdb.connect(); con.execute(f"SET TimeZone='UTC'; SET temp_directory='{PROJ}/duckdb_tmp'; SET memory_limit='4GB'; SET threads=3; SET preserve_insertion_order=false"); return con
def ranges(table):
    """{path: (tmin, tmax)}; trade/create/graduate from coverage_manifest.csv, swap measured once per file (cache keyed by path + size)."""
    if table != "swap":
        m = pd.read_csv(f"{PROJ}/out/improvements/coverage_manifest.csv", parse_dates=["tmin", "tmax"]); m = m[m.table == table]
        p = {os.path.basename(f): f for f in glob.glob(f"{ROOT}/*/{table}/*.parquet")}; assert set(m.file) <= set(p), f"{table}: manifest files missing on disk"
        return {p[r.file]: (r.tmin, r.tmax) for r in m.itertuples()}
    cp = f"{OUT}/swap_ranges.json"; c = json.load(open(cp)) if os.path.exists(cp) else {}; con = connect(); out = {}
    for f in sorted(glob.glob(f"{ROOT}/*/swap/*.parquet")):
        k = f"{f}|{os.path.getsize(f)}"
        if k not in c:
            x = con.execute(f"SELECT min(block_time), max(block_time), count(*) FROM read_parquet('{f}')").fetchall()[0]; c[k] = [pd.Timestamp(x[0]).tz_convert("UTC").isoformat(), pd.Timestamp(x[1]).tz_convert("UTC").isoformat(), x[2]]
        out[f] = (pd.Timestamp(c[k][0]), pd.Timestamp(c[k][1]))
    json.dump(c, open(cp, "w")); have = {os.path.basename(f) for f in out}
    for k, v in c.items():   # raw files deleted on 2026-12-12 (extended_validation.txt 20.13): their time ranges stay known, so the compact extract can still be located
        f = k.rsplit("|", 1)[0]
        if os.path.basename(f) not in have: out[f] = (pd.Timestamp(v[0]), pd.Timestamp(v[1])); have.add(os.path.basename(f))
    return out
_R = {}
def ts(x):
    x = pd.Timestamp(x); return x if x.tzinfo else x.tz_localize("UTC")
def files(table, t0, t1, only=None):
    if table not in _R: _R[table] = ranges(table)
    return sorted(f for f, (a, b) in _R[table].items() if b >= ts(t0) and a <= ts(t1) and (only is None or f"/{only}/" in f))
def union(table):
    if table not in _R: _R[table] = ranges(table)
    out = []
    for a, b in sorted(_R[table].values()):
        if out and a <= out[-1][1]: out[-1][1] = max(out[-1][1], b)
        else: out.append([a, b])
    return out
def holes(table, minutes=30):
    u = union(table); return [(u[i][1], u[i + 1][0]) for i in range(len(u) - 1) if u[i + 1][0] - u[i][1] > pd.Timedelta(minutes=minutes)]
def cover(table, t0, t1):
    t0, t1 = ts(t0), ts(t1); return sum((max(min(b, t1) - max(a, t0), pd.Timedelta(0)) for a, b in union(table)), pd.Timedelta(0)) / (t1 - t0)
class Log:
    def __init__(self, path): self.f = open(path, "w")
    def __call__(self, *a):
        s = " ".join(str(x) for x in a); print(s, flush=True); self.f.write(s + "\n"); self.f.flush()
