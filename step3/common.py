"""step3/common.py -- shared helpers for Round-5 step 3 (section 16, amendment A3).  Independent code path: pyarrow + pandas/numpy, no DuckDB, written without opening todo_diag/universe.py.
Only file discovery (hole manifest + the two HF cache roots) and a time-filtered column read live here."""
import glob, os
import pandas as pd, pyarrow as pa, pyarrow.parquet as pq, pyarrow.compute as pc
PROJ = "."; OUT = f"{PROJ}/out/step3"; os.makedirs(OUT, exist_ok=True)
AGENT = "BwWK17cbHxwWBKZkUYvzxLcNQ1YVyaFezduWbtm2de6s"
PUMP = "6EF8rrecthR5Dkzon8Nwu78hRvfCKubJ14M5uBEwF6P"
MAN = pd.read_csv(f"{PROJ}/out/improvements/coverage_manifest.csv", parse_dates=["tmin", "tmax"])
_ROOTS = glob.glob(f"{PROJ}/hf_cache/datasets--Slinky21--Pumpfun_v2_dataset/snapshots/*/p01_2026-08_to_2026-11") + glob.glob(f"{PROJ}/hf_cache/hub/datasets--Slinky21--Pumpfun_v2_dataset/snapshots/*/p01_2026-08_to_2026-11")
PATH = {}
for _r in _ROOTS:
    for _f in glob.glob(f"{_r}/*/*/*.parquet"): PATH.setdefault((_f.split("/")[-2], os.path.basename(_f)), _f)
BLOCKS = {f"B{i+1:02d}": (pd.Timestamp(d, tz="UTC"), pd.Timestamp(e, tz="UTC")) for i, (d, e) in enumerate(zip(
    ["2026-08-09", "2026-08-14", "2026-08-19", "2026-08-24", "2026-08-29", "2026-09-03", "2026-09-08", "2026-09-13", "2026-09-18", "2026-09-23", "2026-09-28", "2026-10-03"],
    ["2026-08-14", "2026-08-19", "2026-08-24", "2026-08-29", "2026-09-03", "2026-09-08", "2026-09-13", "2026-09-18", "2026-09-23", "2026-09-28", "2026-10-03", "2026-10-08"]))}
SEP = (pd.Timestamp("2026-09-07 16:30", tz="UTC"), pd.Timestamp("2026-09-12 15:04", tz="UTC"))

def files(table, t0, t1):
    """manifest files of `table` whose [tmin, tmax] overlaps [t0, t1] (inclusive), as local paths, time-sorted; raises if a manifest file is missing locally."""
    m = MAN[(MAN.table == table) & (MAN.tmax >= t0) & (MAN.tmin <= t1)].sort_values("file")
    out = []
    for f in m.file:
        p = PATH.get((table, f))
        if p is None: raise FileNotFoundError(f"{table}/{f} not local")
        out.append(p)
    return out

def read(table, t0, t1, cols, extra_filter=None):
    """rows of `table` with t0 <= block_time < t1 from every overlapping file (no dedup), as one pyarrow Table; extra_filter = pyarrow compute expression."""
    flt = (pc.field("block_time") >= pa.scalar(t0.to_pydatetime(), pa.timestamp("us", tz="UTC"))) & (pc.field("block_time") < pa.scalar(t1.to_pydatetime(), pa.timestamp("us", tz="UTC")))
    if extra_filter is not None: flt = flt & extra_filter
    parts = [pq.read_table(f, columns=cols, filters=flt) for f in files(table, t0, t1)]
    parts = [x for x in parts if x.num_rows]
    return pa.concat_tables(parts) if parts else pq.read_table(files(table, t0, t1)[0], columns=cols).slice(0, 0)
