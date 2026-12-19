#!/usr/bin/env python3
"""a0_stage.py -- inputs for part A: create files with creator := first signer (txmeta), everything else by link.  out/recheck/flat/{create,trade,graduate} for the suite launcher (SUITE_STAGE) and out/recheck/root/ (same folder structure as the project: hf_cache, out) for the older scripts with relative paths."""
import sys, os, glob, json; sys.path.insert(0, "./newideas"); from nlib import *
R = f"{PROJ}/out/recheck"; LOGF = open(f"{R}/a0_stage.txt", "w")
def P(*a): s = " ".join(map(str, a)); print(s, flush=True); LOGF.write(s + "\n")
c = con("5GB"); cf = sorted(glob.glob(f"{L.ROOT}/*/create/*.parquet")); J = json.load(open(f"{PROJ}/out/suite/txmeta_ranges.json")); u = {}; [u.setdefault(os.path.basename(f), (f, pd.Timestamp(z))) for f, (a, z) in J.items()]; tx = sorted(f for f, z in u.values() if z >= L.ts("2026-09-08"))
if not os.path.exists(f"{R}/signer.parquet"):
    c.execute(f"CREATE TABLE q AS SELECT DISTINCT signature FROM read_parquet({cf!r}) WHERE block_time >= TIMESTAMPTZ '2026-09-07 23:00:00+00'"); c.execute("CREATE TABLE m (signature VARCHAR, signer VARCHAR)")
    for f in tx: c.execute(f"INSERT INTO m SELECT x.signature, x.first_signer FROM read_parquet('{f}') x JOIN q USING (signature)")
    put(c, "SELECT signature, any_value(signer) signer FROM m WHERE signer IS NOT NULL AND signer <> '' GROUP BY 1", f"{R}/signer.parquet")
c.execute(f"CREATE TABLE s AS SELECT * FROM '{R}/signer.parquet'"); P("signers", c.execute("SELECT count(*) FROM s").fetchall())
for t in ("create", "trade", "graduate"): os.makedirs(f"{R}/flat/{t}", exist_ok=True)
rel = os.path.relpath(L.ROOT, PROJ); n = ch = 0
for f in sorted(glob.glob(f"{L.ROOT}/*/*/*.parquet")):
    dd, t, b = f.split("/")[-3:]; d = f"{R}/root/{rel}/{dd}/{t}"; os.makedirs(d, exist_ok=True)
    if t == "create":
        o = f"{R}/flat/create/{b}"
        if not os.path.exists(o): c.execute(f"COPY (SELECT x.* REPLACE (coalesce(s.signer, x.creator) AS creator) FROM read_parquet('{f}') x LEFT JOIN s USING (signature)) TO '{o}.tmp' (FORMAT PARQUET, COMPRESSION ZSTD)"); os.replace(o + ".tmp", o)
        a, b_, k = c.execute(f"SELECT (SELECT count(*) FROM read_parquet('{f}')), (SELECT count(*) FROM '{o}'), (SELECT count(*) FROM read_parquet('{f}') x JOIN s USING (signature) WHERE s.signer IS DISTINCT FROM x.creator)").fetchall()[0]; assert a == b_, f; n += a; ch += k; P(f"{b} rows {a:,} creator replaced {k:,}"); src = o
    else:
        src = f
        if t in ("trade", "graduate") and not os.path.lexists(f"{R}/flat/{t}/{b}"): os.symlink(os.path.abspath(f), f"{R}/flat/{t}/{b}")
    if not os.path.lexists(f"{d}/{b}"): os.symlink(os.path.abspath(src), f"{d}/{b}")
for x in ("out/regime_scan_full", "out/suite", "out/improvements", "out/coverage"):
    os.makedirs(f"{R}/root/out", exist_ok=True)
    if not os.path.lexists(f"{R}/root/{x}"): os.symlink(os.path.abspath(f"{PROJ}/{x}"), f"{R}/root/{x}")
P(f"TOTAL create rows {n:,}; creator replaced in {ch:,}")
