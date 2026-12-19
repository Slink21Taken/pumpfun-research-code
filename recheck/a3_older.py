#!/usr/bin/env python3
"""a3_older.py <mv0|td1|c14|c17|td2|y2> -- runs the ORIGINAL older scripts on creator := signer. Only paths are redirected in memory (data root -> out/recheck/root, out/mv -> out/recheck/mv, swap extract's pools.parquet -> creator := launcher); the code is executed as it is.
 c14 = the '# C14 / C29' part of mv/s3_meteora.py only."""
import sys, os; P0 = "."; [sys.path.insert(0, f"{P0}/{x}") for x in ("swap_run", "mv", "claims_suite")]
import swap_lib as L; R = f"{P0}/out/recheck"; ORIG = L.ROOT; L.ROOT = f"{R}/root/{os.path.relpath(ORIG, P0)}"; os.makedirs(f"{R}/mv", exist_ok=True); part = sys.argv[1]
fix = lambda s: s.replace("out/mv", "out/recheck/mv").replace("out/recheck/recheck", "out/recheck")
if part == "mv0":
    for d in ("buys50", "feat", "gradsig", "day"): os.makedirs(f"{R}/mv/{d}", exist_ok=True)
    exec(compile(fix(open(f"{P0}/mv/mv0_build.py").read()), "mv0", "exec"), {"__name__": "__main__"}); sys.exit()
if part == "y2":
    import duckdb, glob; X = f"{P0}/out/swap_extract"; N = f"{R}/xA"
    for f in os.listdir(X):
        if f != "pools.parquet" and not os.path.lexists(f"{N}/{f}"): os.symlink(os.path.abspath(f"{X}/{f}"), f"{N}/{f}")
    duckdb.sql(f"COPY (SELECT p.* REPLACE (coalesce(l.creator, p.creator) AS creator) FROM '{X}/pools.parquet' p LEFT JOIN '{R}/mv/launch.parquet' l USING (mint)) TO '{N}/pools.parquet' (FORMAT PARQUET)")
    import i_lib as I; I.X = N; I.POOLS = f"'{N}/pools.parquet'"; I.ROWS = f"read_parquet('{N}/rows/*.parquet')"; I.WAL = f"'{N}/wallets.parquet'"; I.O = f"{R}/y2A"; os.makedirs(I.O, exist_ok=True); I.rows = (lambda g: lambda a, z: [x.replace(X, N) for x in g(a, z)])(I.rows); s = open(f"{P0}/swap_run/y2_extract_claims.py").read(); s = s[:s.index("# E3 curve holders")] + 'P("FINISHED")\n'; exec(compile(s, "y2", "exec"), {"__name__": "__main__"}); sys.exit()
import mv_lib as M; M.O = f"{R}/mv"; s = {"td1": "td1_light.py", "c14": "s3_meteora.py", "c17": "td3_rest.py", "td2": "td2_p1.py"}[part]; s = open(f"{P0}/mv/{s}").read()
if part == "c14": s = s[:s.index('W = {"SEP gate"')] + s[s.index("# C14 / C29"):]
sys.argv = ["x", part]; exec(compile(fix(s), part, "exec"), {"__name__": "__main__"})
