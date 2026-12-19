#!/usr/bin/env python3
"""b2_older.py <y2|f|g|h> -- runs the ORIGINAL swap_run/y2_extract_claims.py and parts of swap_run/i_c_rest.py on the pool data without boost-vault swaps (paths redirected in memory, code unchanged)."""
import sys, os; P0 = "."; [sys.path.insert(0, f"{P0}/{x}") for x in ("swap_run", "claims_suite")]; import i_lib as I
X, N = I.X, f"{P0}/out/recheck/xB"; I.X = N; I.POOLS = f"'{N}/pools.parquet'"; I.ROWS = f"read_parquet('{N}/rows/*.parquet')"; I.WAL = f"'{N}/wallets.parquet'"; I.O = f"{P0}/out/recheck/noboost"; os.makedirs(I.O, exist_ok=True); I.rows = (lambda g: lambda a, z: [x.replace(X, N) for x in g(a, z)])(I.rows); k = sys.argv[1]
s = open(f"{P0}/swap_run/{'y2_extract_claims.py' if k == 'y2' else 'i_c_rest.py'}").read(); sys.argv = ["x"] + ([] if k == "y2" else [k]); exec(compile(s, k, "exec"), {"__name__": "__main__"})
