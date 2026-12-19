import sys, os; sys.path.insert(0, "./claims_suite"); import swap_lib as L, pandas as pd, numpy as np
X = f"{L.PROJ}/out/swap_extract"; ROWS = f"read_parquet('{X}/rows/*.parquet')"; POOLS = f"'{X}/pools.parquet'"; WAL = f"'{X}/wallets.parquet'"; O = f"{L.PROJ}/out/swap_run"; os.makedirs(O, exist_ok=True); B = L.BLOCKS; WS = L.WS
def con(mem="3GB"): c = L.connect(); c.execute(f"SET memory_limit='{mem}'"); return c
def rows(t0, t1):   # extract files overlapping [t0, t1]
    import glob; R = L.ranges("swap"); return [f"{X}/rows/{os.path.basename(f)}" for f, (a, z) in R.items() if z >= L.ts(t0) and a <= L.ts(t1)]
