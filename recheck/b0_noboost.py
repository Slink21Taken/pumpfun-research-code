#!/usr/bin/env python3
"""b0_noboost.py -- compact pool data without the swaps of the boost vaults: out/recheck/xB/ (rows rewritten, everything else linked)."""
import sys, os; sys.path.insert(0, "./newideas"); from nlib import *
N = f"{PROJ}/out/recheck/xB"; os.makedirs(f"{N}/rows", exist_ok=True); c = con("4GB", 3); c.execute(f"CREATE TABLE v AS SELECT pid, wid FROM '{BASE}/boost.parquet'"); a = b = 0; G = open(f"{PROJ}/out/recheck/b0_noboost.txt", "w")
for f in os.listdir(X):
    if f != "rows" and not os.path.lexists(f"{N}/{f}"): os.symlink(os.path.abspath(f"{X}/{f}"), f"{N}/{f}")
for f in sorted(glob.glob(f"{X}/rows/*.parquet")):
    o = f"{N}/rows/{os.path.basename(f)}"
    if not os.path.exists(o): put(c, f"SELECT r.* FROM read_parquet('{f}') r ANTI JOIN v ON v.pid = r.pid AND v.wid = r.wid", o, "pid, slot, tx_index")
    x, y = c.execute(f"SELECT (SELECT count(*) FROM '{f}'), (SELECT count(*) FROM '{o}')").fetchall()[0]; a += x; b += y
s = f"rows {a:,} -> {b:,}; removed {a - b:,} ({(a - b) / a:.3%}); expected from boost.parquet {c.execute(f'''SELECT sum(n) FROM '{BASE}/boost.parquet' ''').fetchall()[0][0]:,.0f}"; print(s); G.write(s + "\n")
