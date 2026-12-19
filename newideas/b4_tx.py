#!/usr/bin/env python3
"""b4_tx.py <blocks B07..B12> -- tx_<b>.parquet: priority fee, labelled tip and landing service (tip_provider code, 21.11) of every curve trade within 24 h of creation, joined on (slot, tx_index); also the extra program of the transaction (client)."""
from nlib import *; import json
R = json.load(open(f"{PROJ}/out/suite/txmeta_ranges.json")); u = {}; [u.setdefault(os.path.basename(f), (f, pd.Timestamp(a), pd.Timestamp(z))) for f, (a, z) in R.items()]
STD = "('11111111111111111111111111111111','ComputeBudget111111111111111111111111111111','TokenkegQfeZyiNwAJbNbGKPFXCWuBvf9Ss623VQ5DA','TokenzQdBNbLqP5VEhdkAS6EPFLC1PHnBqCXEpPxuEb','ATokenGPvbdGVxr1b2hvZbsiqW5xWH25efTNsLJA8knL','6EF8rrecthR5Dkzon8Nwu78hRvfCKubJ14M5uBEwF6P','pfeeUxB6jkeY1Hxd7CsFCAjcbHA9rWtchMGdZ6VojVZ')"
for b in sys.argv[1:]:
    if os.path.exists(f"{BASE}/tx_{b}.parquet"): continue
    t0 = time.time(); c = con("5GB"); fs = sorted(f for f, a, z in u.values() if z >= L.ts(L.WIN[b][0]) and a <= L.ts(L.WIN[b][1]) + pd.Timedelta(hours=25))
    c.execute(f"CREATE TABLE k AS SELECT t.mid, t.seq, t.slot, t.txi FROM '{BASE}/tr_{b}.parquet' t JOIN '{BASE}/la.parquet' la USING (mid) WHERE t.ok AND t.t <= la.ct + 86400000 AND t.txi > 0")
    c.execute("CREATE TABLE m (slot INTEGER, txi INTEGER, pf BIGINT, tip BIGINT, tp SMALLINT, ns SMALLINT, up VARCHAR)")
    for f in fs: c.execute(f"INSERT INTO m SELECT slot, tx_index, any_value(priority_fee), any_value(coalesce(tip_amount, 0)), any_value(coalesce(tip_provider, 0)), any_value(num_signers), any_value(unique_programs) FROM read_parquet('{f}') x WHERE EXISTS (SELECT 1 FROM (SELECT DISTINCT slot, txi FROM k) q WHERE q.slot = x.slot AND q.txi = x.tx_index) GROUP BY 1, 2")
    c.execute(f"CREATE TABLE cl AS SELECT up, coalesce(left(string_agg(x, '+' ORDER BY x) FILTER (x NOT IN {STD} AND x <> ''), 8), 'plain') cli FROM (SELECT up, unnest(string_split(up, ',')) x FROM (SELECT DISTINCT up FROM m WHERE up IS NOT NULL)) GROUP BY 1")
    put(c, "SELECT k.mid, k.seq, any_value(m.pf) pf, any_value(m.tip) tip, any_value(m.tp) tp, any_value(m.ns) ns, any_value(cl.cli) cli FROM k JOIN m USING (slot, txi) LEFT JOIN cl USING (up) GROUP BY 1, 2", f"{BASE}/tx_{b}.parquet", "mid, seq"); n = c.execute(f"SELECT (SELECT count(*) FROM '{BASE}/tx_{b}.parquet') / (SELECT count(*) FROM k)").fetchall()[0][0]; print(b, len(fs), "txmeta files; share of trades matched", round(n, 4), f"{time.time() - t0:.0f}s", flush=True); c.close()
print("b4 FINISHED", flush=True)
