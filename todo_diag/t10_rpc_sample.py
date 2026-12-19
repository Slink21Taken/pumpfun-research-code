#!/usr/bin/env python3
"""t10_rpc_sample.py -- T10 RPC part (PREREG A5 + A5.2): 30 wallets, on-chain pump-mint token movements in the clean window 2026-09-07 16:30 -> 09-08 12:09 UTC vs local trade rows and local transfer rows (signature, mint).
Wallets: >= 5 and <= 100 deduped trade rows in the window, random order (seed 20261208); first 30 whose window is reachable in <= 6 signature pages and that have >= 1 in-window signature are scored; the others are counted.
Per wallet: up to 40 randomly chosen in-window successful transactions; on-chain movement = (signature, mint) with mint ending 'pump' and a non-zero owner balance change for that wallet.  Output out/todo/t10_rpc_sample.txt / .csv"""
import sys, glob, time, calendar
sys.path.insert(0, "."); sys.path.insert(0, "./todo_diag")
import numpy as np, pandas as pd, duckdb
import rpc_lib as R
PROJ = "."
ROOT = glob.glob(f"{PROJ}/hf_cache/datasets--Slinky21--Pumpfun_v2_dataset/snapshots/*/p01_2026-08_to_2026-11")[0]
LOG = open(f"{PROJ}/out/todo/t10_rpc_sample.txt", "w")
def P(*a):
    s = " ".join(str(x) for x in a); print(s, flush=True); LOG.write(s + "\n"); LOG.flush()
con = duckdb.connect(); con.execute("SET TimeZone='UTC'; SET memory_limit='4GB'; SET threads=4; SET temp_directory='./duckdb_tmp'; SET preserve_insertion_order=false")
T0, T1 = "2026-09-07 16:30:00+00", "2026-09-08 12:09:00+00"; t0 = calendar.timegm(time.strptime("2026-09-07 16:30:00", "%Y-%m-%d %H:%M:%S")); t1 = calendar.timegm(time.strptime("2026-09-08 12:09:00", "%Y-%m-%d %H:%M:%S"))   # A5.3: the transfer table ends 09-08 12:09:57
F = lambda t: sorted(glob.glob(f"{ROOT}/2026-09_d01-12/{t}/*.parquet"))
con.execute(f"""CREATE TABLE ltr AS SELECT DISTINCT signature, mint, trade_user u FROM (SELECT *, row_number() OVER (PARTITION BY payload_hash ORDER BY block_time) rn FROM read_parquet({F('trade')!r}) WHERE block_time BETWEEN TIMESTAMPTZ '{T0}' AND TIMESTAMPTZ '{T1}') WHERE rn = 1""")
con.execute(f"CREATE TABLE lxf AS SELECT DISTINCT signature, token_address mint FROM read_parquet({F('other')!r}) WHERE block_time BETWEEN TIMESTAMPTZ '{T0}' AND TIMESTAMPTZ '{T1}'")
cand = con.execute("SELECT u FROM ltr GROUP BY u HAVING count(*) BETWEEN 5 AND 100 ORDER BY hash(u || '20261208') LIMIT 400").df().u.tolist()
P(f"# t10_rpc_sample {time.strftime('%Y-%m-%d %H:%M:%S UTC', time.gmtime())}; window {T0} -> {T1}; candidate wallets (random order) {len(cand)}")
rng = np.random.default_rng(20261208); units = []; scored = 0; skipped = {"window_not_reached": 0, "no_in_window_sig": 0}
for w in cand:
    if scored >= 30 or R.N_SENT[0] > 2200: break
    sig = []; before = None; reached = False
    for page in range(6):
        p = {"limit": 1000}
        if before: p["before"] = before
        r = R.rpc("getSignaturesForAddress", [w, p]).get("result") or []
        sig += r
        if len(r) < 1000 or (r and (r[-1].get("blockTime") or 0) < t0): reached = True; break
        before = r[-1]["signature"]
    if not reached: skipped["window_not_reached"] += 1; continue
    inw = [s for s in sig if s.get("blockTime") and t0 <= s["blockTime"] <= t1 and not s.get("err")]
    if not inw: skipped["no_in_window_sig"] += 1; continue
    pick = [inw[i] for i in rng.permutation(len(inw))[:40]]; scored += 1; nmv = 0
    for s in pick:
        tx = R.get_tx(s["signature"]).get("result")
        if not tx or not tx.get("meta") or tx["meta"].get("err"): continue
        m = tx["meta"]; d = {}
        for b in m.get("preTokenBalances", []):
            if b.get("owner") == w and b["mint"].endswith("pump"): d[b["mint"]] = d.get(b["mint"], 0) - float(b["uiTokenAmount"].get("uiAmount") or 0)
        for b in m.get("postTokenBalances", []):
            if b.get("owner") == w and b["mint"].endswith("pump"): d[b["mint"]] = d.get(b["mint"], 0) + float(b["uiTokenAmount"].get("uiAmount") or 0)
        for mint, v in d.items():
            if abs(v) > 0: units.append(dict(wallet=w, signature=s["signature"], mint=mint, delta=v)); nmv += 1
    P(f"  wallet {scored}/30 {w[:8]}: in-window signatures {len(inw)}, decoded {len(pick)}, on-chain pump-mint movements {nmv}   [sent {R.N_SENT[0]}, cached {R.N_CACHED[0]}]")
U = pd.DataFrame(units); P(f"\nwallets scored {scored}; skipped {skipped}; on-chain pump-mint movement units {len(U):,} over {U.signature.nunique() if len(U) else 0:,} signatures")
if len(U):
    con.register("u", U); r = con.execute("""SELECT count(*) n, avg((EXISTS (SELECT 1 FROM ltr t WHERE t.signature = u.signature AND t.mint = u.mint))::INT) cap_trade, avg((EXISTS (SELECT 1 FROM lxf x WHERE x.signature = u.signature AND x.mint = u.mint))::INT) cap_xfer,
        avg((EXISTS (SELECT 1 FROM ltr t WHERE t.signature = u.signature AND t.mint = u.mint) OR EXISTS (SELECT 1 FROM lxf x WHERE x.signature = u.signature AND x.mint = u.mint))::INT) cap_either FROM u""").fetchone()
    P(f"capture of on-chain pump-mint movements: by the TRADE table {r[1]:.3f}; by the TRANSFER table {r[2]:.3f}; by either {r[3]:.3f}  (n {r[0]:,})")
    P(f"   trade-table capture {'>= 95%: absence inference VALID' if r[1] >= .95 else '< 95%: NOT valid'}; transfer-table capture {'>= 95%: absence inference VALID' if r[2] >= .95 else '< 95%: absence of a transfer row does NOT imply no transfer'}")
    con.execute("SELECT 1").fetchall()   # (fix) a fetchone() result was left open -> ResourceInUseException on register in the first run
    con.register("u2", U); x = con.execute("""SELECT (EXISTS (SELECT 1 FROM ltr t WHERE t.signature = u2.signature AND t.mint = u2.mint)) in_trade, (u2.delta > 0) is_increase, count(*) n, avg((EXISTS (SELECT 1 FROM lxf x WHERE x.signature = u2.signature AND x.mint = u2.mint))::INT) xfer_cap FROM u2 GROUP BY 1, 2 ORDER BY 1, 2""").df()
    P("transfer-table capture split by (movement has a curve trade row?, wallet balance increased?):"); P(x.round(4).to_string(index=False))
    U.to_csv(f"{PROJ}/out/todo/t10_rpc_sample.csv", index=False)
P(f"RPC requests sent {R.N_SENT[0]}, cached {R.N_CACHED[0]}"); LOG.close()
