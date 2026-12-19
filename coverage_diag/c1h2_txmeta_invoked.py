#!/usr/bin/env python3
"""c1h2_txmeta_invoked.py -- POST HOC descriptive follow-up of c1h (2026-12-09): is txmeta's selection 'transactions that INVOKE the pump program'?  For the classified census sample (c1d cache: pump_invoked flag,
instruction names) on txmeta days, cross-tab presence in txmeta by pump_invoked and by event family.  Read-only.  Output out/coverage/c1h2_txmeta_invoked.txt."""
import json, re, pandas as pd, duckdb
PROJ = "."; OUT = f"{PROJ}/out/coverage"
rng_ = {f: (pd.Timestamp(a), pd.Timestamp(b)) for f, (a, b) in json.load(open(f"{PROJ}/out/suite/txmeta_ranges.json")).items()}
smp = pd.read_csv(f"{OUT}/census_class_sample.csv"); cache = json.load(open(f"{OUT}/c1d_cache.json")); miss = pd.read_csv(f"{OUT}/census_missing.csv")
tr = pd.concat([pd.read_csv(f"{OUT}/census/truth_{w}.csv") for w in smp.wid.unique()]); slot = dict(zip(tr.signature, tr.slot))
con = duckdb.connect(); con.execute("SET TimeZone='UTC'; SET memory_limit='3GB'; SET threads=3")
rows = []
for w, g in smp.groupby("wid"):
    sl = pd.read_csv(f"{OUT}/census/slots_{w}.csv"); sl = sl[sl.status == "ok"]; t0 = pd.to_datetime(sl.blockTime.min(), unit="s", utc=True); t1 = pd.to_datetime(sl.blockTime.max(), unit="s", utc=True)
    part = [f for f, (a, b) in rng_.items() if b >= t0 and a <= t1]
    if not part: continue
    lst = ",".join(f"'{f}'" for f in part); sigs = g.sig.tolist()
    con.execute("SELECT 1").fetchall(); con.register("s", pd.DataFrame({"signature": sigs, "slot": [slot.get(x) for x in sigs]}))
    X = set(con.execute(f"SELECT DISTINCT t.signature FROM read_parquet([{lst}]) t JOIN s USING (slot, signature)").df().signature); con.unregister("s")
    for r in g.itertuples():
        c = cache.get(r.sig, {})
        if c.get("status") != "ok": continue
        nm = {n for p in c["names"] for n in p.split("+")}
        rows.append({"wid": w, "kind": r.kind, "invoked": bool(c.get("pump_invoked")), "family": any(re.match(r"^(Buy|Sell|Create)", n) for n in nm), "in_txmeta": r.sig in X})
D = pd.DataFrame(rows); D.to_csv(f"{OUT}/c1h2_sample_in_txmeta.csv", index=False)   # per-transaction table (added 2026-12-09 for step 1D; output text unchanged)
with open(f"{OUT}/c1h2_txmeta_invoked.txt", "w") as f:
    s = f"# c1h2: classified census sample on txmeta days: {len(D)} transactions in {D.wid.nunique()} windows\n"
    s += "presence in txmeta by kind x pump_invoked (share in txmeta, n):\n" + D.groupby(["kind", "invoked"]).in_txmeta.agg(["mean", "size"]).to_string() + "\n"
    s += "\npresence in txmeta by kind x event family (Buy*/Sell*/Create* in the instruction set):\n" + D.groupby(["kind", "family"]).in_txmeta.agg(["mean", "size"]).to_string() + "\n"
    s += "\nmisses that INVOKE pump, by window (share in txmeta, n):\n" + D[(D.kind == "miss") & D.invoked].groupby("wid").in_txmeta.agg(["mean", "size"]).to_string() + "\n"
    f.write(s); print(s)
