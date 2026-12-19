#!/usr/bin/env python3
"""u7_inline_diags.py -- the diagnostics that were first run inline during the separate analysis (2026-12-13), saved and rerun so their output is on record (new_ideas_results.txt 25.D).
 D1 checks before the run (population N, app shares, side programs, instruction values, tip codes)   D2 dust breakdown by app and by wallet size   D3 the S1 dust groups as hour slices of two tokens
 D4 the dust tokens   D5 signatures + first on-chain look at 9 transactions (rpc_lib cache: nothing new is sent if cached)   D6 top-200 of the S3 forest by block.   Descriptive only, after the scans."""
import sys; sys.path.insert(0, "./pattern_scan"); sys.path.insert(0, "./todo_diag")
from u_lib import *
import duckdb, json
from rpc_lib import get_tx, N_SENT, N_CACHED
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30); pd.set_option("display.max_colwidth", 60)
P = Log("u7_inline_diags"); c = duckdb.connect(); c.execute("SET threads=2; SET memory_limit='2GB'"); B = BASE
P("\nD1 CHECKS BEFORE THE RUN")
for b in ["B01", "B07"]:
    P(b, "population N in lab_:", c.execute(f"SELECT count(*) FROM '{B}/lab_{b}.parquet' WHERE NOT may AND NOT zr AND n_curve > 0 AND msk = 0 AND full24 AND NOT coalesce(gt - ct <= 1000, false)").fetchall(), "rows in cw_:", c.execute(f"SELECT count(*) FROM '{B}/cw_{b}.parquet'").fetchall())
P("B07 launches by creator field != signer (ln.pda):", c.execute(f"SELECT pda, count(*) FROM '{B}/ln.parquet' l JOIN '{B}/la.parquet' a USING (mid) WHERE a.lb = 'B07' GROUP BY 1 ORDER BY 1").fetchall())
P("B07 first buys by app:\n" + c.execute(f"SELECT app, count(*) n FROM '{B}/ap_B07.parquet' GROUP BY 1 ORDER BY 2 DESC").df().to_string())
P("B07 'direct + other' side programs (top 8):\n" + c.execute(f"SELECT c.side, count(*) n FROM '{B}/ap_B07.parquet' a JOIN '{B}/cl_B07.parquet' c USING (mid, seq) WHERE a.app = 'direct + other' GROUP BY 1 ORDER BY 2 DESC LIMIT 8").df().to_string())
P("B07 instruction values (pd) of S1-type apps (top 12):\n" + c.execute(f"SELECT c.pd, a.app, count(*) n FROM '{B}/ap_B07.parquet' a JOIN '{B}/cl_B07.parquet' c USING (mid, seq) WHERE a.app IN ('direct', 'direct + other', 'own program') GROUP BY 1, 2 ORDER BY 3 DESC LIMIT 12").df().to_string())
P("B07 landing-service codes (tp) of all curve trades (top 12):", c.execute(f"SELECT tp, count(*) n FROM '{B}/tx_B07.parquet' GROUP BY 1 ORDER BY 2 DESC LIMIT 12").fetchall())
P("\nD2 DUST BREAKDOWN (S1 table incl. planted apps)")
P(c.execute(f"SELECT d.app, count(*) n, avg(nosale::INT) nosale, avg(ret) ret, avg(xfer::INT) xfer, quantile_cont(buy, [.1, .25, .5, .75, .9]) buy_q, avg((s.sol < 1e-6)::INT) dust FROM '{SA}/s1d_B07.parquet' d JOIN '{SA}/s1_B07.parquet' s USING (mid, seq) GROUP BY 1 ORDER BY 2 DESC").df().to_string())
P(c.execute(f"SELECT s.npos, count(*) n, avg(nosale::INT) nosale FROM '{SA}/s1d_B07.parquet' d JOIN '{SA}/s1_B07.parquet' s USING (mid, seq) GROUP BY 1 ORDER BY 1").df().to_string())
P("S1 rows only:\n" + c.execute(f"SELECT s.sol < 1e-6 dust, s.npos = 1 one_position, count(*) n, avg(nosale::INT) nosale, avg(ret) ret FROM '{SA}/s1d_B07.parquet' d JOIN '{SA}/s1_B07.parquet' s USING (mid, seq) WHERE s.s1 GROUP BY 1, 2 ORDER BY 1, 2").df().to_string())
P("all B07 positions (rl_, non-creator, curve): no-sale share", c.execute(f"SELECT count(*), avg((ns = 0)::INT) FROM '{B}/rl_B07.parquet' WHERE role NOT IN ('a creator', 'g pool only')").fetchall())
P("\nD3 THE S1 DUST GROUPS (g300 5..49) ARE HOUR SLICES OF TWO TOKENS")
L = pd.read_parquet(f"{SA}/s1_hdb_labels.parquet"); S = pd.read_parquet(f"{SA}/s1_B07.parquet"); D = S.merge(L[["mid", "seq", "g300"]], on=["mid", "seq"])
du = D[(D.g300 >= 5) & (D.g300 <= 49)].copy(); du["ts"] = pd.to_datetime(du.t, unit="ms", utc=True)
P(du.groupby("g300").agg(rows=("mid", "size"), mids=("mid", "nunique"), mid=("mid", "first"), first=("ts", "min"), last=("ts", "max"), hr=("hr", lambda x: x.mode()[0]), ks_mode=("ks", lambda x: x.mode()[0]), ks_n=("ks", "nunique"),
      rk_med=("rk", "median"), ds_med=("ds", "median"), cu=("cu", "median"), nsig=("nsig", "median")).sort_values("first").to_string())
al = D[D.sol < 1e-6].copy(); al["ts"] = pd.to_datetime(al.t, unit="ms", utc=True)
P("all dust rows", len(al), "tokens", al.mid.nunique(), "by day:", al.ts.dt.strftime("%m-%d").value_counts().sort_index().to_dict()); P("dust rows per token:", al.groupby("mid").size().sort_values(ascending=False).head(5).to_dict())
P("hour of day:", al.hr.value_counts().sort_index().to_dict()); P("dust buys per (token, slot):", al.groupby(["mid", al.t]).size().value_counts().sort_index().head(10).to_dict(), "(t in ms; buys sharing a block time)")
P("\nD4 THE DUST TOKENS")
P(c.execute(f"""WITH d AS (SELECT mid, count(*) n, min(t) t0, max(t) t1 FROM '{SA}/s1_B07.parquet' WHERE sol < 1e-6 GROUP BY 1 HAVING count(*) > 100)
    SELECT la.mint, d.n, strftime(to_timestamp(la.ct / 1000) AT TIME ZONE 'UTC', '%m-%d %H:%M:%S') created_utc, strftime(to_timestamp(d.t0 / 1000) AT TIME ZONE 'UTC', '%m-%d %H:%M') dust_from_utc, strftime(to_timestamp(d.t1 / 1000) AT TIME ZONE 'UTC', '%m-%d %H:%M') dust_to_utc,
    la.gt IS NOT NULL graduated, strftime(to_timestamp(la.gt / 1000) AT TIME ZONE 'UTC', '%m-%d %H:%M') grad_utc, la.token_name, la.symbol, lb.n_curve, lb.dump, round(lb.pnl_l, 3) pnl_linked, round(lb.pnl_o, 3) pnl_outsiders, lb.nb_o
    FROM d JOIN '{B}/la.parquet' la USING (mid) JOIN '{B}/lab_B07.parquet' lb USING (mid) ORDER BY d.n DESC""").df().to_string())
P(c.execute(f"SELECT s.mid, count(*) n, count(DISTINCT cl.sg) first_signers, count(DISTINCT s.wid) wallets, avg(cl.ntr) trades_per_tx, mode(s.nsig) nsig, mode(s.cu) cu FROM '{SA}/s1_B07.parquet' s JOIN '{B}/cl_B07.parquet' cl USING (mid, seq) WHERE s.sol < 1e-6 GROUP BY 1 HAVING count(*) > 100 ORDER BY 2 DESC").df().to_string())
P("\nD5 FIRST ON-CHAIN LOOK: 3 dust transactions per token (signatures from txmeta by slot + tx_index; RPC answers from the rpc_lib cache)")
R = json.load(open(f"{PROJ}/out/suite/txmeta_ranges.json")); rows = []
for mid, name in [(1206698, "REAL"), (1099404, "UDGC"), (1212107, "CatOTD")]:
    q = c.execute(f"SELECT s.seq, t.slot, t.txi, t.t FROM '{SA}/s1_B07.parquet' s JOIN '{B}/tr_B07.parquet' t USING (mid, seq) WHERE s.mid = {mid} AND s.sol < 1e-6 ORDER BY hash(s.seq) LIMIT 3").df()
    for _, x in q.iterrows():
        ts = pd.Timestamp(int(x.t), unit="ms", tz="UTC")
        for f in [f for f, (a, z) in R.items() if pd.Timestamp(a) <= ts <= pd.Timestamp(z)]:
            s = c.execute(f"SELECT signature FROM read_parquet('{f}') WHERE slot = {x.slot} AND tx_index = {x.txi} LIMIT 1").fetchall()
            if s: rows.append((name, int(x.slot), int(x.txi), s[0][0])); break
for name, slot, txi, sig in rows:
    r = get_tx(sig).get("result")
    if not r: P(name, sig, "no result"); continue
    ks = r["transaction"]["message"]["accountKeys"]; sg = [k["pubkey"] for k in ks if k.get("signer")]; pre, post = r["meta"]["preBalances"], r["meta"]["postBalances"]; ch = {ks[i]["pubkey"]: post[i] - pre[i] for i in range(len(ks))}
    P(f"{name:6s} slot {slot} tx {txi} sig {sig[:20]}.. signers {sg} fee {r['meta']['fee']} | lamport change per signer {[ch[s] for s in sg]} | programs {sorted({ix.get('programId', '')[:8] for ix in r['transaction']['message']['instructions']})}")
P(f"RPC: {N_SENT[0]} sent, {N_CACHED[0]} from cache")
P("\nD6 S3 FOREST TOP 200 BY BLOCK (correction of the first draft's '196 of 200'):", pd.read_parquet(f"{SA}/s3_if_top200.parquet").blk.value_counts().to_dict(), "| rows per block:", pd.read_parquet(f"{SA}/s3_if_scores.parquet").blk.value_counts().sort_index().to_dict())
P("# FINISHED")
