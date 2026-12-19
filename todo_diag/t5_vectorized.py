#!/usr/bin/env python3
"""t5_vectorized.py -- T5 exact-amount fingerprints, PREREG A5 / A5.1 / A5.5: same statistic and null as the stopped t125_attribution.py loop, integer-coded.  Output out/todo/t5_vectorized.txt
Window / files / dedup identical to t125_attribution.py (SEP clean window, every second 12-h trade file, <= 4 files, payload_hash dedup)."""
import sys, glob, time
sys.path.insert(0, ".")
import numpy as np, pandas as pd, duckdb
PROJ = "."
ROOT = glob.glob(f"{PROJ}/hf_cache/datasets--Slinky21--Pumpfun_v2_dataset/snapshots/*/p01_2026-08_to_2026-11")[0]
LOG = open(f"{PROJ}/out/todo/t5_vectorized.txt", "w")
def P(*a):
    s = " ".join(str(x) for x in a); print(s, flush=True); LOG.write(s + "\n"); LOG.flush()
con = duckdb.connect(); con.execute("SET TimeZone='UTC'; SET memory_limit='5GB'; SET threads=4; SET temp_directory='./duckdb_tmp'; SET preserve_insertion_order=false")
W0, W1 = "2026-09-08 12:10:00+00", "2026-09-12 15:04:00+00"
tf = sorted(glob.glob(f"{ROOT}/2026-09_d01-12/trade/*.parquet")); tf = [f for f in tf if f.split("_")[-1][:8] in ("20260909", "20260910", "20260911", "20260912")]; tf = tf[::2][:4]
P(f"# t5_vectorized {time.strftime('%Y-%m-%d %H:%M:%S UTC', time.gmtime())}; trade files {[f.split('_')[-1] for f in tf]}")
con.execute(f"""CREATE TABLE tr AS SELECT * FROM (SELECT signature, trade_user u, ix_name, sol_amount + fee + coalesce(creator_fee, 0) total, row_number() OVER (PARTITION BY payload_hash ORDER BY block_time) rn
    FROM read_parquet({tf!r}) WHERE block_time >= TIMESTAMPTZ '{W0}' AND block_time <= TIMESTAMPTZ '{W1}') WHERE rn = 1""")
con.execute("CREATE TABLE bsig AS SELECT signature FROM tr GROUP BY signature HAVING count(*) = 4 AND sum((ix_name = 'sell')::INT) = 4 AND count(DISTINCT u) >= 4")
bw = con.execute("SELECT DISTINCT u, signature FROM tr WHERE signature IN (SELECT signature FROM bsig)").df()
P(f"four-seller bundle signatures {bw.signature.nunique():,}; bundle wallets {bw.u.nunique():,}")
con.execute("CREATE TABLE bt AS SELECT u, total FROM tr WHERE ix_name LIKE 'buy%' AND total > 0")
con.execute("CREATE TABLE uni AS SELECT u FROM bt GROUP BY u HAVING count(*) >= 3")
con.execute("CREATE TABLE rare AS SELECT total, count(DISTINCT u) nw FROM bt WHERE u IN (SELECT u FROM uni) GROUP BY total HAVING count(DISTINCT u) BETWEEN 2 AND 20")
con.execute("CREATE TABLE rw AS SELECT DISTINCT b.u, b.total, r.nw FROM bt b JOIN rare r USING (total) WHERE b.u IN (SELECT u FROM uni)")
pr = con.execute("SELECT a.u u1, b.u u2, sum(1.0 / ln(1 + a.nw)) w FROM rw a JOIN rw b ON a.total = b.total AND a.u < b.u GROUP BY 1, 2").df()
uni = con.execute("SELECT u FROM uni").df().u.values; code = pd.Series(np.arange(len(uni)), index=uni)
P(f"wallet universe (>= 3 buys) {len(uni):,}; rare exact totals {con.execute('SELECT count(*) FROM rare').fetchone()[0]:,}; wallet pairs sharing >= 1 rare exact amount {len(pr):,}; total weight {pr.w.sum():,.1f}")
i1 = code.reindex(pr.u1.values).values.astype(np.int64); i2 = code.reindex(pr.u2.values).values.astype(np.int64); w = pr.w.values
# observed groups: first (alphabetically smallest) bundle signature of a wallet = its group id; only universe wallets
b2 = bw.sort_values(["signature", "u"]).drop_duplicates("u", keep="first"); b2 = b2[b2.u.isin(code.index)]
gid_codes, gid_index = pd.factorize(b2.signature); obs_group = np.full(len(uni), -1, dtype=np.int64); obs_group[code.reindex(b2.u.values).values.astype(np.int64)] = gid_codes
def share(g):
    g1 = g[i1]; g2 = g[i2]; same = (g1 >= 0) & (g1 == g2); return float(w[same].sum() / w.sum()), int(same.sum())
obs, n_obs = share(obs_group); sizes = np.bincount(gid_codes); template = np.repeat(np.arange(len(sizes)), sizes); n_in = len(template)
P(f"bundle groups with >= 1 universe wallet {len(sizes):,}; universe wallets in a bundle {n_in:,}; group size distribution: 1: {(sizes == 1).sum():,}, 2: {(sizes == 2).sum():,}, 3: {(sizes == 3).sum():,}, 4: {(sizes == 4).sum():,}")
rng = np.random.default_rng(20261208); null = np.empty(2000); null_n = np.empty(2000, dtype=np.int64)
for k in range(2000):
    g = np.full(len(uni), -1, dtype=np.int64); g[rng.permutation(len(uni))[:n_in]] = template; null[k], null_n[k] = share(g)
p = (1 + int((null >= obs).sum())) / 2001
P(f"observed: idf-weighted share on bundle-mate pairs {obs:.6f} ({n_obs} bundle-mate pairs of {len(pr):,}); null mean {null.mean():.6f}, sd {null.std():.6f}, max {null.max():.6f}; null bundle-mate pair count mean {null_n.mean():.2f}, max {null_n.max()}; p = {p:.5f}")
P(f"DECISION T5: supported iff p < 0.01 -> " + ("SUPPORTED" if p < 0.01 else "NOT SUPPORTED by the declared rule") + f"; ratio observed / null mean = {obs / max(null.mean(), 1e-12):.1f}")
LOG.close()
