#!/usr/bin/env python3
"""t4_swarm.py -- T4: is the ~2,566-trader swarm of the October 'wallet pools' (pools graduated by 3RnALvN6 / 92CZnNR1) the SAME set of traders?  (PREREG Part D)
Pairwise Jaccard of trader sets across pools (all pairs), vs a size-matched random null drawn from the same window's traders; 'fixed swarm' iff median Jaccard >= 0.5 AND null < 0.05.
Descriptive: buy-size menu overlap, per-trader hold time and sell share.  Inputs: out/remote_pool_scan/oct (whole life of the 564 wallet pools), oct_control (600 control pools), out/wallet_pools/*.parquet.  Output out/todo/t4_swarm.txt"""
import glob, time, sys
import numpy as np, pandas as pd, duckdb, scipy.sparse as sp
PROJ = "."; WS = "So11111111111111111111111111111111111111112"
LOG = open(f"{PROJ}/out/todo/t4_swarm.txt", "w")
def P(*a):
    s = " ".join(str(x) for x in a); print(s, flush=True); LOG.write(s + "\n"); LOG.flush()
con = duckdb.connect(); con.execute("SET TimeZone='UTC'; SET memory_limit='3GB'; SET threads=3; SET temp_directory='./duckdb_tmp'")
fo = sorted(glob.glob(f"{PROJ}/out/remote_pool_scan/oct/*.parquet")); fc = sorted(glob.glob(f"{PROJ}/out/remote_pool_scan/oct_control/*.parquet"))
wp = con.execute(f"SELECT pool, trig FROM '{PROJ}/out/wallet_pools/wallet_pool_actors.parquet'").df(); cp = con.execute(f"SELECT pool FROM '{PROJ}/out/wallet_pools/swarm_control.parquet'").df()
P(f"# t4_swarm {time.strftime('%Y-%m-%d %H:%M:%S UTC', time.gmtime())}: wallet pools {len(wp)} ({wp.trig.str[:8].value_counts().to_dict()}), control pools {len(cp)}")
con.register("wp_df", wp); con.register("cp_df", cp)
con.execute(f"CREATE TABLE sw AS SELECT 'wallet' g, pool, trader, block_time, input_mint, output_mint, input_amount, output_amount FROM read_parquet({fo!r}, union_by_name=true) WHERE pool IN (SELECT pool FROM wp_df) UNION ALL SELECT 'control', pool, trader, block_time, input_mint, output_mint, input_amount, output_amount FROM read_parquet({fc!r}, union_by_name=true) WHERE pool IN (SELECT pool FROM cp_df)")
con.execute(f"CREATE TABLE univ AS SELECT DISTINCT trader FROM read_parquet({fo!r}, union_by_name=true) UNION SELECT DISTINCT trader FROM read_parquet({fc!r}, union_by_name=true)")
U = con.execute("SELECT count(*) FROM univ").fetchone()[0]; P(f"swap rows {con.execute('SELECT count(*) FROM sw').fetchone()[0]:,}; trader universe of the scan (same window) {U:,}")
inc = con.execute("SELECT g, pool, trader FROM sw GROUP BY ALL").df()
rng = np.random.default_rng(20261208)
def jac_pairs(df, label, min_traders=0):
    pools = df.groupby("pool").trader.nunique(); pools = pools[pools >= min_traders].index; d = df[df.pool.isin(pools)]
    pi = pd.factorize(d.pool)[0]; ti = pd.factorize(d.trader)[0]; n = pi.max() + 1
    B = sp.csr_matrix((np.ones(len(d), dtype=np.float32), (ti, pi)), shape=(ti.max() + 1, n)); inter = (B.T @ B).toarray(); sz = np.diag(inter).copy()
    iu = np.triu_indices(n, 1); J = inter[iu] / (sz[iu[0]] + sz[iu[1]] - inter[iu]); sizes = sz
    # size-matched null: random trader sets from the scan's universe, same sizes, same number of pairs (cap 20,000 pairs)
    k = min(len(J), 20000); sel = rng.choice(len(J), k, replace=False); Jn = np.empty(k)
    for m, q in enumerate(sel):
        a, b = sz[iu[0][q]], sz[iu[1][q]]; A = set(rng.choice(U, int(a), replace=False).tolist()); Bq = set(rng.choice(U, int(b), replace=False).tolist()); Jn[m] = len(A & Bq) / len(A | Bq)
    P(f"  {label}: pools {n}, pairs {len(J):,}; sizes median {np.median(sizes):.0f} (p10-p90 {np.percentile(sizes, 10):.0f}-{np.percentile(sizes, 90):.0f}); Jaccard median {np.median(J):.4f}, p10 {np.percentile(J, 10):.4f}, p90 {np.percentile(J, 90):.4f}; null (size-matched random draws, {k:,} pairs) median {np.median(Jn):.5f}, p99 {np.percentile(Jn, 99):.5f}")
    return J, Jn, pools
Jw, Jnw, pw = jac_pairs(inc[inc.g == "wallet"], "wallet pools (all)")
trig = wp.set_index("pool").trig.str[:8]
for tg in sorted(trig.unique()):
    jac_pairs(inc[(inc.g == "wallet") & inc.pool.map(trig).eq(tg)], f"wallet pools of cranker {tg}")
Jc, Jnc, pc = jac_pairs(inc[inc.g == "control"], "control pools (all)")
Jc2, Jnc2, pc2 = jac_pairs(inc[inc.g == "control"], "control pools with >= 2,400 traders", 2400)
# wallet vs control cross
sw_ = inc[inc.g == "wallet"].groupby("pool").trader.apply(set); sc_ = inc[inc.g == "control"].groupby("pool").trader.apply(lambda s: set(s))
big = [p for p in sc_.index if len(sc_[p]) >= 2400]
cross = [len(sw_.iloc[i] & sc_[big[j]]) / len(sw_.iloc[i] | sc_[big[j]]) for i, j in zip(rng.integers(0, len(sw_), 3000), rng.integers(0, max(len(big), 1), 3000))] if big else []
if cross: P(f"  wallet pool vs large control pool (>=2,400 traders), 3,000 random pairs: Jaccard median {np.median(cross):.4f}, p90 {np.percentile(cross, 90):.4f}")
med, nullmed = float(np.median(Jw)), float(np.median(Jnw)); P(f"\nDECISION INPUTS: wallet-pool median Jaccard {med:.4f} (needs >= 0.5), null median {nullmed:.5f} (needs < 0.05) -> " + ("FIXED SWARM" if med >= 0.5 and nullmed < 0.05 else "NOT a fixed swarm by the declared rule"))
# descriptives: buy-size menu, hold time, sell share (wallet pools)
d = con.execute(f"""SELECT g, count(*) n_swaps, avg((output_mint = '{WS}')::INT) sell_share FROM sw GROUP BY 1""").df(); P("\nsell share of swaps (output = wSOL):\n" + d.to_string(index=False))
bs = con.execute(f"""SELECT g, quantile_cont(input_amount / 1e9, [0.1, 0.25, 0.5, 0.75, 0.9]) q FROM sw WHERE input_mint = '{WS}' GROUP BY 1""").df(); P("buy size (SOL) quantiles p10/p25/p50/p75/p90:"); [P(f"  {r.g}: {[round(x, 4) for x in r.q]}") for r in bs.itertuples()]
modal = con.execute(f"""SELECT g, round(input_amount / 1e9, 3) sz, count(*) n FROM sw WHERE input_mint = '{WS}' GROUP BY 1, 2 QUALIFY row_number() OVER (PARTITION BY g ORDER BY count(*) DESC) <= 6 ORDER BY 1, 3 DESC""").df(); P("top-6 modal buy sizes (SOL):\n" + modal.to_string(index=False))
hold = con.execute(f"""WITH t AS (SELECT g, pool, trader, min(block_time) f, max(block_time) l, count(*) n, sum((output_mint = '{WS}')::INT) ns FROM sw GROUP BY 1, 2, 3)
    SELECT g, count(*) trader_pools, quantile_cont(epoch(l - f), [0.1, 0.5, 0.9]) hold_s, avg((ns = 0)::INT) never_sell_share, avg((n = 1)::INT) single_swap_share FROM t GROUP BY 1""").df(); P("per trader-pool: first->last swap (s) p10/p50/p90, share that never sold, share with a single swap:"); [P(f"  {r.g}: {r.trader_pools:,} trader-pools; hold {[round(x) for x in r.hold_s]}; never sold {r.never_sell_share:.3f}; single swap {r.single_swap_share:.3f}") for r in hold.itertuples()]
# swarm identity: how many traders appear in >= 50% of wallet pools
cnt = inc[inc.g == "wallet"].groupby("trader").pool.nunique(); P(f"\nwallet pools: traders appearing in >= 50% of the {len(pw)} pools: {int((cnt >= 0.5 * len(pw)).sum()):,}; in >= 20%: {int((cnt >= 0.2 * len(pw)).sum()):,}; in exactly one pool: {int((cnt == 1).sum()):,}; distinct traders {len(cnt):,}")
LOG.close()
