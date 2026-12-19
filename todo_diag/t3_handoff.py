#!/usr/bin/env python3
"""t3_handoff.py -- T3 hand-off, PREREG A5.1 + A5.2: (declared) RPC read of the graduate transaction's token balances for 20 sampled megabuy pools; (post-hoc local complement) top pool seller per megabuy pool vs the curve buyer.  Output out/todo/t3_handoff.txt"""
import sys, glob, time, collections
sys.path.insert(0, "."); sys.path.insert(0, "./todo_diag")
import numpy as np, pandas as pd, duckdb
import rpc_lib as R
PROJ = "."; WS = "So11111111111111111111111111111111111111112"
ROOT = glob.glob(f"{PROJ}/hf_cache/datasets--Slinky21--Pumpfun_v2_dataset/snapshots/*/p01_2026-08_to_2026-11")[0]
LOG = open(f"{PROJ}/out/todo/t3_handoff.txt", "w")
def P(*a):
    s = " ".join(str(x) for x in a); print(s, flush=True); LOG.write(s + "\n"); LOG.flush()
con = duckdb.connect(); con.execute("SET TimeZone='UTC'; SET memory_limit='4GB'; SET threads=4; SET temp_directory='./duckdb_tmp'; SET preserve_insertion_order=false")
gr = sorted(glob.glob(f"{ROOT}/2026-09_d01-12/graduate/*.parquet")); sw = sorted(glob.glob(f"{ROOT}/2026-09_d01-12/swap/*.parquet"))
A = pd.read_csv(f"{PROJ}/out/todo/t3a_per_pool.csv"); P(f"# t3_handoff {time.strftime('%Y-%m-%d %H:%M:%S UTC', time.gmtime())}; megabuy pools in t3a {len(A):,}")
con.execute(f"CREATE TABLE gp AS SELECT mint, any_value(pool) pool, any_value(signature) gsig, min(block_time) gt FROM read_parquet({gr!r}) WHERE mint IN (SELECT mint FROM 'out/idea15/idea15b_megabuy_pairs.parquet') GROUP BY 1")
G = con.execute("SELECT * FROM gp").df(); rng = np.random.default_rng(20261208); samp = G.iloc[rng.permutation(len(G))[:20]].reset_index(drop=True)
# ---------------- declared RPC test
rows = []; own = collections.Counter()
for i, r in samp.iterrows():
    tx = R.get_tx(r.gsig).get("result")
    if not tx or not tx.get("meta"): rows.append((r.mint, None, 0, "no tx")); continue
    m = tx["meta"]; pre = {(b["accountIndex"]): b for b in m.get("preTokenBalances", []) if b["mint"] == r.mint}; post = {b["accountIndex"]: b for b in m.get("postTokenBalances", []) if b["mint"] == r.mint}
    d = collections.defaultdict(float)
    for k, b in post.items(): d[b.get("owner")] += float(b["uiTokenAmount"].get("uiAmount") or 0)
    for k, b in pre.items(): d[b.get("owner")] -= float(b["uiTokenAmount"].get("uiAmount") or 0)
    if not d: rows.append((r.mint, None, 0, "no balance change for the mint in the graduate tx")); continue
    o, v = max(d.items(), key=lambda kv: kv[1]); rows.append((r.mint, o, v, "ok")); own[o] += 1
D = pd.DataFrame(rows, columns=["mint", "top_receiver_owner", "tokens_received", "status"]); P(D.assign(mint=D.mint.str[:8], top_receiver_owner=D.top_receiver_owner.str[:8]).to_string(index=False))
n_ok = int((D.status == "ok").sum()); top = own.most_common(1); share = top[0][1] / max(n_ok, 1) if top else 0
P(f"\nDECLARED RPC TEST: graduate transactions decoded {n_ok} of {len(D)}; most frequent largest-receiver owner {top[0][0][:8] if top else None} in {top[0][1] if top else 0} of {n_ok} = {share:.0%}; 'dedicated seller' supported iff one wallet receives the tokens in >= 80% of the sampled pools -> " + ("SUPPORTED" if (n_ok >= 10 and share >= .8) else "NOT SUPPORTED / not testable by this design (the receiver in the graduate transaction is the pool-side account, not a seller wallet)"))
P(f"largest-receiver owners: " + "; ".join(f"{o[:8]}={c}" for o, c in own.most_common(6)))
# ---------------- local post-hoc complement
P("\nPOST-HOC LOCAL COMPLEMENT (not the declared test): top pool seller per megabuy pool (SEP swap table), vs the megabuy curve buyer")
con.execute(f"""CREATE TABLE s AS SELECT g.mint, s.trader, sum(CASE WHEN s.output_mint = '{WS}' THEN s.output_amount / 1e9 ELSE 0 END) sol_out FROM (SELECT DISTINCT ON (payload_hash) * FROM read_parquet({sw!r}) WHERE dex = 'pumpswap' AND pool IN (SELECT pool FROM gp)) s JOIN gp g ON g.pool = s.pool GROUP BY 1, 2""")
con.execute("CREATE TABLE mbw AS SELECT mint, any_value(trader) buyer FROM 'out/idea15/idea15b_megabuy_pairs.parquet' GROUP BY 1")
T = con.execute("""SELECT t.mint, t.trader top_seller, t.sol_out, t.sol_out / tot.x share_top, m.buyer, (t.trader = m.buyer) top_is_buyer FROM (SELECT *, row_number() OVER (PARTITION BY mint ORDER BY sol_out DESC) rn FROM s) t
   JOIN (SELECT mint, sum(sol_out) x FROM s GROUP BY 1) tot USING (mint) LEFT JOIN mbw m USING (mint) WHERE t.rn = 1 AND tot.x > 0""").df()
P(f"pools with SOL out {len(T):,}; top seller share median {T.share_top.median():.3f}; top seller IS the curve buyer in {T.top_is_buyer.mean():.1%} of pools")
vc = T.top_seller.value_counts(); P(f"distinct top-seller wallets {len(vc):,}; most frequent: " + "; ".join(f"{w[:8]}={c} ({c / len(T):.1%})" for w, c in vc.head(6).items()) + f"; wallets that are top seller in >= 5 pools: {int((vc >= 5).sum())} covering {vc[vc >= 5].sum() / len(T):.1%} of pools")
LOG.close()
