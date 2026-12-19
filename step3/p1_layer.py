#!/usr/bin/env python3
"""step3/p1_layer.py -- Round 5 step 3, PICK 1 (amendment A3): an INDEPENDENT implementation of the shared data layer (pyarrow + pandas, no DuckDB, written without opening todo_diag/universe.py).
Per UTC day (2026-08-16 = B02, 2026-09-10 = B07, 2026-09-15 = B08), from every manifest file overlapping the day:
  L1 trade rows with block_time in the day: raw / after payload_hash dedup;
  L2 flags on the deduped trades: is_buy True / False / NULL; ix_name buy% / sell / other; NULL tx_index; zero-reserve (virtual_sol_reserves = 0); agent rows (trade_user = BwWK17...);
  L3 create rows in the day: raw / distinct mints; kept row per mint = earliest (block_time, then payload_hash hex); mayhem launches (kept row's is_mayhem_mode); Token-2022 launches (token_program = Tokenz...);
  L4 graduate rows in the day: raw / distinct mints (earliest kept); seed = sol_amount / 1e9 -> TINY < 1, MID [1, 80), NORMAL [80, 90], HIGH > 90; crossed with the mint's mayhem flag = is_mayhem_mode of its earliest create row
     over ALL create files ('unknown' if the mint has no create row);
  L5 per mint of L3: its deduped trades with block_time in [day start, day end + 6 h), ordered by (slot, coalesce(tx_index, 0), payload_hash hex): n_trades, n_buys (is_buy True), distinct_buyers (trade_user of is_buy True rows),
     first-20 buys -> distinct wallets and sum of sol_amount, self_trade_in_create_sig (a row with signature = the kept create signature and trade_user = creator), creator_launches_day (L3 mints of the same creator).
Output: out/step3/p1/<day>_summary.json, <day>_mints.parquet; out/step3/p1_layer.txt."""
import sys, json, time, os
import numpy as np, pandas as pd, pyarrow as pa, pyarrow.parquet as pq
sys.path.insert(0, "./step3"); import common as C
T22 = "TokenzQdBNbLqP5VEhdkAS6EPFLC1PHnBqCXEpPxuEb"; OD = f"{C.OUT}/p1"; os.makedirs(OD, exist_ok=True)
LOG = open(f"{C.OUT}/p1_layer.txt", "w")
def P(*a):
    s = " ".join(str(x) for x in a); print(s, flush=True); LOG.write(s + "\n"); LOG.flush()
P(f"# p1_layer {time.strftime('%Y-%m-%d %H:%M:%S UTC', time.gmtime())}")
# mayhem flag of every mint: earliest create row over ALL create files
allc = []
for f in sorted(C.MAN[C.MAN.table == "create"].file):
    allc.append(pq.read_table(C.PATH[("create", f)], columns=["mint", "block_time", "payload_hash", "is_mayhem_mode"]).to_pandas())
allc = pd.concat(allc, ignore_index=True); allc["ph"] = allc.payload_hash.map(bytes.hex)
allc = allc.sort_values(["mint", "block_time", "ph"]).drop_duplicates("mint", keep="first"); MAY = dict(zip(allc.mint, allc.is_mayhem_mode)); del allc
P(f"mints with a create row anywhere: {len(MAY):,}")
for day in ["2026-08-16", "2026-09-10", "2026-09-15"]:
    t0 = pd.Timestamp(day, tz="UTC"); t1 = t0 + pd.Timedelta(days=1); t6 = t1 + pd.Timedelta(hours=6); S = {"day": day}
    tr = C.read("trade", t0, t6, ["block_time", "slot", "tx_index", "signature", "payload_hash", "mint", "trade_user", "is_buy", "ix_name", "sol_amount", "virtual_sol_reserves"]).to_pandas()
    tr["ph"] = tr.payload_hash.map(bytes.hex); tr = tr.drop(columns=["payload_hash"])
    inday = tr.block_time < t1
    S["L1_trade_rows_raw"] = int(inday.sum()); trd = tr.drop_duplicates("ph", keep="first"); d = trd[trd.block_time < t1]; S["L1_trade_rows_dedup"] = len(d)
    S.update({"L2_is_buy_true": int((d.is_buy == True).sum()), "L2_is_buy_false": int((d.is_buy == False).sum()), "L2_is_buy_null": int(d.is_buy.isna().sum()),
              "L2_ix_buy": int(d.ix_name.str.startswith("buy").sum()), "L2_ix_sell": int((d.ix_name == "sell").sum()), "L2_ix_other": int((~d.ix_name.str.startswith("buy") & (d.ix_name != "sell")).sum()),
              "L2_null_tx_index": int(d.tx_index.isna().sum()), "L2_zero_reserve": int((d.virtual_sol_reserves == 0).sum()), "L2_agent_rows": int((d.trade_user == C.AGENT).sum())})
    cr = C.read("create", t0, t1, ["block_time", "slot", "signature", "payload_hash", "mint", "creator", "token_program", "is_mayhem_mode"]).to_pandas(); cr["ph"] = cr.payload_hash.map(bytes.hex)
    S["L3_create_rows_raw"] = len(cr); k = cr.sort_values(["mint", "block_time", "ph"]).drop_duplicates("mint", keep="first"); S["L3_mints"] = len(k)
    S["L3_mayhem"] = int((k.is_mayhem_mode == True).sum()); S["L3_token2022"] = int((k.token_program == T22).sum())
    gr = C.read("graduate", t0, t1, ["block_time", "payload_hash", "mint", "sol_amount"]).to_pandas(); gr["ph"] = gr.payload_hash.map(bytes.hex)
    S["L4_graduate_rows_raw"] = len(gr); g = gr.sort_values(["mint", "block_time", "ph"]).drop_duplicates("mint", keep="first"); S["L4_graduate_mints"] = len(g)
    seed = g.sol_amount / 1e9; g["cls"] = np.select([seed.isna(), seed < 1, seed < 80, seed <= 90], ["NULL", "TINY", "MID", "NORMAL"], "HIGH")
    g["may"] = g.mint.map(lambda m: "unknown" if m not in MAY else ("mayhem" if MAY[m] else "normal"))
    for (c, m), n in g.groupby(["cls", "may"]).size().items(): S[f"L4_{c}_{m}"] = int(n)
    # L5
    t = trd[trd.mint.isin(set(k.mint))].copy(); t["txi0"] = t.tx_index.fillna(0).astype("int64"); t = t.sort_values(["mint", "slot", "txi0", "ph"])
    b = t[t.is_buy == True]
    agg = t.groupby("mint").agg(n_trades=("ph", "size")).join(b.groupby("mint").agg(n_buys=("ph", "size"), distinct_buyers=("trade_user", "nunique")))
    f20 = b.groupby("mint").head(20).groupby("mint").agg(first20_wallets=("trade_user", "nunique"), first20_sol=("sol_amount", "sum"))
    cs = t.merge(k[["mint", "signature", "creator"]].rename(columns={"signature": "csig"}), on="mint"); st = set(cs[(cs.signature == cs.csig) & (cs.trade_user == cs.creator)].mint)
    M = k[["mint", "creator"]].set_index("mint").join(agg).join(f20)
    for col in ("n_trades", "n_buys", "distinct_buyers", "first20_wallets", "first20_sol"): M[col] = M[col].fillna(0).astype("int64")
    M["self_trade_in_create_sig"] = M.index.isin(st); M["creator_launches_day"] = M.creator.map(k.creator.value_counts()).fillna(0).astype("int64")
    M.reset_index().to_parquet(f"{OD}/{day}_mints.parquet", index=False)
    S["L5_mints"] = len(M); S["L5_sum_n_trades"] = int(M.n_trades.sum()); S["L5_self_trade_mints"] = int(M.self_trade_in_create_sig.sum())
    json.dump(S, open(f"{OD}/{day}_summary.json", "w"), indent=1); P(json.dumps(S))
    del tr, trd, d, t, b, cs
P(f"# finished {time.strftime('%Y-%m-%d %H:%M:%S UTC', time.gmtime())}"); LOG.close()
