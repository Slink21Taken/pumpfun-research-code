#!/usr/bin/env python3
"""r1_signatures.py -- 20.2 R1 (T10 / C31 classification) and the corpus side of R2 (PumpSwap census signatures of the 1,120 census slots)."""
import sys; sys.path.insert(0, "./claims_suite"); import swap_lib as L, pandas as pd
P = L.Log(f"{L.OUT}/r1_signatures.txt"); con = L.connect(); con.execute("SET memory_limit='1500MB'; SET threads=2"); PJ = L.PROJ; T0, T1 = "2026-09-07 16:30:00+00", "2026-09-08 12:09:00+00"
con.execute(f"CREATE TABLE u AS SELECT * FROM read_csv('{PJ}/out/todo/t10_rpc_sample.csv')"); tr, sw = L.files("trade", T0, T1), L.files("swap", T0, T1)
con.execute(f"CREATE TABLE t AS SELECT DISTINCT signature, mint FROM read_parquet({tr!r}) WHERE signature IN (SELECT signature FROM u)"); con.execute(f"CREATE TABLE s AS SELECT DISTINCT signature, dex, input_mint, output_mint, trader FROM read_parquet({sw!r}) WHERE signature IN (SELECT signature FROM u)")
D = con.execute("""SELECT u.*, EXISTS (SELECT 1 FROM t WHERE t.signature = u.signature AND t.mint = u.mint) tr, EXISTS (SELECT 1 FROM s WHERE s.signature = u.signature AND u.mint IN (s.input_mint, s.output_mint) AND dex = 'pumpswap') ps,
  EXISTS (SELECT 1 FROM s WHERE s.signature = u.signature AND u.mint IN (s.input_mint, s.output_mint) AND dex NOT IN ('pumpswap', 'pumpfun')) od, EXISTS (SELECT 1 FROM s WHERE s.signature = u.signature AND u.mint IN (s.input_mint, s.output_mint) AND dex = 'pumpfun') pf FROM u""").df()
D["cls"] = ["trade row" if a else "PumpSwap swap" if b else "other DEX swap" if c else "curve trade in the swap table only" if d else "neither" for a, b, c, d in zip(D.tr, D.ps, D.od, D.pf)]; n = len(D)
P(f"R1: movements {n}, wallets {D.wallet.nunique()}"); P(D.cls.value_counts().to_string()); cap = (D.cls != "neither").mean(); P(f"captured by trade rows {D.tr.mean():.1%}; by trade or swap rows {cap:.1%} -> {'>= 95%' if cap >= .95 else '< 95%'}"); w = D[D.cls == "neither"].wallet.value_counts(); P(f"'neither' {int((D.cls == 'neither').sum())} movements in {len(w)} wallets; top wallets {w.head(5).to_dict()}"); D.to_csv(f"{L.OUT}/r1_t10_classified.csv", index=False)
S = pd.read_csv(f"{PJ}/out/coverage/census_slots.csv"); W = pd.read_csv(f"{PJ}/out/coverage/census_windows.csv"); out = []
for w in W.itertuples():
    sl = S[S.wid == w.wid].slot.tolist(); fs = L.files("swap", pd.Timestamp(w.t0 - 120, unit="s", tz="UTC"), pd.Timestamp(w.t1 + 120, unit="s", tz="UTC"))
    out.append(con.execute(f"SELECT DISTINCT '{w.wid}' wid, slot, signature FROM read_parquet({fs!r}) WHERE dex = 'pumpswap' AND slot IN ({','.join(map(str, sl))})").df())
C = pd.concat(out); C.to_parquet(f"{L.OUT}/r2_corpus_signatures.parquet", index=False); P(f"R2 corpus side: {len(C):,} PumpSwap signatures in {C.slot.nunique()} of {len(S)} census slots"); P(C.groupby("wid").agg(slots=("slot", "nunique"), sigs=("signature", "size")).T.to_string()); P("FINISHED")
