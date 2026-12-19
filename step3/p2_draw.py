#!/usr/bin/env python3
"""step3/p2_draw.py -- Round 5 step 3, PICK 2 (amendment A3): draw the create / graduate sample for the chain-truth check of #14 / #18 BEFORE any RPC call; corpus labels from the raw tables (pyarrow, no DuckDB).
Per block in B02 B05 B07 B08 B09 B11 (rng = numpy default_rng(20261208 + block number)):
  creates = mints whose earliest create row (block_time, then payload_hash; create files from block start - 1 day so duplicates across the boundary resolve) lies in [block start, block end - 1 h);
  #14 corpus label = a trade row with signature = the create signature, trade_user = the create's creator, is_buy True;
  graduates = mints whose earliest graduate row lies in the block;  #18 ANY = >= 1 trade row in the graduate signature; SELL = such a row with is_buy False or NULL.
  sample: 60 random creates + 10 random corpus-NEGATIVE creates (outside the 60) + 40 random graduates + up to 10 corpus-POSITIVE graduates (outside the 40).
Outputs: out/step3/p2_draw.csv (sample + corpus labels + population sizes), out/step3/p2_corpus_rows.csv (every corpus trade row in a sampled signature, for the decode check), out/step3/p2_draw.txt."""
import sys, time
import numpy as np, pandas as pd, pyarrow as pa, pyarrow.compute as pc, pyarrow.parquet as pq
sys.path.insert(0, "./step3"); import common as C
LOG = open(f"{C.OUT}/p2_draw.txt", "w")
def P(*a):
    s = " ".join(str(x) for x in a); print(s, flush=True); LOG.write(s + "\n"); LOG.flush()
P(f"# p2_draw {time.strftime('%Y-%m-%d %H:%M:%S UTC', time.gmtime())}")
H = pd.Timedelta(hours=1); D = pd.Timedelta(days=1); rows = []; crow = []
for bname in ["B02", "B05", "B07", "B08", "B09", "B11"]:
    t0, t1 = C.BLOCKS[bname]; rng = np.random.default_rng(20261208 + int(bname[1:]))
    cr = C.read("create", t0 - D, t1, ["mint", "block_time", "slot", "signature", "payload_hash", "creator"]).to_pandas()
    cr["ph"] = cr.payload_hash.map(bytes.hex); cr = cr.sort_values(["mint", "block_time", "ph"]).drop_duplicates("mint", keep="first")
    cr = cr[(cr.block_time >= t0) & (cr.block_time < t1 - H)]
    gr = C.read("graduate", t0 - D, t1, ["mint", "block_time", "slot", "signature", "payload_hash"]).to_pandas()
    gr["ph"] = gr.payload_hash.map(bytes.hex); gr = gr.sort_values(["mint", "block_time", "ph"]).drop_duplicates("mint", keep="first"); gr = gr[(gr.block_time >= t0) & (gr.block_time < t1)]
    sigs = pa.array(sorted(set(cr.signature) | set(gr.signature)))
    tr = []
    for f in C.files("trade", t0 - H, t1 + H):
        x = pq.read_table(f, columns=["signature", "trade_user", "mint", "is_buy", "token_amount", "sol_amount", "payload_hash", "slot"], filters=pc.field("signature").isin(sigs))
        if x.num_rows: tr.append(x.to_pandas())
    tr = pd.concat(tr, ignore_index=True); tr["ph"] = tr.payload_hash.map(bytes.hex); tr = tr.drop_duplicates("ph").drop(columns=["payload_hash"])
    c14 = tr.merge(cr[["signature", "creator"]], on="signature"); c14 = set(c14[(c14.trade_user == c14.creator) & (c14.is_buy == True)].signature)
    cr["corpus14"] = cr.signature.isin(c14)
    g_any = set(tr[tr.signature.isin(set(gr.signature))].signature); g_sell = set(tr[tr.signature.isin(set(gr.signature)) & (tr.is_buy != True)].signature)
    gr["corpus_any"] = gr.signature.isin(g_any); gr["corpus_sell"] = gr.signature.isin(g_sell)
    P(f"{bname}: creates {len(cr):,} (corpus #14 positive {cr.corpus14.mean():.4%}); graduates {len(gr):,} (ANY {gr.corpus_any.sum()}, SELL {gr.corpus_sell.sum()}); trade rows in these signatures {len(tr):,}")
    i60 = rng.choice(len(cr), 60, replace=False); s60 = cr.iloc[i60]; rest = cr.drop(cr.index[i60]); neg = rest[~rest.corpus14]
    s10 = neg.iloc[rng.choice(len(neg), min(10, len(neg)), replace=False)]
    i40 = rng.choice(len(gr), 40, replace=False); g40 = gr.iloc[i40]; grest = gr.drop(gr.index[i40]); pos = grest[grest.corpus_any]
    g10 = pos.iloc[rng.choice(len(pos), min(10, len(pos)), replace=False)] if len(pos) else pos
    for stratum, d, kind in (("random", s60, "create"), ("corpus_negative", s10, "create"), ("random", g40, "graduate"), ("corpus_positive", g10, "graduate")):
        for r in d.itertuples():
            rows.append({"block": bname, "kind": kind, "stratum": stratum, "signature": r.signature, "mint": r.mint, "slot": r.slot, "block_time": r.block_time, "creator": getattr(r, "creator", ""),
                         "corpus14": getattr(r, "corpus14", None), "corpus_any": getattr(r, "corpus_any", None), "corpus_sell": getattr(r, "corpus_sell", None),
                         "pop_n": len(cr) if kind == "create" else len(gr), "pop_stratum_n": (len(cr) if stratum == "random" else len(neg)) if kind == "create" else (len(gr) if stratum == "random" else len(pos))})
    keep = set(s60.signature) | set(s10.signature) | set(g40.signature) | set(g10.signature)
    crow.append(tr[tr.signature.isin(keep)].assign(block=bname))
S = pd.DataFrame(rows); S.to_csv(f"{C.OUT}/p2_draw.csv", index=False); pd.concat(crow).to_csv(f"{C.OUT}/p2_corpus_rows.csv", index=False)
P(f"\nsample: {len(S)} transactions"); P(S.groupby(["block", "kind", "stratum"]).size().unstack([1, 2]).to_string())
LOG.close()
