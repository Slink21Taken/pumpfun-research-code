#!/usr/bin/env python3
"""v2_independent.py -- independent recomputation of key numbers from the RAW files with pandas / pyarrow only (no shared tables, no shared SQL).
 (1) extraction label of every normal SOL launch of 2026-09-29 00:00-12:00 UTC that never graduated: raw create + trade files, FIFO-free cash accounting, own curve formula; compared launch by launch with lab_B11.
 (2) persistence of extraction recomputed from (1)-style labels is not possible in half a day; instead the next-launch extraction rate by the launcher's history is recomputed in plain pandas from lab tables only.
 (3) boost vault: raw swap file of 2026-09_d01-12 (still on disk): purchases of the vault wallets and burn-like behaviour (no sale).
 (4) share of instant buyouts drained within 24 h in B10 from the compact swaps with plain pandas."""
import glob, os, sys, time; import numpy as np, pandas as pd, pyarrow.parquet as pq, pyarrow.compute as pc, pyarrow as pa
PJ = "."; R = glob.glob(f"{PJ}/hf_cache/datasets--Slinky21--Pumpfun_v2_dataset/snapshots/*/p01_2026-08_to_2026-11")[0]; B = f"{PJ}/out/newideas/base"; LOG = open(f"{PJ}/out/newideas/v2_independent.txt", "w")
def P(*a): s = " ".join(str(x) for x in a); print(s, flush=True); LOG.write(s + "\n"); LOG.flush()
A, Z = pd.Timestamp("2026-09-29", tz="UTC"), pd.Timestamp("2026-09-29 12:00", tz="UTC"); H = pd.Timedelta(hours=24)
def rd(t, cols, lo, hi):
    o = []
    for f in sorted(glob.glob(f"{R}/2026-09_d25-end/{t}/*.parquet") + glob.glob(f"{R}/2026-10_d01-12/{t}/*.parquet")):
        pf = pq.ParquetFile(f); st = pd.Timestamp(os.path.basename(f).split("_")[1][:15], tz="UTC")
        if st < lo - pd.Timedelta(hours=1) or st > hi + pd.Timedelta(hours=26): continue
        x = pq.read_table(f, columns=cols, filters=[("block_time", ">=", lo), ("block_time", "<", hi)]); o.append(x)
    return pa.concat_tables(o).to_pandas()
cr = rd("create", ["block_time", "mint", "creator", "signature", "slot", "is_mayhem_mode"], A, Z).sort_values("block_time").drop_duplicates("mint"); gr = rd("graduate", ["block_time", "mint"], A, Z + H); cr = cr[~cr.is_mayhem_mode.fillna(False).astype(bool)]
tr = rd("trade", ["block_time", "mint", "trade_user", "ix_name", "sol_amount", "token_amount", "virtual_sol_reserves", "virtual_token_reserves", "fee", "creator_fee", "signature", "slot", "tx_index", "payload_hash"], A, Z + H); tr = tr[tr.mint.isin(set(cr.mint))].drop_duplicates("payload_hash"); P("raw rows", len(tr), "launches", len(cr))
tr = tr.merge(cr[["mint", "creator", "signature", "slot", "block_time"]].rename(columns={"signature": "cs", "slot": "csl", "block_time": "ct"}), on="mint"); tr = tr[tr.block_time <= tr.ct + H]; buy = tr.ix_name.str.startswith("buy"); tr = tr[buy | (tr.ix_name == "sell")]; buy = tr.ix_name.str.startswith("buy"); tr = tr[(tr.virtual_sol_reserves > 0)]; buy = tr.ix_name.str.startswith("buy"); f = tr.fee.fillna(0) + tr.creator_fee.fillna(0)
tr["cash"] = np.where(buy, -(tr.sol_amount + f), tr.sol_amount - f) / 1e9; tr["tk"] = np.where(buy, tr.token_amount, -tr.token_amount).astype(float); tr["inT"] = buy & (tr.signature == tr.cs); tr["inS"] = buy & (tr.slot == tr.csl)
w = tr.groupby(["mint", "trade_user"]).agg(cash=("cash", "sum"), tk=("tk", "sum"), t=("inT", "any"), s=("inS", "any"), cr=("creator", "first")).reset_index(); w["L"] = (w.trade_user == w.cr) | w.t; w["g"] = np.where(w.L, "L", np.where(w.s, "S", "O")); last = tr.sort_values(["slot", "tx_index"]).groupby("mint").last()[["virtual_sol_reserves", "virtual_token_reserves"]]
g = w.groupby(["mint", "g"]).agg(cash=("cash", "sum"), tk=("tk", "sum")).reset_index().merge(last, left_on="mint", right_index=True); h = g.tk.clip(lower=0); vs, vt = g.virtual_sol_reserves.astype(float), g.virtual_token_reserves.astype(float); g["pnl"] = g.cash + .9875 * np.minimum(vs - vs * vt / (vt + h), np.maximum(vs - 30e9, 0)) / 1e9; G = g.pivot(index="mint", columns="g", values="pnl").reindex(columns=["L", "S", "O"]).fillna(0); G["ext"] = (G.L > .5) & (G.O < -.5); G = G[~G.index.isin(set(gr.mint))]
la = pd.read_parquet(f"{B}/la.parquet", columns=["mid", "mint"]); lb = pd.read_parquet(f"{B}/lab_B11.parquet", columns=["mid", "pnl_l", "pnl_o", "pnl_s", "ext", "zr", "gt"]).merge(la, on="mid").set_index("mint"); J = G.join(lb, how="inner", rsuffix="_lab"); J = J[J["gt"].isna()]
P(f"(1) launches compared {len(J):,} of {len(G):,}; extraction rate raw {J.ext.mean():.4f}, label table {J.ext_lab.astype(bool).mean():.4f}; same label in {(J.ext == J.ext_lab.astype(bool)).mean():.4%}; |difference| of the linked PnL <= 0.001 SOL in {(abs(J.L - J.pnl_l) <= .001).mean():.4%}, outsiders {(abs(J.O - J.pnl_o) <= .001).mean():.4%}; totals outsiders {J.O.sum():,.1f} vs {J.pnl_o.sum():,.1f} SOL, linked {J.L.sum():,.1f} vs {J.pnl_l.sum():,.1f}")
# (2)
ln = pd.read_parquet(f"{B}/ln.parquet", columns=["mid", "lw"]).set_index("mid").lw; D = pd.concat([pd.read_parquet(f"{B}/lab_{b}.parquet", columns=["mid", "ct", "cwid", "lb", "ext", "may", "zr", "n_curve", "msk", "full24", "gt"]) for b in ("B01", "B02", "B03", "B04", "B05", "B07", "B08", "B09", "B10")]); D = D[~D.zr & (D.n_curve > 0)]; D["ext"] = D.ext.fillna(False).astype(bool); D = D.sort_values(["ct", "mid"]); D["id"] = D.mid.map(ln); r = []
for i, x in D.groupby("id", sort=False):
    if len(x) < 4 or x.lb.iloc[-1] != "B10": continue
    t, e = x.ct.to_numpy(), x.ext.to_numpy(int); ce = np.r_[0, e.cumsum()]
    for j in np.flatnonzero((x.lb == "B10").to_numpy()):
        k = int(np.searchsorted(t, t[j] - 86_400_000, side="right"))
        if k >= 3: r.append((x.mid.iat[j], ce[k] / k))
r = pd.DataFrame(r, columns=["mid", "sh"]).merge(D, on="mid"); n = r[~r.may & (r.msk == 0) & r.full24 & ~((r["gt"] - r.ct) <= 1000).fillna(False)]; P(f"(2) B10, launcher identity, plain loop: launches {len(n):,}; extraction after a past share > 50%: {n.ext[n.sh > .5].mean():.3f}, <= 10%: {n.ext[n.sh <= .1].mean():.3f}; difference {n.ext[n.sh > .5].mean() - n.ext[n.sh <= .1].mean():.3f} (study: 0.681)")
# (3)
bo = pd.read_parquet(f"{B}/boost.parquet").merge(la, on="mid"); wal = pd.read_parquet(f"{PJ}/out/swap_extract/wallets.parquet"); wal = wal[wal.wid.isin(bo.wid)].set_index("wid").wallet; bo["wallet"] = bo.wid.map(wal); sf = sorted(glob.glob(f"{R}/2026-09_d01-12/swap/*.parquet"))[-4]; s = pq.ParquetFile(sf); nm = s.schema_arrow.names; cols = [x for x in ("trader", "direction", "input_mint", "output_mint", "input_amount", "output_amount", "dex", "pool") if x in nm]; o = []
for bt in s.iter_batches(columns=cols, batch_size=1_000_000): x = bt.to_pandas(); o.append(x[x.trader.isin(set(bo.wallet))])
x = pd.concat(o); x = x.merge(bo[["wallet", "mint"]], left_on="trader", right_on="wallet"); bu = x[x.output_mint == x.mint]; q = bu.groupby("trader").input_amount.sum() / 1e9; P(f"(3) raw swap file {os.path.basename(sf)}: vault wallets {x.trader.nunique()}, rows {len(x)}, rows that are not purchases of the own token {len(x) - len(bu)}; total bought per vault, median {q.median():.4f} SOL; exactly 17.58 in {(q.round(2) == 17.58).mean():.3f}")
# (4)
gd = pd.read_parquet(f"{B}/la.parquet", columns=["mid", "pid", "ct", "gt", "gsol", "gtok", "may", "qsol", "gslot"]); a, z = pd.Timestamp("2026-09-23", tz="UTC").value // 10**6, pd.Timestamp("2026-09-28", tz="UTC").value // 10**6; gd = gd[gd.pid.notna() & (gd.qsol == True) & ~gd.may & (gd["gt"] >= a) & (gd["gt"] < z)]; i = gd[(gd["gt"] - gd.ct) <= 1000].copy(); i["pid"] = i.pid.astype(int); i = i.set_index("pid"); dr = set()
for f in sorted(glob.glob(f"{PJ}/out/swap_extract/rows/swap_202609*.parquet")):
    d = os.path.basename(f)[5:13]
    if not "20260922" <= d <= "20260929": continue
    x = pq.read_table(f, columns=["pid", "t", "qa", "ta"], filters=[("pid", ">=", int(i.index.min())), ("pid", "<=", int(i.index.max()))]).to_pandas(); x = x[x.pid.isin(i.index) & (x.qa >= 1_000_000) & (x.ta > 0)]; x = x.join(i[["gt", "gsol", "gtok"]], on="pid"); x = x[x.t <= x["gt"] + 86_400_000]; dr |= set(x.pid[(x.qa / x.ta) < .1 * x.gsol / x.gtok])
P(f"(4) B10 instant buyouts, every swap instead of the last of each slot, no gap mask: {len(i):,} pools, drained within 24 h {len(dr) / len(i):.3f} (study, masked, last swap per slot: 0.931)")
