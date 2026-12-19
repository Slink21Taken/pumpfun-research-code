#!/usr/bin/env python3
"""
imp08_s4_x5_elo_ties_luck.py -- improvements.md S4 (ELO ties + luck null) and X5 (ELO horizon censoring).
Data: the ELO sample file trade_20260901T110819.parquet (2.24 M rows), 5-minute horizon, exactly as detrend.py (entry = POST-trade price, resolve = first trade >= t+300 s in the same mint).
1. Replicate the de-trended win rates (buy / sell, pushes excluded from the denominator as in detrend.py) with and without mayhem mints.
2. Ties: share of exact pushes; win rates with pushes counted as 0.5 in the denominator.
3. MECHANISM test: the buy+sell = 0.88 sum.  Entry price in the log is the POST-trade price (it already contains the trade's own price impact: buys enter higher, sells lower).
   Re-score with the PRE-trade price (the previous trade's post price) as entry.  If the sum moves to ~1.0, the asymmetry is the entry-price convention, not 'sells are worse timed'.
4. Luck null: permute outcomes within (mint x hour x direction) cells (= shuffle wallet labels within cells, keeping every wallet's trade count and direction mix);
   per-wallet mean outcome vs its own null; how many of the published top-25 (by ELO, both stored leaderboards) exceed the null 95th / 99th percentile.
5. X5: share of candidate trades dropped because no trade exists >= 5 min later, by direction.
Light: DuckDB 3 GB / 3 threads; numpy permutations in-memory (about 2 M rows).
Output: out/improvements/imp08_s4_x5_elo_ties_luck.txt
"""
import sys, os, glob
sys.path.insert(0, "."); sys.path.insert(0, "./improvements_diag")
import numpy as np, pandas as pd
import imp_common as C

t = C.Tee("imp08_s4_x5_elo_ties_luck")
H = 300
tf = [p for p in C.files("trade") if p.endswith("trade_20260901T110819.parquet")][0]
cr = C.files("create"); con = C.connect(mem="3GB", threads=3)
t.p(f"trade file {tf}\nhorizon {H}s; entry = post-trade price vsr/vtr (as in detrend.py)")
con.execute(f"CREATE TABLE may AS SELECT DISTINCT mint FROM read_parquet({cr!r}) WHERE is_mayhem_mode")
con.execute(f"""CREATE TABLE tr AS SELECT mint, trade_user, block_time, slot, coalesce(tx_index,0) txi, ix_name,
    CASE WHEN ix_name LIKE 'buy%' THEN 'buy' WHEN ix_name = 'sell' THEN 'sell' END dir,
    CAST(virtual_sol_reserves AS DOUBLE)/CAST(virtual_token_reserves AS DOUBLE) price, (mint IN (SELECT mint FROM may)) is_may
    FROM read_parquet('{tf}') WHERE virtual_token_reserves IS NOT NULL AND virtual_token_reserves > 0 AND virtual_sol_reserves IS NOT NULL
      AND (ix_name LIKE 'buy%' OR ix_name = 'sell')""")
n = con.execute("SELECT count(*), count(DISTINCT trade_user), sum(is_may::int) FROM tr").fetchone(); t.p(f"direction-classified, non-null-reserve rows: {n[0]:,}; wallets {n[1]:,}; rows on mayhem mints {n[2]:,}")
# previous post-price in the same mint (pre-trade price)
con.execute("""CREATE TABLE tr2 AS SELECT *, lag(price) OVER (PARTITION BY mint ORDER BY block_time, slot, txi) AS pre_price FROM tr""")
con.execute(f"""CREATE TABLE sc AS SELECT a.mint, a.trade_user, a.block_time, a.dir, a.price, a.pre_price, a.is_may, r.price AS rprice, r.block_time AS rtime
    FROM tr2 a ASOF LEFT JOIN (SELECT mint, block_time, price FROM tr2) r ON a.mint = r.mint AND a.block_time + INTERVAL {H} SECOND <= r.block_time""")
tot = con.execute("SELECT dir, count(*) n, avg((rprice IS NULL)::int) unresolved FROM sc GROUP BY dir ORDER BY dir").fetchdf()
t.p("\n[X5] unresolved share (no later trade >= 5 min in the same mint) by direction:"); t.df(tot)
d = con.execute("SELECT mint, trade_user, block_time, dir, price, pre_price, is_may, rprice FROM sc WHERE rprice IS NOT NULL").fetchdf()
d["hour"] = d.block_time.dt.floor("h")
t.p(f"scored rows {len(d):,}  (buys {(d.dir == 'buy').sum():,}, sells {(d.dir == 'sell').sum():,})")

def outcomes(df, entry):
    fr = (df.rprice - entry) / entry; med = fr.groupby(df.mint).transform("median"); ex = fr - med
    sgn = np.where(df.dir == "buy", np.sign(ex), -np.sign(ex)); out = np.where(np.abs(ex) < 1e-12, 0.5, (sgn > 0).astype(float)); return out, np.abs(ex) < 1e-12, fr

def rates(df, out, push, label):
    rows = []
    for dd in ("buy", "sell"):
        m = (df.dir == dd).values; w = int(((out == 1) & m).sum()); l = int(((out == 0) & m).sum()); p = int((push & m).sum())
        rows.append(dict(setting=label, dir=dd, n=int(m.sum()), wins=w, losses=l, pushes=p, push_share=p / m.sum(), win_rate_excl_pushes=w / max(w + l, 1), win_rate_pushes_half=(w + 0.5 * p) / m.sum()))
    r = pd.DataFrame(rows); return r

t.p("\n" + "=" * 100 + "\nS4.1/S4.2  de-trended win rates, replication and tie handling\n" + "=" * 100)
res = []
for lab, mask in (("ALL mints", np.ones(len(d), bool)), ("non-mayhem mints", ~d.is_may.values)):
    dd_ = d[mask].reset_index(drop=True); o, pu, fr = outcomes(dd_, dd_.price); r = rates(dd_, o, pu, f"{lab}; entry=post-trade price (log convention)"); res.append(r)
    sell, buy = r[r.dir == "sell"].iloc[0], r[r.dir == "buy"].iloc[0]
    t.p(f"  {lab}: buy+sell win rate (excl. pushes) = {buy.win_rate_excl_pushes:.4f} + {sell.win_rate_excl_pushes:.4f} = {buy.win_rate_excl_pushes + sell.win_rate_excl_pushes:.4f};  with pushes counted 0.5: {buy.win_rate_pushes_half:.4f} + {sell.win_rate_pushes_half:.4f} = {buy.win_rate_pushes_half + sell.win_rate_pushes_half:.4f}")
    m_ = dd_[dd_.pre_price.notna()].reset_index(drop=True); o2, pu2, fr2 = outcomes(m_, m_.pre_price); r2 = rates(m_, o2, pu2, f"{lab}; entry=PRE-trade price"); res.append(r2)
    sell2, buy2 = r2[r2.dir == "sell"].iloc[0], r2[r2.dir == "buy"].iloc[0]
    t.p(f"  {lab}: PRE-trade entry: buy+sell = {buy2.win_rate_excl_pushes:.4f} + {sell2.win_rate_excl_pushes:.4f} = {buy2.win_rate_excl_pushes + sell2.win_rate_excl_pushes:.4f}")
t.df(pd.concat(res, ignore_index=True))
# mean excess forward return by direction, both entry conventions (non-mayhem)
nm = d[~d.is_may].reset_index(drop=True)
for lab, ent in (("post-trade entry", nm.price), ("pre-trade entry", nm.pre_price)):
    ok = ent.notna(); fr = (nm.rprice - ent) / ent; med = fr[ok].groupby(nm.mint[ok]).transform("median")
    ex = (fr[ok] - med); g = ex.groupby(nm.dir[ok]).agg(["mean", "median", "size"]); t.p(f"\nmean/median excess forward return over the mint median, {lab} (non-mayhem):"); t.df(g.reset_index())

t.p("\n" + "=" * 100 + "\nS4.3  luck null for the published top-25 (permute outcomes within mint x hour x direction)\n" + "=" * 100)
nm = d[~d.is_may].reset_index(drop=True); o, pu, _ = outcomes(nm, nm.price)
cell = pd.factorize(nm.mint + "|" + nm.hour.astype(str) + "|" + nm.dir)[0]; wal, wnames = pd.factorize(nm.trade_user); W = len(wnames)
cnt = np.bincount(wal, minlength=W); obs = np.bincount(wal, weights=o, minlength=W) / np.maximum(cnt, 1)
rng = np.random.default_rng(5); NP = 100; ordc = np.argsort(cell, kind="stable"); cs = cell[ordc]; cuts = np.r_[0, np.flatnonzero(np.diff(cs)) + 1, len(cs)]; sizes = np.diff(cuts)
elig = np.flatnonzero(cnt >= 30); nul = np.empty((NP, len(elig)))
big = sizes > 1
for k in range(NP):
    key = rng.random(len(cs)); o2 = np.lexsort((key, cs)); perm = ordc[o2]          # random permutation of rows within each cell
    sh = np.empty(len(o)); sh[ordc] = o[perm]                                       # outcome now assigned to row ordc[i] comes from a random row of the same cell
    nul[k] = (np.bincount(wal, weights=sh, minlength=W) / np.maximum(cnt, 1))[elig]
t.p(f"cells {len(sizes):,} (singletons {int((~big).sum()):,} contribute nothing to the null's randomness); wallets with >= 30 scored trades: {len(elig):,}; permutations {NP}")
pos = {w: i for i, w in enumerate(wnames)}; epos = {w: j for j, w in enumerate(elig)}
mx = nul.max(axis=1); t.p(f"null: the best wallet (>=30 trades) reaches a mean outcome of {mx.mean():.4f} on average (95th percentile of the max {np.percentile(mx, 95):.4f}); observed best {obs[elig].max():.4f}; observed share of wallets >=30 trades above their own null 95th pct: {np.mean(obs[elig] > np.percentile(nul, 95, axis=0)):.3f} (expected 0.05)")
for csvn, label in (("elo_ratings_detrend_trade_20260901T110819.csv", "detrend leaderboard"), ("elo_ratings_combined_infra_excluded_v2.csv", "combined (infra-excluded v2) leaderboard")):
    lb = pd.read_csv(f"{C.PROJECT}/{csvn}"); lb = lb.rename(columns={"n_scored_matches": "n_scored_trades"}); lb = lb.sort_values("elo_rating", ascending=False).head(25); rows = []
    for _, r in lb.iterrows():
        i = pos.get(r.trade_user)
        if i is None or cnt[i] == 0: rows.append(dict(wallet=r.trade_user[:8], elo=r.elo_rating, n_log=r.n_scored_trades, n_here=0)); continue
        j = epos.get(i); p = (np.mean(nul[:, j] >= obs[i]) if j is not None else np.nan)
        # wallets below 30 trades: use a binomial-ish null from pooled permutations is not available -> report n only
        rows.append(dict(wallet=r.trade_user[:8], elo=r.elo_rating, n_log=int(r.n_scored_trades), n_here=int(cnt[i]), mean_outcome=obs[i], null_mean=(nul[:, j].mean() if j is not None else np.nan), null_p95=(np.percentile(nul[:, j], 95) if j is not None else np.nan), p_perm=p))
    L = pd.DataFrame(rows); t.p(f"\n{label} (top 25 by ELO; luck-null p only for wallets with >= 30 scored trades here, {NP} permutations so the smallest p is 0.01):"); t.df(L)
    ok = L.p_perm.notna(); t.p(f"  with a null available: {int(ok.sum())} of 25; above the null 95th percentile: {int((L.mean_outcome > L.null_p95)[ok].sum())}; p_perm <= 0.05: {int((L.p_perm[ok] <= 0.05).sum())}")
sm = pd.read_csv(f"{C.PROJECT}/elo_ratings_detrend_trade_20260901T110819.csv"); sm = sm.sort_values("elo_rating", ascending=False).head(25)
t.p(f"\nsmall-sample context: top-25 detrend leaderboard median n_scored_trades {sm.n_scored_trades.median():.0f}; share with n < 30: {(sm.n_scored_trades < 30).mean():.0%}")
bs = res[0]; t.verdict("S4/X5", "SEE TABLES", "tie share and pre-trade-entry rescoring decide whether the 0.88 sum is an artifact; luck-null counts decide the leaderboard")
t.close()
