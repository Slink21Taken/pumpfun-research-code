#!/usr/bin/env python3
"""
pred1_freeze.py -- PRE-REGISTRATION STEP 1 (written 2026-12-08, BEFORE any test-window data (NEW1 = 2026-09-21 -> 09-25 22:00, OCT2 = 2026-10-06 03:28 -> 10-08 03:30) is scored).
Freezes, from the TRAINING window AUG (2026-08-16 00:00 -> 08-20 22:00) only:
  (a) the frozen prediction list = the 500 wallets with the best MID-entry de-trended win rate (>= 100 scored trades, agent excluded; ties by address),
      exactly the val09 definition (validation_diag/val09_persistent_wallets_pnl.py);
  (b) each eligible wallet's TRAINING profile (n scored trades, median price impact, share of trades within 10 s of the mint's create row) and its matching cell;
  (c) five matched control draws (seeds 11..15) and five placebo "top" groups (seeds 21..25), all drawn from NON-top eligible wallets.
Input: the AUG scored-trade cache written by validation_diag/val02_winrate_edge.py (per-trade win flags, impact, age).  No other window is read.
Outputs: out/todo/pred1_frozen_list.csv (+ .sha256), pred1_train_profiles.parquet, pred1_control_draws.csv, pred1_placebo_groups.csv.
"""
import hashlib, sys, os
import numpy as np, pandas as pd, duckdb

CACHE = "./out/cache/val_cache/scored_AUG.parquet"
OUT = "./out/todo"; os.makedirs(OUT, exist_ok=True)
AGENT = "BwWK17cbHxwWBKZkUYvzxLcNQ1YVyaFezduWbtm2de6s"
con = duckdb.connect(); con.execute("PRAGMA memory_limit='3GB'; PRAGMA threads=3")
P = con.execute(f"""SELECT trade_user u, count(win_mid) n_scored, avg(win_mid) wr, median(impact) med_impact,
    avg(CASE WHEN age_s IS NOT NULL AND age_s < 10 THEN 1.0 ELSE 0.0 END) early_share
    FROM read_parquet('{CACHE}') WHERE trade_user <> '{AGENT}' AND win_mid IS NOT NULL GROUP BY 1 HAVING count(win_mid) >= 100""").fetchdf()
P = P.sort_values(["wr", "u"], ascending=[False, True]).reset_index(drop=True)
P["rank"] = np.arange(1, len(P) + 1); P["is_top"] = P["rank"] <= 500
nb = pd.cut(P.n_scored, [99, 199, 399, 799, 10**9], labels=False)
ib = pd.qcut(P.med_impact.rank(method="first"), 3, labels=False); eb = pd.qcut(P.early_share.rank(method="first"), 3, labels=False)
P["cell"] = nb.astype(int) * 100 + ib.astype(int) * 10 + eb.astype(int)
top = P[P.is_top]; rest = P[~P.is_top].sort_values("u")
top[["u", "rank", "wr", "n_scored"]].to_csv(f"{OUT}/pred1_frozen_list.csv", index=False)
h = hashlib.sha256(open(f"{OUT}/pred1_frozen_list.csv", "rb").read()).hexdigest(); open(f"{OUT}/pred1_frozen_list.csv.sha256", "w").write(h + "\n")
P.to_parquet(f"{OUT}/pred1_train_profiles.parquet", index=False)
draws = []
for k, seed in enumerate((11, 12, 13, 14, 15), 1):
    rng = np.random.default_rng(seed); short = 0
    for cell, g in top.groupby("cell"):
        pool = rest[rest.cell == cell]; m = min(len(g), len(pool)); short += len(g) - m
        pick = rng.choice(len(pool), m, replace=False) if m else []
        for i in pick: draws.append(dict(draw=k, u=pool.iloc[i].u, cell=cell))
    print(f"control draw {k}: shortfall {short}")
pd.DataFrame(draws).to_csv(f"{OUT}/pred1_control_draws.csv", index=False)
pl = []
for k, seed in enumerate((21, 22, 23, 24, 25), 1):
    rng = np.random.default_rng(seed); pick = rng.choice(len(rest), 500, replace=False)
    for i in pick: pl.append(dict(group=k, u=rest.iloc[i].u))
pd.DataFrame(pl).to_csv(f"{OUT}/pred1_placebo_groups.csv", index=False)
print(f"eligible AUG wallets (>=100 scored trades, agent excluded): {len(P):,}; top 500 train win rate {top.wr.mean():.4f} (range {top.wr.min():.4f}-{top.wr.max():.4f}); rest mean {rest.wr.mean():.4f}")
print(f"top-500 profile: median n_scored {top.n_scored.median():.0f}, median impact {top.med_impact.median():.4f}, early share {top.early_share.mean():.3f}; rest: {rest.n_scored.median():.0f}, {rest.med_impact.median():.4f}, {rest.early_share.mean():.3f}")
print("cells used by top:", top.cell.nunique(), "| frozen list sha256:", h)
for f in ("pred1_control_draws.csv", "pred1_placebo_groups.csv", "pred1_train_profiles.parquet"):
    print(f, hashlib.sha256(open(f"{OUT}/{f}", "rb").read()).hexdigest())
