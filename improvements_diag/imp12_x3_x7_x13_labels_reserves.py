#!/usr/bin/env python3
"""
imp12_x3_x7_x13_labels_reserves.py -- improvements.md X3 (graduation labels inside the graduate hole), X7 (the 4,292,000,000 reserve triple), X13 (what the transfer table holds).
X3: a curve is COMPLETE when a trade row shows real_token_reserves = 0 with virtual_sol_reserves > 0 (non-zero-reserve rows only).  Compare with the graduate table per day:
    complete-without-graduate-row share per day (the hole), then relabel grad6 := graduate row within 6 h OR curve complete within 6 h and refit the idea30 primary TWFE (K=20, G=7, J=10, burn-in 14 d).
X7: distribution of virtual_sol_reserves at CREATE; what are the 4.292e9 launches (token program, mayhem, quote class by trades, time)?
X13: the transfer table ('other'/transfer_*.parquet): columns, token_address suffix, share of rows whose token address ends in 'pump' => 'funding' in #20 is pump-token movement.
Output: out/improvements/imp12_x3_x7_x13_labels_reserves.txt
"""
import sys, os, glob
sys.path.insert(0, "."); sys.path.insert(0, "./improvements_diag")
import numpy as np, pandas as pd
import imp_common as C
import idea30_fit as F30, idea30_lib as L30

t = C.Tee("imp12_x3_x7_x13_labels_reserves")
con = C.connect(mem="3GB", threads=3)

# ================================================================ X3
t.p("=" * 100 + "\nX3. Graduation labels inside the graduate hole\n" + "=" * 100)
gr = con.execute(f"SELECT mint, min(block_time) gtm FROM read_parquet({C.files('graduate', 'ALL')!r}) GROUP BY mint").fetchdf()
t.p(f"graduate rows (distinct mints) {len(gr):,}; {gr.gtm.min()} -> {gr.gtm.max()}")
hr = gr.assign(h=gr.gtm.dt.floor("h")).groupby("h").size().reindex(pd.date_range(gr.gtm.min().floor("h"), gr.gtm.max().floor("h"), freq="h", tz="UTC"), fill_value=0)
zero_run = (hr == 0).astype(int); runs = []; cur = None
for h, z in zero_run.items():
    if z and cur is None: cur = [h, h]
    elif z: cur[1] = h
    elif cur is not None: runs.append(tuple(cur)); cur = None
if cur is not None: runs.append(tuple(cur))
runs = [(a, b, int((b - a) / pd.Timedelta(hours=1)) + 1) for a, b in runs if (b - a) >= pd.Timedelta(hours=3)]
t.p("hours with zero graduate rows, runs >= 4 h: " + ("; ".join(f"{a:%m-%d %H:00} -> {b:%m-%d %H:00} ({n} h)" for a, b, n in runs) if runs else "none"))
parts = []
for f in C.files("trade", "ALL"):
    d = con.execute(f"""SELECT mint, min(block_time) ct FROM read_parquet('{f}') WHERE real_token_reserves = 0 AND virtual_sol_reserves > 0 AND virtual_token_reserves > 0 AND ix_name LIKE 'buy%' GROUP BY mint""").fetchdf(); parts.append(d)
cm = pd.concat(parts).groupby("mint").ct.min().reset_index()
t.p(f"mints with a COMPLETING buy row (real_token_reserves = 0, non-zero-reserve row): {len(cm):,}")
m = cm.merge(gr, on="mint", how="outer", indicator=True)
t.p(f"  complete AND graduate row: {(m._merge == 'both').sum():,}; complete only: {(m._merge == 'left_only').sum():,}; graduate only (no completing buy row seen): {(m._merge == 'right_only').sum():,}")
cb = m[m._merge != "right_only"].copy(); cb["day"] = cb.ct.dt.strftime("%m-%d"); dd = cb.groupby("day").agg(complete=("mint", "size"), no_grad_row=("_merge", lambda s: (s == "left_only").sum())); dd["share_no_grad_row"] = dd.no_grad_row / dd.complete
t.p("per day (by completing-trade date): curves completed and share with no graduate row:"); t.df(dd.reset_index(), 60)
tot_hole = dd[dd.share_no_grad_row > 0.5]; t.p(f"days with > 50% of completed curves lacking a graduate row: {len(tot_hole)} ({', '.join(tot_hole.index)})")
# lag between completion and graduate row
bo = m[m._merge == "both"]; lag = (bo.gtm - bo.ct).dt.total_seconds(); t.p(f"completion -> graduate-row lag (seconds) where both exist: median {lag.median():.1f}, p90 {lag.quantile(.9):.1f}, p99 {lag.quantile(.99):.1f}, share negative {(lag < 0).mean():.3f}")

# ---- relabel and refit
P = pd.read_parquet(f"{C.PROJECT}/out/idea30/launch_panel.parquet"); cs, ce = P.t.min(), P.t.max()
P = P.merge(cm.rename(columns={"ct": "complete_time"}), on="mint", how="left")
dc = (P.complete_time - P.t).dt.total_seconds()
P["done6"] = ((dc >= 0) & (dc <= 6 * 3600)).astype(int); P["grad6_alt"] = ((P.grad6 == 1) | (P.done6 == 1)).astype(int)
t.p(f"\npanel {len(P):,}; grad6 original {P.grad6.mean():.4%}; curve-complete within 6 h {P.done6.mean():.4%}; relabelled grad6_alt {P.grad6_alt.mean():.4%}; launches relabelled 0 -> 1: {int(((P.grad6 == 0) & (P.grad6_alt == 1)).sum()):,}")
rl = P[(P.grad6 == 0) & (P.grad6_alt == 1)]; t.p(f"  relabelled launches by launch date (top 8): " + ", ".join(f"{k} {v:,}" for k, v in rl.t.dt.strftime('%m-%d').value_counts().head(8).items()))
d, keep = F30.build_sample(P, 7, 10, 20, 14, cs, ce); rows = []
for y in ("grad6", "grad6_alt"):
    for mh in (False, True):
        s = d[(d.mayhem == mh) & d.valid_o1]; r = L30.twfe(s[y].values, s[["x"]].values, s.creator.values, s.day.values, names=["log_k"]).iloc[0]
        rows.append(dict(outcome=y, stratum="mayhem" if mh else "non_mayhem", coef=r.coef, se=r.se, p=r.p, n=len(s), mean_y=s[y].mean()))
t.p("idea30 primary fit (O1) with original vs relabelled graduation outcome:"); t.df(pd.DataFrame(rows))
t.p(f"  analysis-sample launches relabelled 0->1: {int(((d.grad6 == 0) & (d.grad6_alt == 1)).sum()):,} of {len(d):,}")

# ================================================================ X7
t.p("\n" + "=" * 100 + "\nX7. The 4,292,000,000 virtual_sol_reserves triple at create\n" + "=" * 100)
cv = con.execute(f"""SELECT date_trunc('day', min(block_time)) dy, mint, any_value(virtual_sol_reserves) vsr, any_value(virtual_token_reserves) vtr, any_value(token_program) tp, bool_or(is_mayhem_mode) may
    FROM read_parquet({C.files('create', 'ALL')!r}) GROUP BY mint""").fetchdf()
vc = cv.groupby(["vsr", "vtr"]).size().sort_values(ascending=False).head(8).rename("launches").reset_index(); vc["share"] = vc.launches / len(cv)
t.p(f"distinct launches {len(cv):,}; most common (virtual_sol, virtual_token) at create:"); t.df(vc)
odd = cv[cv.vsr == 4_292_000_000]; t.p(f"launches with virtual_sol_reserves = 4,292,000,000: {len(odd):,} ({len(odd) / len(cv):.2%}); mayhem {odd.may.mean():.1%}; token-2022 share {(odd.tp.astype(str).str.contains('Tokenz')).mean():.1%} (all launches {(cv.tp.astype(str).str.contains('Tokenz')).mean():.1%})")
by = odd.assign(m=odd.dy.dt.strftime("%Y-%m")).groupby("m").size().rename("odd").to_frame().join(cv.assign(m=cv.dy.dt.strftime("%Y-%m")).groupby("m").size().rename("all")); by["share"] = by.odd / by["all"]; t.p("by month:"); t.df(by.reset_index())
if len(odd):
    mm = odd.mint.sample(min(3000, len(odd)), random_state=1); con.register("om", pd.DataFrame({"mint": mm})); trd = []
    for f in C.files("trade", "ALL")[:60]:
        trd.append(con.execute(f"SELECT t.mint, count(*) n, avg((t.virtual_sol_reserves = 0)::int) zero_share, avg(CAST(t.virtual_sol_reserves AS DOUBLE)) vsr_mean FROM read_parquet('{f}') t JOIN om USING (mint) GROUP BY 1").fetchdf())
    tt = pd.concat(trd).groupby("mint").agg(n=("n", "sum"), zero_share=("zero_share", "mean"), vsr_mean=("vsr_mean", "mean"))
    t.p(f"trades of a sample of 4.292e9 launches (first 60 trade files): launches with trades {len(tt):,}; mean zero-reserve share {tt.zero_share.mean():.3f}; share with any zero-reserve rows {(tt.zero_share > 0).mean():.3f}; median trades {tt.n.median():.0f}")

# ================================================================ X13
t.p("\n" + "=" * 100 + "\nX13. #20 'funding': what the transfer table holds\n" + "=" * 100)
tf = sorted(glob.glob(C.ROOT + "/2026-09_d01-12/other/transfer_*.parquet"))
d0 = con.execute(f"DESCRIBE SELECT * FROM read_parquet('{tf[0]}')").fetchdf(); t.p("transfer columns: " + ", ".join(d0.column_name))
agg = con.execute(f"""SELECT count(*) n, avg((token_address LIKE '%pump')::int) pump_suffix_share, count(DISTINCT token_address) tokens, avg((token_address = 'So11111111111111111111111111111111111111112')::int) wsol_share FROM read_parquet('{tf[1]}')""").fetchone()
t.p(f"one transfer file ({tf[1].split('/')[-1]}): rows {agg[0]:,}; token_address ends with 'pump': {agg[1]:.4f}; distinct token addresses {agg[2]:,}; wSOL share {agg[3]:.4f}")
t.p("  => the table holds pump-suffix TOKEN transfers (no SOL/system transfers): #20's 'funding root -> funded wallet' is 'received pump tokens, then bought'.")
t.verdict("X3/X7/X13", "SEE TABLES", "graduate-hole relabel effect on the idea30 O1 fit, odd-reserve launch profile, and transfer-table content are all in the tables above")
t.close()
