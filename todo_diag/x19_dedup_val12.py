#!/usr/bin/env python3
"""
val12_cross_launchpad.py -- stayed / drifted check of the cross-launchpad ideas #24 (creator overlap), #25 (migration destination premise) and #27 (clone launches) on the `program` table.
Windows: SEP and OCT only (AUG has NO program table in the dataset -> reported as n/a, never as stayed).  The SEP program table starts 2026-09-08 12:10 UTC, so the SEP window is
[09-08 12:10, 09-12 15:04] (4.12 d) and the OCT window is the first 4.12 d of the OCT window [10-01 00:00, 10-05 03:00]; pump.fun-side quantities use the same windows.
Same code as idea24_25_27.py (the 2026-12-06 run): Meteora DBC pool-init `trader` vs pump.fun create.creator; hypergeometric enrichment vs all pump.fun traders; #27 normalized (name,symbol) exact
match within +-24 h vs a time-shifted null (+-48 h), with the rarity filter (a key appears <= k times on each side inside the window).
Logged originals (SEP, 09-08..09-12): #24 288 of 29,488 pump creators (0.98%) are Meteora-init wallets vs 0.12% of all pump traders = 8.3x enrichment (p ~ 1e-203); industrial creators (>= 20 mints) 24 of 876-884
(2.74%, 2.8x, p 6e-6); Raydium Launchpad traders 1.06x (generic); Meteora swap traders 0.71x.  #27 rarity-filtered (<= 1x): 422 pairs within +-24 h vs null 47 / 28 (9-15x); (<= 3x): 1,583 vs 236 / 145;
same-wallet pairs 7 (<= 1x), 30 (<= 3x); 34 of 286 dual-platform creators launched an identical (name,symbol) on both.  #25: 4,723 graduates, 0 graduate.mint and 0 graduate.pool in any program event.
Rules (val_common2): shares +-5 pp (rare shares: x0.5..2), levels +-25%, the #25 premise count must remain 0.   READ-ONLY.   Output: out/validation/val12_cross_launchpad.txt / .csv
"""
import sys; sys.path.insert(0, "."); sys.path.insert(0, "./validation_diag")
import val_common2 as V2; V = V2.V
V.OUT = './out/todo'; V.LABELS = ('SEP', 'OCT2')   # w2 copy: SEP reference + W2 = OCT2
from idea24_25_27 import hypergeom_sf, norm
import pandas as pd, numpy as np, glob, os
t = V.Tee("x19_dedup_val12"); con = V.connect("5GB", 4)
PROG = {"SEP": sorted(glob.glob(f"{V.ROOT}/2026-09_d01-12/program/*.parquet")), "OCT2": sorted(glob.glob("./out/todo/stage/OCT2/program/*.parquet"))}
M = {}; extra = []; EVN = {}
def put(k, lab, v): M.setdefault(k, {})[lab] = v
pmin = pd.Timestamp(con.execute(f"SELECT min(block_time) FROM read_parquet({PROG['SEP']!r})").fetchall()[0][0]).tz_convert("UTC")
LEN = pd.Timestamp(V.WINDOWS["SEP"][1]) - pmin
_o = con.execute(f"SELECT min(block_time), max(block_time) FROM read_parquet({PROG['OCT2']!r})").fetchall()[0]
WIN = {"SEP": (pmin, pd.Timestamp(V.WINDOWS["SEP"][1])), "OCT2": (pd.Timestamp(_o[0]).tz_convert("UTC"), pd.Timestamp(_o[1]).tz_convert("UTC"))}
t.p(f"program-comparable window length {LEN} ({LEN / pd.Timedelta(days=1):.2f} d); SEP {WIN['SEP'][0]} .. {WIN['SEP'][1]}; OCT2 {WIN['OCT2'][0]} .. {WIN['OCT2'][1]}")
for lab in ("SEP", "OCT2"):
    P0, P1 = WIN[lab]; days = (P1 - P0) / pd.Timedelta(days=1); pf = PROG[lab]
    if lab == "SEP": crf = V.win_files(con, "create", lab, P0, P1); trf = V.win_files(con, "trade", lab, P0, P1); grf = V.win_files(con, "graduate", lab, P0, P1)
    else: crf, trf, grf = [sorted(glob.glob(f"./out/todo/stage/OCT2/{tb}/*.parquet")) for tb in ("create", "trade", "graduate")]
    t.p(f"\n=== {lab}: {P0} .. {P1} ({days:.2f} d); program files {len(pf)}, create {len(crf)}, trade {len(trf)}, graduate {len(grf)}")
    for tb in ("prog", "pc", "pt", "g"): con.execute(f"DROP TABLE IF EXISTS {tb}")
    con.execute(f"""CREATE TABLE prog AS SELECT block_time, slot, topic, mint, json_extract_string(payload,'$.trader') trader, json_extract_string(payload,'$.pool') pool,
        json_extract_string(payload,'$.args.params.name') pname, json_extract_string(payload,'$.args.params.symbol') psym FROM (SELECT * FROM (SELECT *, row_number() OVER (PARTITION BY payload_hash ORDER BY block_time) rn FROM read_parquet({pf!r})) WHERE rn = 1)
        WHERE block_time BETWEEN TIMESTAMPTZ '{P0}' AND TIMESTAMPTZ '{P1}'""")
    for r in con.execute("SELECT topic, count(*), count(trader), count(DISTINCT trader), count(pname) FROM prog GROUP BY 1 ORDER BY 2 DESC").fetchall():
        extra.append(f"{lab} topic {r[0]}: rows {r[1]:,}; with trader {r[2]:,}; distinct traders {r[3]:,}; with name {r[4]:,}")
    con.execute(f"""CREATE TABLE pc AS SELECT mint, any_value(creator) creator, any_value(token_name) nm, any_value(symbol) sy, min(block_time) bt FROM read_parquet({crf!r}) GROUP BY mint
        HAVING min(block_time) BETWEEN TIMESTAMPTZ '{P0}' AND TIMESTAMPTZ '{P1}'""")
    con.execute(f"CREATE TABLE pt AS SELECT DISTINCT trade_user u FROM read_parquet({trf!r}) WHERE block_time BETWEEN TIMESTAMPTZ '{P0}' AND TIMESTAMPTZ '{P1}'")
    ncr, npc = con.execute("SELECT count(DISTINCT creator), count(*) FROM pc").fetchall()[0]; npt = con.execute("SELECT count(*) FROM pt").fetchall()[0][0]
    extra.append(f"{lab} pump.fun in window: mints {npc:,}; creators {ncr:,}; distinct trade_users {npt:,}")
    sc = con.execute("SELECT count(DISTINCT pool) FILTER (WHERE topic LIKE '%meteora%swap%') swap_pools, count(DISTINCT pool) FILTER (WHERE topic LIKE '%initialize_virtual_pool%') init_pools FROM prog").fetchone()
    both = con.execute("SELECT count(*) FROM (SELECT DISTINCT pool FROM prog WHERE topic LIKE '%meteora%swap%') a JOIN (SELECT DISTINCT pool FROM prog WHERE topic LIKE '%initialize_virtual_pool%') b USING (pool)").fetchone()[0]
    extra.append(f"{lab} SCOPE: distinct Meteora pools with a swap event in the window {sc[0]:,}; distinct pools with an init event {sc[1]:,}; swap pools that also have an init event in the window {both:,} = {both / max(sc[0], 1):.1%} of swap pools; (pools with swaps but no init: {sc[0] - both:,})")
    # ---- #24
    con.execute("CREATE OR REPLACE TABLE mi AS SELECT DISTINCT trader FROM prog WHERE topic LIKE '%initialize_virtual_pool%' AND trader IS NOT NULL")
    con.execute("CREATE OR REPLACE TABLE rt AS SELECT DISTINCT trader FROM prog WHERE topic LIKE '%raydium_launchpad%' AND trader IS NOT NULL")
    con.execute("CREATE OR REPLACE TABLE mt AS SELECT DISTINCT trader FROM prog WHERE topic LIKE '%meteora_dynamic_bonding_curve.swap%' AND trader IS NOT NULL")
    con.execute("CREATE OR REPLACE TABLE pcr AS SELECT DISTINCT creator FROM pc WHERE creator IS NOT NULL")
    con.execute("CREATE OR REPLACE TABLE ind AS SELECT creator FROM pc WHERE creator IS NOT NULL GROUP BY 1 HAVING count(*) >= 20")
    ni = con.execute("SELECT count(*) FROM ind").fetchall()[0][0]
    for key, tab, nm in (("mi", "mi", "Meteora-init wallets"), ("rt", "rt", "Raydium Launchpad traders"), ("mt", "mt", "Meteora swap traders")):
        nt = con.execute(f"SELECT count(*) FROM {tab}").fetchall()[0][0]; ov_cr = con.execute(f"SELECT count(*) FROM pcr p JOIN {tab} x ON x.trader = p.creator").fetchall()[0][0]
        ov_tr = con.execute(f"SELECT count(*) FROM pt p JOIN {tab} x ON x.trader = p.u").fetchall()[0][0]; rc, rt_ = ov_cr / max(ncr, 1), ov_tr / max(npt, 1)
        pval = hypergeom_sf(ov_cr, npt, ov_tr, ncr) if ov_tr else float("nan")
        extra.append(f"{lab} #24 {nm}: platform wallets {nt:,}; pump creators in it {ov_cr:,}/{ncr:,} ({100 * rc:.2f}%); all pump traders in it {ov_tr:,}/{npt:,} ({100 * rt_:.2f}%); enrichment {rc / rt_ if rt_ else float('nan'):.2f}x; hypergeom p {pval:.3g}")
        if key == "mi":
            put("24 pump.fun creators that are also Meteora-DBC pool-init wallets (share of creators)", lab, rc); put("24 enrichment of creators vs all pump traders among Meteora-init wallets (x)", lab, rc / rt_ if rt_ else float("nan"))
            put("24 Meteora-init wallets per day (platform size)", lab, nt / days); ovi = con.execute("SELECT count(*) FROM ind i JOIN mi x ON x.trader = i.creator").fetchall()[0][0]
            put("24 industrial creators (>= 20 mints in window) that are also Meteora-init wallets (share of industrial)", lab, ovi / max(ni, 1)); EVN[("24ind", lab)] = ovi; EVN[("24cr", lab)] = ov_cr
        elif key == "rt": put("24 enrichment of creators vs all traders among Raydium Launchpad traders (x)", lab, rc / rt_ if rt_ else float("nan"))
        else: put("24 enrichment of creators vs all traders among Meteora swap traders (x)", lab, rc / rt_ if rt_ else float("nan"))
    # ---- #27
    pdf = con.execute("SELECT mint, nm, sy, bt FROM pc").df(); mdf = con.execute("SELECT mint, pname, psym, block_time bt, trader FROM prog WHERE topic LIKE '%initialize_virtual_pool%'").df()
    pdf["k"] = pdf.nm.map(norm) + "|" + pdf.sy.map(norm); mdf["k"] = mdf.pname.map(norm) + "|" + mdf.psym.map(norm); pdf = pdf[pdf.k.str.len() > 3]; mdf = mdf[mdf.k.str.len() > 3]
    cmap = con.execute("SELECT mint, creator FROM pc").df().set_index("mint").creator
    for kk in (1, 3):
        cp, cm = pdf.k.value_counts(), mdf.k.value_counts(); keep = set(cp[cp <= kk].index) & set(cm[cm <= kk].index)
        m = pdf[pdf.k.isin(keep)].merge(mdf[mdf.k.isin(keep)], on="k", suffixes=("_p", "_m")); m["dt_h"] = (m.bt_m - m.bt_p).dt.total_seconds() / 3600
        n24 = int((m.dt_h.abs() <= 24).sum()); n_p = int(((m.dt_h - 48).abs() <= 24).sum()); n_m = int(((m.dt_h + 48).abs() <= 24).sum()); null = max((n_p + n_m) / 2, 0.5)
        same = int(((m.dt_h.abs() <= 24) & (m.trader.values == m.mint_p.map(cmap).values)).sum())
        put(f"27 rarity-filtered (<= {kk}x per side) exact-key pairs within +-24 h, per day", lab, n24 / days)
        put(f"27 excess over the time-shifted null (<= {kk}x) (observed / mean of +-48 h nulls)", lab, n24 / null)
        put(f"27 same-wallet pairs (<= {kk}x) per day", lab, same / days); EVN[(f"27n{kk}", lab)] = n24; EVN[(f"27s{kk}", lab)] = same
        extra.append(f"{lab} #27 (<= {kk}x): pump keys {len(pdf):,}, meteora keys {len(mdf):,}; pairs +-24 h {n24}; nulls +48 h {n_p}, -48 h {n_m}; same-wallet {same}")
    # ---- #25 premise
    con.execute(f"""CREATE TABLE g AS SELECT mint, any_value(pool) pool FROM read_parquet({grf!r}) GROUP BY mint HAVING min(block_time) BETWEEN TIMESTAMPTZ '{P0}' AND TIMESTAMPTZ '{P1}'""")
    ng = con.execute("SELECT count(*) FROM g").fetchall()[0][0]
    bm = con.execute("SELECT count(*) FROM g JOIN (SELECT DISTINCT mint FROM prog WHERE mint IS NOT NULL) p USING (mint)").fetchall()[0][0]
    bp = con.execute("SELECT count(*) FROM g JOIN (SELECT DISTINCT pool FROM prog WHERE pool IS NOT NULL) p USING (pool)").fetchall()[0][0]
    put("25 pump.fun graduates whose mint appears in any Meteora / Raydium Launchpad program event (count)", lab, float(bm)); put("25 pump.fun graduates whose destination pool appears in any program event (count)", lab, float(bp))
    extra.append(f"{lab} #25: graduates {ng:,}; mint in program events {bm}; pool in program events {bp}")

t.p("\n=========== RESULTS (SEP = reference; OCT2 = W2; AUG = n/a: no program table) ===========")
RULE = [("24 pump.fun creators that are also", "ratio", "0.98% (288 of 29,488)"), ("24 enrichment of creators vs all pump traders among Meteora", "level", "8.3x"), ("24 Meteora-init wallets per day", "level", "5,469 in 4 d"),
        ("24 industrial", "ratio", "2.74% (24 of ~880)"), ("24 enrichment of creators vs all traders among Raydium", "level", "1.06x (generic)"),
        ("24 enrichment of creators vs all traders among Meteora swap", "level", "0.71x"), ("27 rarity-filtered (<= 1x", "ratio", "422 pairs / 4.1 d"), ("27 rarity-filtered (<= 3x", "ratio", "1,583 pairs / 4.1 d"),
        ("27 excess over the time-shifted null (<= 1x)", "ratio", "9-15x (422 vs 47 / 28)"), ("27 excess over the time-shifted null (<= 3x)", "ratio", "~8x (1,583 vs 236 / 145)"), ("27 same-wallet pairs (<= 1x)", "ratio", "7"), ("27 same-wallet pairs (<= 3x)", "ratio", "30"),
        ("25 pump.fun graduates whose mint", "null", "0 of 4,723"), ("25 pump.fun graduates whose destination", "null", "0 of 4,723")]
for k, vals in M.items():
    kind, orig = next((r[1], r[2]) for r in RULE if k.startswith(r[0])); ev = None
    if k.startswith("24 pump.fun creators that are also"): ev = {l: EVN[("24cr", l)] for l in ("SEP", "OCT2")}
    if k.startswith("24 industrial"): ev = {l: EVN[("24ind", l)] for l in ("SEP", "OCT2")}
    if k.startswith("27 same-wallet pairs (<= 1x)"): ev = {l: EVN[("27s1", l)] for l in ("SEP", "OCT2")}
    if k.startswith("27 same-wallet pairs (<= 3x)"): ev = {l: EVN[("27s3", l)] for l in ("SEP", "OCT2")}
    V2.rec(t, k.split()[0], k[len(k.split()[0]) + 1:], vals, kind, orig, bound=0.5, events=ev)
t.p("\nmore detail:"); [t.p("  " + e) for e in extra]
for idea in ("24", "25", "27"): t.verdict(f"#{idea} (val12)", V2.overall(idea) + " (OCT2 only; AUG has no program table)", "see rows above")
V2.save("x19_dedup_val12"); t.close()
