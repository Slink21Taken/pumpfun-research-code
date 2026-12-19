#!/usr/bin/env python3
"""
val11_swap_graduation.py -- stayed / drifted check of idea #15 (graduation / post-graduation capture speed) and the swap-based part of #25 (zombie / dead graduates) on THREE swap slices
(only 3 swap files were downloaded: AUG 2 files = 24 h, OCT 1 file = 12 h; SEP uses local files for a 24 h slice).  Swap files hold ~12 h each (1.9-2.5 GB), so every slice is a sample
of 600-1,100 graduates, NOT the 11,221 of the original run -> every number is a sample estimate and the +-5 pp / +-25% rules are loose in the other direction (noise).  The SEP slice is
therefore first compared with the LOGGED full-date_dir numbers to show that the slice reproduces them.

Logged originals (research_done.txt 'IDEA #15', 2026-12-06 addenda p, u, idea25b):
  latency (n = 9,723 wSOL-quoted pools): first pumpswap swap same slot 53.4%, <= 1 slot 70.5%, <= 5 slots 90.1%, <= 25 slots 96.6%, median 0, p90 5 slots;
  first MEANINGFUL swap (wSOL leg >= 0.05 SOL, n = 8,807): same slot 58.3%, <= 5 slots 81.4%, <= 25 slots 89.1%, p90 32 slots;
  first meaningful swapper: top-10 wallets 30.1% of mints, #1 = the mayhem agent BwWK17.. (10.6%), 242 wallets with >= 5 wins take 61.3%;
  normal-seed (80-90) graduates: >= 20x seed price within 5 slots 38.2%, single wSOL leg >= 1,000 SOL 16.5% (08-31..09-12), 48.5% / 19.8% in the clean window; October remote scan: 9.9% / 5.7% (other triggers);
  truly dead graduates (no swap rows at all, >= 1 h runway): 0.70% (TINY 0.08, MID 0.96, NORMAL 0.99); no wSOL swap 7.97%.
Definitions here: graduate rows deduped by mint; swaps joined on graduate.pool == swap.pool, dex any, deduped by payload_hash, within [graduate slot, graduate time + 1 h]; wSOL leg = the amount
on the wSOL side; price = wSOL/1e9 / (token/1e6); seed price = graduate.sol_amount/1e9 / (mint_amount/1e6); NORMAL = seed 80-90; 'meaningful' = wSOL leg >= 0.05 SOL; graduates are taken in
[slice start, slice end - 1 h] so each has a 1 h runway.  Top-10 / repeat-winner shares are computed on an equal-size random subsample (fixed md5 order) because they depend on N.
OCT is also recomputed from the earlier remote scan (out/remote_pool_scan/oct: first slots after EVERY graduate, whole window) as a bigger-sample cross-check of the first-5-slot numbers.
Pre-declared rules: shares +-5 pp, levels +-25%, rare-event rates x0.5..x2 (val_common2).   READ-ONLY.   Output: out/validation/val11_swap_graduation.txt / .csv
"""
import sys; sys.path.insert(0, "./validation_diag")
import val_common2 as V2; V = V2.V
import pandas as pd, numpy as np, glob
t = V.Tee("val11_swap_graduation"); con = V.connect("8GB", 8); WS = V.WSOL; AG = V.AGENT
SL = {"SEP": ("2026-09-08 02:00:00+00", "2026-09-09 02:00:00+00"), "AUG": ("2026-08-16 02:02:00+00", "2026-08-17 02:02:00+00"), "OCT": ("2026-10-01 03:26:30+00", "2026-10-01 15:26:00+00")}
M = {}; extra = []; FR = {}; EV = {}
def put(k, lab, v): M.setdefault(k, {})[lab] = v

def per_mint(swtab, gtab):
    """one row per graduate with first-swap offsets, first meaningful swapper, price multiple and max wSOL leg in the first 5 slots, 1h-activity flags"""
    return con.execute(f"""SELECT g.mint, g.seed, g.gt,
        min(w.slot - g.gslot) FILTER (WHERE w.wl IS NOT NULL) off_any,
        min(w.slot - g.gslot) FILTER (WHERE w.wl >= 50000000) off_m,
        min_by(w.trader, (w.slot - g.gslot) * 1000000 + w.ti) FILTER (WHERE w.wl >= 50000000) first_m_trader,
        max(((w.wl / 1e9) / (w.tl / 1e6)) / (g.seed / (g.ma / 1e6))) FILTER (WHERE w.slot - g.gslot <= 5 AND w.wl >= 50000000 AND w.tl > 0) mult5,
        max(w.wl) FILTER (WHERE w.slot - g.gslot <= 5 AND w.buy) / 1e9 leg5,
        count(w.pool) n_any, count(w.wl) n_wsol
        FROM {gtab} g LEFT JOIN {swtab} w ON w.pool = g.pool GROUP BY g.mint, g.seed, g.gt, g.gslot""").df()

for lab in V.LABELS:
    S0, S1 = SL[lab]; swf = V.win_files(con, "swap", lab, S0, S1); grf = V.win_files(con, "graduate", lab, S0, S1)
    tmax = con.execute(f"SELECT max(block_time) FROM read_parquet({swf!r})").fetchall()[0][0]; tmin = con.execute(f"SELECT min(block_time) FROM read_parquet({swf!r})").fetchall()[0][0]
    S0e = max(pd.Timestamp(S0), pd.Timestamp(tmin).tz_convert("UTC")); S1e = min(pd.Timestamp(S1), pd.Timestamp(tmax).tz_convert("UTC")) - pd.Timedelta(hours=1)
    t.p(f"\n=== {lab}: swap files {len(swf)} ({tmin} .. {tmax}); graduates between {S0e} and {S1e} (1 h runway)")
    con.execute("DROP TABLE IF EXISTS g"); con.execute("DROP TABLE IF EXISTS sw")
    con.execute(f"""CREATE TABLE g AS SELECT mint, any_value(pool) pool, min(slot) gslot, min(block_time) gt, any_value(sol_amount) / 1e9 seed, any_value(mint_amount) ma
        FROM read_parquet({grf!r}) GROUP BY mint HAVING min(block_time) BETWEEN TIMESTAMPTZ '{S0e}' AND TIMESTAMPTZ '{S1e}'""")
    con.execute(f"""CREATE TABLE sw AS SELECT pool, slot, ti, trader, wl, tl, buy FROM (SELECT s.pool, s.slot, coalesce(s.tx_index, 0) ti, s.trader,
        CASE WHEN s.input_mint = '{WS}' THEN s.input_amount WHEN s.output_mint = '{WS}' THEN s.output_amount END wl,
        CASE WHEN s.input_mint = '{WS}' THEN s.output_amount WHEN s.output_mint = '{WS}' THEN s.input_amount END tl, s.input_mint = '{WS}' buy,
        row_number() OVER (PARTITION BY s.payload_hash ORDER BY s.block_time) dd
        FROM read_parquet({swf!r}) s JOIN g ON g.pool = s.pool WHERE s.slot >= g.gslot AND s.block_time <= g.gt + INTERVAL 1 HOUR) WHERE dd = 1""")
    f = per_mint("sw", "g"); f["cls"] = np.where(f.seed < 1, "TINY", np.where(f.seed < 80, "MID", np.where(f.seed <= 90, "NORMAL", "HIGH"))); FR[lab] = f
    nrm = f[f.cls == "NORMAL"]; wa = f[f.off_any.notna()]; ma = f[f.off_m.notna()]
    extra.append(f"{lab}: graduates {len(f):,} (NORMAL {len(nrm):,}, TINY {(f.cls == 'TINY').sum():,}, MID {(f.cls == 'MID').sum():,}, HIGH {(f.cls == 'HIGH').sum():,}); ALL with a wSOL swap {len(wa):,}, with a meaningful swap {len(ma):,}; NORMAL with a meaningful swap {int(nrm.off_m.notna().sum()):,}")
    # latency + first swapper: ALL wSOL-quoted graduates (same denominator as the logged numbers, which included TINY / mayhem pools)
    put("15 ALL: first wSOL swap in the graduation slot (share of pools with a wSOL swap)", lab, float((wa.off_any == 0).mean()))
    put("15 ALL: first wSOL swap within 5 slots (share)", lab, float((wa.off_any <= 5).mean()))
    put("15 ALL: median slot offset of the first wSOL swap", lab, float(wa.off_any.median()))
    put("15 ALL: first MEANINGFUL swap (>= 0.05 SOL) in the graduation slot (share)", lab, float((ma.off_m == 0).mean()))
    put("15 ALL: first MEANINGFUL swap within 5 slots (share)", lab, float((ma.off_m <= 5).mean()))
    put("15 ALL: p90 slot offset of the first meaningful swap", lab, float(ma.off_m.quantile(.9)))
    put("15 ALL: first meaningful swapper is the mayhem agent BwWK17 (share of mints with one)", lab, float((ma.first_m_trader == AG).mean()))
    # price pump: NORMAL-seed only (as logged)
    put("15 NORMAL: pools with price >= 20x seed within 5 slots (share of all NORMAL)", lab, float((nrm.mult5 >= 20).mean()))
    put("15 NORMAL: pools with price >= 2x seed within 5 slots (share)", lab, float((nrm.mult5 >= 2).mean()))
    put("15 NORMAL: pools with a single wSOL buy leg >= 1,000 SOL in 5 slots (share)", lab, float((nrm.leg5 >= 1000).mean()))
    # zombies (all classes)
    ev = {}
    for c in ("NORMAL", "TINY", "MID"):
        s_ = f[f.cls == c]; put(f"25 {c} graduates with NO swap row at all in the first hour (share)", lab, float((s_.n_any == 0).mean()) if len(s_) else float("nan")); ev[(c, lab)] = int((s_.n_any == 0).sum())
    put("25 ALL graduates with no swap row at all in the first hour (share)", lab, float((f.n_any == 0).mean())); ev[("ALL", lab)] = int((f.n_any == 0).sum())
    put("25 ALL graduates with no wSOL-leg swap in the first hour (share)", lab, float((f.n_wsol == 0).mean())); ev[("NOWSOL", lab)] = int((f.n_wsol == 0).sum())
    EV.update(ev)
    extra.append(f"{lab} #25 counts: dead(no swap) {(f.n_any == 0).sum()} of {len(f)}; no wSOL swap {(f.n_wsol == 0).sum()}; by class dead TINY {((f.cls == 'TINY') & (f.n_any == 0)).sum()}, MID {((f.cls == 'MID') & (f.n_any == 0)).sum()}, NORMAL {((f.cls == 'NORMAL') & (f.n_any == 0)).sum()}")

# equal-N subsamples for concentration metrics (they depend on N): ALL classes (matches the logged 30.1%) and NORMAL only
for tag, sel in (("ALL", lambda f: f.first_m_trader.notna()), ("NORMAL", lambda f: (f.cls == "NORMAL") & f.first_m_trader.notna())):
    nmin = min(int(sel(f).sum()) for f in FR.values()); t.p(f"\nequal-N subsample for first-swapper concentration ({tag}): N = {nmin} pools with a meaningful first swap per slice")
    for lab, f in FR.items():
        s_ = f[sel(f)].copy(); s_["h"] = (s_.mint + "x").map(lambda x: __import__("hashlib").md5(x.encode()).hexdigest()); s_ = s_.sort_values("h").head(nmin)
        vc = s_.first_m_trader.value_counts(); put(f"15 {tag}: top-10 first-meaningful-swapper wallets' share of mints (equal-N subsample)", lab, float(vc.head(10).sum() / len(s_)))
        put(f"15 {tag}: mints won by wallets with >= 3 first-swap wins in the subsample (share)", lab, float(vc[vc >= 3].sum() / len(s_)))
        extra.append(f"{lab} {tag} top-3 first meaningful swappers: " + ", ".join(f"{k[:8]}={v}" for k, v in vc.head(3).items()))

# OCT bigger-sample cross-check from the remote scan (first slots after every graduate, whole window)
rs = sorted(glob.glob("./out/remote_pool_scan/oct/*.parquet")); W0, W1 = V.WINDOWS["OCT"]; CE = V.cohort_end("OCT"); grf = V.win_files(con, "graduate", "OCT", W0, W1)
con.execute("DROP TABLE IF EXISTS go"); con.execute("DROP TABLE IF EXISTS so")
con.execute(f"""CREATE TABLE go AS SELECT mint, any_value(pool) pool, min(slot) gslot, min(block_time) gt, any_value(sol_amount) / 1e9 seed, any_value(mint_amount) ma
    FROM read_parquet({grf!r}) GROUP BY mint HAVING min(block_time) BETWEEN TIMESTAMPTZ '{W0}' AND TIMESTAMPTZ '{CE}'""")
mo = con.execute(f"SELECT max(slot - gslot) FROM read_parquet({rs!r}) WHERE NOT keep_all").fetchall()[0][0]
con.execute(f"""CREATE TABLE so AS SELECT pool, slot, coalesce(tx_index, 0) ti, trader, CASE WHEN input_mint = '{WS}' THEN input_amount WHEN output_mint = '{WS}' THEN output_amount END wl,
    CASE WHEN input_mint = '{WS}' THEN output_amount WHEN output_mint = '{WS}' THEN input_amount END tl, input_mint = '{WS}' buy FROM read_parquet({rs!r}) WHERE slot - gslot <= 5""")
fo = per_mint("so", "go"); fo["cls"] = np.where(fo.seed < 1, "TINY", np.where(fo.seed < 80, "MID", np.where(fo.seed <= 90, "NORMAL", "HIGH"))); no = fo[fo.cls == "NORMAL"]; mo_ = no[no.off_m.notna()]
extra.append(f"OCT full-window cross-check (remote scan; max slot offset kept {mo}): NORMAL graduates {len(no):,}; >=20x in 5 slots {float((no.mult5 >= 20).mean()):.4f}; >=2x {float((no.mult5 >= 2).mean()):.4f}; "
             f"megabuy leg>=1000 SOL {float((no.leg5 >= 1000).mean()):.4f}; first meaningful swap same slot {float((mo_.off_m == 0).mean()):.4f}, <=5 slots {float((mo_.off_m <= 5).mean()):.4f}; agent first {float((mo_.first_m_trader == AG).mean()):.4f}; "
             f"top-10 share {float(mo_.first_m_trader.value_counts().head(10).sum() / len(mo_)):.4f} (N={len(mo_):,}, not equal-N)")

t.p("\n=========== RESULTS (SEP slice = reference; rules pre-declared in val_common2) ===========")
RULE = [("15 ALL: first wSOL swap in", "share", "53.4%"), ("15 ALL: first wSOL swap within", "share", "90.1%"), ("15 ALL: median slot", "level", "0"), ("15 ALL: first MEANINGFUL swap (>= 0.05 SOL) in", "share", "58.3%"), ("15 ALL: first MEANINGFUL swap within", "share", "81.4%"),
        ("15 ALL: p90 slot offset", "level", "32 slots (to 2.2 h window)"), ("15 NORMAL: pools with price >= 20x", "share", "38.2% (08-31..09-12); 48.5% clean window"), ("15 NORMAL: pools with price >= 2x", "share", "56% (08-31..09-12)"),
        ("15 NORMAL: pools with a single", "share", "16.5% / 19.8%"), ("15 ALL: first meaningful swapper is the mayhem", "share", "10.6%"), ("15 ALL: top-10", "share", "30.1%"), ("15 NORMAL: top-10", "share", None), ("15 ALL: mints won", "share", "61.3% (>=5 wins, full sample)"), ("15 NORMAL: mints won", "share", None),
        ("25 NORMAL", "ratio", "0.99%"), ("25 TINY", "ratio", "0.08%"), ("25 MID", "ratio", "0.96%"), ("25 ALL graduates with no swap", "ratio", "0.70%"), ("25 ALL graduates with no wSOL", "share", "7.97%")]
for k, vals in M.items():
    kind, orig = next((r[1], r[2]) for r in RULE if k.startswith(r[0]))
    evk = {"25 NORMAL": "NORMAL", "25 TINY": "TINY", "25 MID": "MID", "25 ALL graduates with no swap": "ALL"}.get(next((p for p in ("25 NORMAL", "25 TINY", "25 MID", "25 ALL graduates with no swap") if k.startswith(p)), ""))
    ev_ = {lab: EV[(evk, lab)] for lab in V.LABELS} if evk else ({"SEP": EV[("NOWSOL", "SEP")]} if k.startswith("25 ALL graduates with no wSOL") else None)
    V2.rec(t, k.split()[0], k[len(k.split()[0]) + 1:], vals, kind, orig, events=ev_)
t.p("\nmore detail:"); [t.p("  " + e) for e in extra]
for idea in ("15", "25"): t.verdict(f"#{idea} (val11)", V2.overall(idea), "see rows above")
V2.save("val11_swap_graduation"); t.close()
