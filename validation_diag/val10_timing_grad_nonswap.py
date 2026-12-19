#!/usr/bin/env python3
"""
val10_timing_grad_nonswap.py -- stayed / drifted checks for the timing & graduation ideas that need only create / graduate / trade (all three windows SEP, AUG, OCT):
  #12 creator launch cadence   logged (research_done.txt, Part 2, 1 create file + later 23-file run): 66.7% of creators one-shot; median of per-creator median gap 572.5 s;
                               25th percentile of the per-creator median gap = 0 s (same-block batch drops); 23% of multi-launch creators have mean gap 0; top-10 creators = 821-3,264 launches.
  #14 creator self-trade time  logged: 99.7% of creator self-trades in slot offset 0 from the create slot; re-measured on 23 files: 283,566 raw pairs, conclusion unchanged
                               ('creator self-trading is universally bundled with create').
  #16 dead-reserve timestamp   logged: top rows only (18 mints with 2 s .. 25 h of trades AFTER real_token_reserves stopped changing); no distribution. First distribution here.
  #18 graduation-moment dump   logged: 11,221 graduate signatures; 0.58% (65) have any trade in the same signature; 0 sells; all 65 buy-only.
  #25 (graduate-table part)    logged: seed classes TINY<1 / MID 1-80 / NORMAL 80-90 / HIGH>90 SOL = 3,539 / 730 / 6,849 / 55 of 11,173 graduates (31.7% / 6.5% / 61.3% / 0.5%).
Rules (pre-declared, val_common2): shares +-5 pp; levels +-25%; rare-event rates within x0.5..x2.  Windows = val_common WINDOWS; launch cohorts created <= end - 6 h; creates / graduates deduped by mint,
trades deduped by payload_hash; buy = ix_name LIKE 'buy%'; ordering (slot, coalesce(tx_index,0), payload_hash).  READ-ONLY.
Output: out/validation/val10_timing_grad_nonswap.txt / .csv
"""
import sys; sys.path.insert(0, "./validation_diag")
import val_common2 as V2; V = V2.V
import pandas as pd, numpy as np
t = V.Tee("val10_timing_grad_nonswap"); con = V.connect("8GB", 8)
M = {}
def put(k, lab, v): M.setdefault(k, {})[lab] = v
extra = []
for lab in V.LABELS:
    W0, W1 = V.WINDOWS[lab]; CE = V.cohort_end(lab); days = (pd.Timestamp(CE) - pd.Timestamp(W0)) / pd.Timedelta(days=1)
    crf = V.win_files(con, "create", lab, W0, CE); trf = V.win_files(con, "trade", lab); grf = V.win_files(con, "graduate", lab)
    t.p(f"\n=== {lab}: window {W0} -> {W1}; launch cohort until {CE} ({days:.2f} d); create files {len(crf)}, trade files {len(trf)}, graduate files {len(grf)}")
    con.execute("DROP TABLE IF EXISTS cr")
    con.execute(f"""CREATE TABLE cr AS SELECT mint, any_value(creator) creator, min(block_time) bt, min(slot) slot, any_value(signature) sig, any_value(real_token_reserves) r0
        FROM read_parquet({crf!r}) WHERE block_time >= TIMESTAMPTZ '{W0}' AND block_time <= TIMESTAMPTZ '{CE}' AND creator IS NOT NULL GROUP BY mint""")
    nl = con.execute("SELECT count(*) FROM cr").fetchall()[0][0]; t.p(f"  launches in cohort (deduped by mint): {nl:,}")
    # ---------------- #12
    c = con.execute("""WITH o AS (SELECT creator, epoch(bt) - epoch(lag(bt) OVER (PARTITION BY creator ORDER BY bt, slot, mint)) g FROM cr)
                       SELECT creator, count(*) n, median(g) mg FROM o GROUP BY 1""").df()
    multi = c[c.n >= 2]; ns = np.sort(c.n.values)[::-1]
    put("12 one-shot creator share", lab, float((c.n == 1).mean()))
    put("12 median of per-creator median gap, multi-launch creators (s)", lab, float(multi.mg.median()))
    put("12 multi-launch creators with median gap < 1 s (share)", lab, float((multi.mg < 1).mean()))
    put("12 share of launches by industrial creators (>= 20 launches in window)", lab, float(c[c.n >= 20].n.sum() / c.n.sum()))
    put("12 industrial creators per day", lab, float((c.n >= 20).sum() / days))
    put("12 share of launches by the top 1% of creators", lab, float(ns[: max(1, int(np.ceil(0.01 * len(ns))))].sum() / ns.sum()))
    extra.append(f"{lab} #12: creators {len(c):,}; multi-launch {len(multi):,}; top-10 creators launches {ns[:10].tolist()}")
    # ---------------- #14
    x = con.execute(f"""SELECT cr.mint, min(t.slot) - cr.slot off, bool_or(t.signature = cr.sig) bundled
        FROM cr JOIN read_parquet({trf!r}) t ON t.mint = cr.mint AND t.trade_user = cr.creator AND t.block_time <= TIMESTAMPTZ '{W1}' GROUP BY cr.mint, cr.slot""").df()
    put("14 launches with a creator self-trade (share of launches)", lab, len(x) / nl)
    put("14 self-trade first appears in the create slot (offset 0) (share of self-trade launches)", lab, float((x.off == 0).mean()))
    put("14 self-trade offset <= 2 slots (share)", lab, float((x.off <= 2).mean()))
    put("14 self-trade in the SAME signature as the create (share)", lab, float(x.bundled.mean()))
    put("14 median slot offset of the first self-trade", lab, float(x.off.median()))
    extra.append(f"{lab} #14: launches {nl:,}; with self-trade {len(x):,}; offset p90 {x.off.quantile(.9):.0f}, max {x.off.max():.0f}")
    # ---------------- #18
    b = con.execute(f"""WITH g AS (SELECT DISTINCT signature FROM read_parquet({grf!r}) WHERE block_time BETWEEN TIMESTAMPTZ '{W0}' AND TIMESTAMPTZ '{W1}'),
        b AS (SELECT t.signature, bool_or(t.ix_name = 'sell') has_sell, bool_or(t.ix_name LIKE 'buy%') has_buy, any_value(t.trade_user) u FROM read_parquet({trf!r}) t JOIN g ON g.signature = t.signature GROUP BY t.signature)
        SELECT (SELECT count(*) FROM g) n_sig, count(*) n_bundled, count(*) FILTER (WHERE has_sell) n_sell, count(*) FILTER (WHERE has_buy AND NOT has_sell) n_buy_only, count(DISTINCT u) n_users FROM b""").fetchdf().iloc[0]
    top = con.execute(f"""WITH g AS (SELECT DISTINCT signature FROM read_parquet({grf!r}) WHERE block_time BETWEEN TIMESTAMPTZ '{W0}' AND TIMESTAMPTZ '{W1}')
        SELECT t.trade_user, count(DISTINCT t.signature) n FROM read_parquet({trf!r}) t JOIN g ON g.signature = t.signature GROUP BY 1 ORDER BY 2 DESC LIMIT 3""").fetchall()
    put("18 graduate signatures with ANY trade in the same signature (share)", lab, float(b.n_bundled / b.n_sig))
    put("18 graduate signatures with a SELL in the same signature (share)", lab, float(b.n_sell / b.n_sig))
    put("18 graduate signatures per day", lab, float(b.n_sig / ((pd.Timestamp(W1) - pd.Timestamp(W0)) / pd.Timedelta(days=1))))
    extra.append(f"{lab} #18: signatures {int(b.n_sig):,}; bundled {int(b.n_bundled):,}; with sell {int(b.n_sell):,}; buy-only {int(b.n_buy_only):,}; top bundled users {[(u[:8], n) for u, n in top]}")
    # ---------------- #25 graduate-table part
    g = con.execute(f"""SELECT mint, any_value(sol_amount) / 1e9 seed FROM read_parquet({grf!r}) GROUP BY mint HAVING min(block_time) BETWEEN TIMESTAMPTZ '{W0}' AND TIMESTAMPTZ '{W1}'""").df()
    put("25 graduates per day", lab, len(g) / ((pd.Timestamp(W1) - pd.Timestamp(W0)) / pd.Timedelta(days=1)))
    put("25 seed class TINY (<1 SOL-unit) share of graduates", lab, float((g.seed < 1).mean()))
    put("25 seed class MID (1-80) share", lab, float(((g.seed >= 1) & (g.seed < 80)).mean()))
    put("25 seed class NORMAL (80-90) share", lab, float(((g.seed >= 80) & (g.seed <= 90)).mean()))
    put("25 seed class HIGH (>90) share", lab, float((g.seed > 90).mean()))
    extra.append(f"{lab} #25: graduates {len(g):,}")
    # ---------------- #16
    con.execute("DROP TABLE IF EXISTS gr"); con.execute(f"CREATE TABLE gr AS SELECT DISTINCT mint FROM read_parquet({grf!r})")
    con.execute("DROP TABLE IF EXISTS tr")
    con.execute(f"""CREATE TABLE tr AS SELECT mint, bt, slot, ti, ph, r, vs FROM (SELECT t.mint, t.block_time bt, t.slot, coalesce(t.tx_index, 0) ti, t.payload_hash ph, t.real_token_reserves r, t.virtual_sol_reserves vs,
        row_number() OVER (PARTITION BY t.payload_hash ORDER BY t.block_time) dd
        FROM read_parquet({trf!r}) t JOIN cr ON cr.mint = t.mint AND t.block_time >= cr.bt AND t.block_time <= cr.bt + INTERVAL 6 HOUR AND t.block_time <= TIMESTAMPTZ '{W1}'
        LEFT JOIN gr ON gr.mint = t.mint WHERE gr.mint IS NULL) WHERE dd = 1""")
    d = con.execute("""WITH z AS (SELECT mint, bool_or(vs = 0) zero FROM tr GROUP BY 1),
        seq AS (SELECT mint, bt, r IS DISTINCT FROM lag(r) OVER (PARTITION BY mint ORDER BY slot, ti, ph) chg FROM
                (SELECT mint, bt, slot, ti, ph, r FROM tr UNION ALL SELECT cr.mint, cr.bt, cr.slot, -1, NULL::BLOB, cr.r0 FROM cr WHERE cr.mint IN (SELECT mint FROM tr))),
        dd AS (SELECT mint, max(CASE WHEN chg THEN bt END) death, max(bt) last, count(*) - 1 n FROM seq GROUP BY mint)
        SELECT dd.mint, z.zero, dd.n, epoch(dd.last) - epoch(dd.death) trickle, count(*) FILTER (WHERE s.bt > dd.death) n_after
        FROM seq s JOIN dd USING (mint) JOIN z USING (mint) GROUP BY dd.mint, z.zero, dd.n, dd.last, dd.death""").df()
    nz = d[(d.n >= 2)]; ok = nz[~nz.zero]; tr_ = ok[ok.trickle >= 60]
    put("16 non-graduated mints (>=2 trades) containing a zero-reserve row (share)", lab, float(nz.zero.mean()))
    put("16 mints with >=60 s of trades after the last real-reserve change, per 10,000 non-graduated mints (non-zero-reserve)", lab, float(len(tr_) / max(len(ok), 1) * 1e4))
    put("16 share of trade rows that come after the last real-reserve change (non-graduated, non-zero-reserve)", lab, float(ok.n_after.sum() / max(ok.n.sum(), 1)))
    put("16 median trickle (s) among mints with trickle > 0", lab, float(ok[ok.trickle > 0].trickle.median()) if (ok.trickle > 0).any() else float("nan"))
    extra.append(f"{lab} #16: non-graduated mints with >=2 trades {len(nz):,}; non-zero-reserve {len(ok):,}; with >=60 s trickle {len(tr_):,}; max trickle {ok.trickle.max():.0f} s; trickle>0 {int((ok.trickle > 0).sum()):,}")
    con.execute("DROP TABLE IF EXISTS tr")

t.p("\n=========== RESULTS (SEP = reference; rules pre-declared in val_common2) ===========")
RULE = {"12 one-shot": "share", "12 median": "level", "12 multi-launch": "share", "12 share of launches by ind": "share", "12 industrial": "level", "12 share of launches by the top": "share",
        "14 launches": "share", "14 self-trade first": "share", "14 self-trade offset": "share", "14 self-trade in": "share", "14 median": "level",
        "18 graduate signatures with ANY": "ratio", "18 graduate signatures with a SELL": "ratio", "18 graduate signatures per": "level",
        "25 graduates": "level", "25 seed class": "share", "16 non-graduated": "share", "16 mints with": "ratio", "16 share of trade": "ratio", "16 median": "level"}
ORIG = {"12 one-shot": "66.7% (Sep, 1 file)", "12 median of": "572.5 s", "12 multi-launch": "25th pct = 0 s", "14 self-trade first": "99.7%", "14 self-trade in": "'universally bundled' (conclusion)",
        "18 graduate signatures with ANY": "0.58%", "18 graduate signatures with a SELL": "0.00%", "25 seed class TINY": "31.7%", "25 seed class MID": "6.5%", "25 seed class NORMAL": "61.3%", "25 seed class HIGH": "0.5%"}
for k, vals in M.items():
    kind = next(v for p, v in RULE.items() if k.startswith(p)); orig = next((v for p, v in ORIG.items() if k.startswith(p)), None)
    V2.rec(t, k.split()[0], k[len(k.split()[0]) + 1:], vals, kind, orig)
t.p("\nmore detail:"); [t.p("  " + e) for e in extra]
for idea in ("12", "14", "16", "18", "25"):
    t.verdict(f"#{idea} (val10)", V2.overall(idea), "see rows above")
V2.save("val10_timing_grad_nonswap"); t.close()
