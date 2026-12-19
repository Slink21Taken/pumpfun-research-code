#!/usr/bin/env python3
"""
val13_priority_fee.py -- stayed / drifted check of the priority-fee ideas #1 (fee-weighted concentration), #3 (platform fee temperature vs graduation), #9 (fee regime / break detector) and #11 (tx_index vs
compute_unit_price calibration) on txmeta.  Windows: SEP and OCT only (AUG txmeta, 7.8 GB, was not downloaded -> n/a, never 'stayed').
Logged originals (research_done.txt, 2026-09_d01-12, mostly 1 file or the whole date_dir):
  #11  pearson(tx_index, compute_unit_price) = 0.001115 on 3,704,829 joined rows ('essentially zero; fee does NOT predict within-slot ordering').
  #3   all three correlations of launch-time platform fee level with graduation have max |corr| = 0.007249 ('clean negative').
  #1   window = first 20 trades of a mint, top-1 buyer share of SOL vs that wallet's entry-tx fee: pearson(top1_pct, priority_fee) -0.0163, (compute_unit_price) -0.0158, (tip_amount) -0.0238; by activity
       tercile -0.0116 (1-4 buys) / -0.0046 (5-11) / -0.0004 (12-20) ('weak, concentrated in low-activity mints'); logged as NOT TRUSTWORTHY at headline level (is_buy vs ix_name filter disagreement 30.6%).
  #9   (1 txmeta file, 29 hours, 08-08..08-10): hourly median CU price 100,000-666,666; median priority fee 20,000-99,999; p90 priority fee 'mostly 999,999-1,000,000 (near ceiling)'; no clean n_tx-vs-fee correlation.
Definitions here: txmeta deduped by payload_hash; buy = trade ix_name LIKE 'buy%' (NOT the original's ix_name='buy' / is_buy TRUE, which disagreed on 30.6% of mints) so #1 levels are not expected to equal the logged ones - the
check is whether the sign / size / tercile shape persists across SEP and OCT under ONE convention; first 20 trades ranked by (slot, coalesce(tx_index,0), payload_hash); dominant buyer's entry signature = that wallet's first buy;
graduation flag = graduate row within 6 h of the create.   Rules (val_common2): corr = |x - SEP| <= 0.05 and same sign (both |x| < 0.02 counts as stayed); levels +-25%; shares +-5 pp; rare rates x0.5..2.   READ-ONLY.
Output: out/validation/val13_priority_fee.txt / .csv
"""
import sys; sys.path.insert(0, "./validation_diag")
import val_common2 as V2; V = V2.V
import pandas as pd, numpy as np
t = V.Tee("val13_priority_fee"); con = V.connect("8GB", 8)
M = {}; extra = []
def put(k, lab, v): M.setdefault(k, {})[lab] = v
def txf(lab, t0, t1):
    keep = []
    for f in V.TXMETA[lab]:
        r = con.execute(f"SELECT min(block_time), max(block_time) FROM read_parquet('{f}')").fetchone()
        if r[0] is not None and r[1] >= pd.Timestamp(t0) and r[0] <= pd.Timestamp(t1): keep.append(f)
    return keep
def pear(a, b):
    m = a.notna() & b.notna(); return float(np.corrcoef(a[m], b[m])[0, 1]) if m.sum() > 30 else float("nan")
for lab in ("SEP", "OCT"):
    W0, W1 = V.WINDOWS[lab]; CE = V.cohort_end(lab); days = (pd.Timestamp(W1) - pd.Timestamp(W0)) / pd.Timedelta(days=1)
    tmf = txf(lab, W0, W1); trf = V.win_files(con, "trade", lab); crf = V.win_files(con, "create", lab, W0, CE); grf = V.win_files(con, "graduate", lab)
    t.p(f"\n=== {lab}: {W0} -> {W1}; txmeta files {len(tmf)}, trade {len(trf)}, create {len(crf)}, graduate {len(grf)}")
    for tb in ("tm", "cr", "gr"): con.execute(f"DROP TABLE IF EXISTS {tb}")
    con.execute(f"""CREATE TABLE tm AS SELECT block_time bt, slot, tx_index ti, signature, compute_unit_price cup, priority_fee pf, tip_amount tip FROM (SELECT *, row_number() OVER (PARTITION BY payload_hash ORDER BY block_time) rn
        FROM read_parquet({tmf!r}) WHERE block_time BETWEEN TIMESTAMPTZ '{W0}' AND TIMESTAMPTZ '{W1}') WHERE rn = 1""")
    n_tm = con.execute("SELECT count(*), count(cup), count(pf), count(tip), count(ti) FROM tm").fetchall()[0]; extra.append(f"{lab} txmeta rows {n_tm[0]:,}; non-null cup {n_tm[1]:,}, pf {n_tm[2]:,}, tip {n_tm[3]:,}, tx_index {n_tm[4]:,}")
    # ---- #11
    r = con.execute("SELECT corr(ti, cup), corr(ti, pf), count(*) FROM tm WHERE ti IS NOT NULL AND cup IS NOT NULL").fetchall()[0]
    put("11 pearson(tx_index, compute_unit_price), all txmeta rows", lab, float(r[0])); put("11 pearson(tx_index, priority_fee), all txmeta rows", lab, float(r[1]))
    w = con.execute("""WITH r AS (SELECT slot, rank() OVER (PARTITION BY slot ORDER BY ti) a, rank() OVER (PARTITION BY slot ORDER BY cup) b FROM tm WHERE ti IS NOT NULL AND cup IS NOT NULL),
        s AS (SELECT slot, corr(a, b) c, count(*) n FROM r GROUP BY slot HAVING count(*) >= 5 AND count(DISTINCT b) >= 2 AND count(DISTINCT a) >= 2) SELECT avg(c), median(c), count(*), avg(n) FROM s WHERE c IS NOT NULL""").fetchall()[0]
    put("11 mean within-slot rank correlation (tx_index vs compute_unit_price; slots with >= 5 txs)", lab, float(w[0]))
    for nm, col in (("priority_fee", "pf"), ("tip_amount", "tip")):
        w2 = con.execute(f"""WITH r AS (SELECT slot, rank() OVER (PARTITION BY slot ORDER BY ti) a, rank() OVER (PARTITION BY slot ORDER BY {col}) b FROM tm WHERE ti IS NOT NULL AND {col} IS NOT NULL),
            s AS (SELECT slot, corr(a, b) c FROM r GROUP BY slot HAVING count(*) >= 5 AND count(DISTINCT b) >= 2 AND count(DISTINCT a) >= 2) SELECT avg(c), count(*) FROM s WHERE c IS NOT NULL""").fetchall()[0]
        put(f"11 mean within-slot rank correlation (tx_index vs {nm}; slots with >= 5 txs and >= 2 distinct values)", lab, float(w2[0])); extra.append(f"{lab} #11 within-slot {nm}: slots {w2[1]:,}")
    put("9 share of txs paying a tip (tip_amount > 0)", lab, float(con.execute("SELECT avg((tip > 0)::int) FROM tm WHERE tip IS NOT NULL").fetchall()[0][0]))
    extra.append(f"{lab} #11: rows used {r[2]:,}; within-slot: slots {w[2]:,} (mean {w[3]:.1f} txs); median slot corr {w[1]:.4f}")
    # ---- #9 hourly series + #3
    h = con.execute("SELECT date_trunc('hour', bt) h, count(*) n, median(cup) med_cup, quantile_cont(cup, 0.9) p90_cup, median(pf) med_pf, quantile_cont(pf, 0.9) p90_pf, avg((pf >= 999999)::int) ceil_pf, avg(pf) mean_pf FROM tm GROUP BY 1 ORDER BY 1").df()
    h = h[h.n >= 0.2 * h.n.median()]   # drop partial edge hours
    put("9 median over hours of the hourly median compute_unit_price", lab, float(h.med_cup.median())); put("9 median over hours of the hourly median priority_fee", lab, float(h.med_pf.median()))
    put("9 median over hours of the hourly p90 priority_fee", lab, float(h.p90_pf.median())); put("9 share of txs with priority_fee >= 999,999 (near-ceiling)", lab, float(con.execute("SELECT avg((pf >= 999999)::int) FROM tm WHERE pf IS NOT NULL").fetchall()[0][0]))
    put("9 corr(hourly n_tx, hourly median compute_unit_price)", lab, pear(h.n, h.med_cup)); put("9 hourly median CU price: max / min over the window (x)", lab, float(h.med_cup.max() / max(h.med_cup.min(), 1)))
    trail = h.med_cup.rolling(24, min_periods=24).median().shift(1); jump = ((h.med_cup / trail >= 2) | (h.med_cup / trail <= 0.5)).sum()
    put("9 hours whose median CU price is >= 2x or <= 0.5x the trailing 24-h median, per day (break-detector hits)", lab, float(jump / days))
    extra.append(f"{lab} #9: hours {len(h)}; hourly median CU price min {h.med_cup.min():,.0f} max {h.med_cup.max():,.0f}; median priority_fee min {h.med_pf.min():,.0f} max {h.med_pf.max():,.0f}; p90 priority_fee min {h.p90_pf.min():,.0f} max {h.p90_pf.max():,.0f}; n_tx/hour {h.n.min():,.0f}-{h.n.max():,.0f}")
    con.execute(f"""CREATE TABLE cr AS SELECT mint, min(block_time) bt FROM read_parquet({crf!r}) WHERE block_time BETWEEN TIMESTAMPTZ '{W0}' AND TIMESTAMPTZ '{CE}' GROUP BY mint""")
    con.execute(f"CREATE TABLE gr AS SELECT mint, min(block_time) gt FROM read_parquet({grf!r}) GROUP BY mint")
    c3 = con.execute("SELECT date_trunc('hour', cr.bt) h, (gr.gt IS NOT NULL AND gr.gt <= cr.bt + INTERVAL 6 HOUR)::int grad FROM cr LEFT JOIN gr USING (mint)").df().merge(h[["h", "med_cup", "med_pf", "mean_pf"]], on="h")
    for nm, col in (("hourly median compute_unit_price", "med_cup"), ("hourly median priority_fee", "med_pf"), ("hourly mean priority_fee", "mean_pf")):
        put(f"3 pearson(launch-hour {nm}, graduated within 6 h)", lab, pear(c3.grad.astype(float), c3[col])); put(f"3 spearman(launch-hour {nm}, graduated within 6 h)", lab, pear(c3.grad.astype(float), c3[col].rank()))
    extra.append(f"{lab} #3: launches {len(c3):,}; graduated within 6 h {c3.grad.mean():.4f}; launch hours {c3.h.nunique()}")
    # ---- #1
    con.execute("DROP TABLE IF EXISTS dom")
    con.execute(f"""CREATE TABLE dom AS WITH tr AS (SELECT t.mint, t.trade_user u, t.ix_name, t.sol_amount, t.signature sig, t.slot, coalesce(t.tx_index, 0) ti, t.payload_hash ph,
          row_number() OVER (PARTITION BY t.payload_hash ORDER BY t.block_time) dd FROM read_parquet({trf!r}) t JOIN cr ON cr.mint = t.mint AND t.block_time >= cr.bt AND t.block_time <= cr.bt + INTERVAL 1 HOUR WHERE t.trade_user IS NOT NULL),
        rk AS (SELECT *, row_number() OVER (PARTITION BY mint ORDER BY slot, ti, ph) r FROM tr WHERE dd = 1), e AS (SELECT * FROM rk WHERE r <= 20),
        w AS (SELECT mint, u, sum(sol_amount) s, min_by(sig, r) sig FROM e WHERE ix_name LIKE 'buy%' GROUP BY mint, u),
        m AS (SELECT mint, sum(s) tot, count(*) nw FROM w GROUP BY mint), nb AS (SELECT mint, count(*) nbuys FROM e WHERE ix_name LIKE 'buy%' GROUP BY mint),
        d AS (SELECT w.mint, w.s / m.tot top1, nb.nbuys, w.sig, row_number() OVER (PARTITION BY w.mint ORDER BY w.s DESC, w.u) rn FROM w JOIN m USING (mint) JOIN nb USING (mint) WHERE m.tot > 0)
        SELECT mint, top1, nbuys, sig FROM d WHERE rn = 1""")
    d1 = con.execute(f"""SELECT dom.mint, dom.top1, dom.nbuys, any_value(tm.pf) pf, any_value(tm.cup) cup, any_value(tm.tip) tip FROM dom JOIN
        (SELECT signature, priority_fee pf, compute_unit_price cup, tip_amount tip FROM read_parquet({tmf!r})) tm ON tm.signature = dom.sig GROUP BY dom.mint, dom.top1, dom.nbuys""").df()
    for nm, col in (("priority_fee", "pf"), ("compute_unit_price", "cup"), ("tip_amount", "tip")): put(f"1 pearson(top-1 buyer share of first-20 buys, dominant wallet's entry {nm})", lab, pear(d1.top1, d1[col].astype(float)))
    put("1 spearman(top-1 share, dominant wallet's entry priority_fee)", lab, pear(d1.top1.rank(), d1.pf.rank()))
    for nm, lo, hi in (("1-4 buys", 1, 4), ("5-11 buys", 5, 11), ("12-20 buys", 12, 20)):
        s_ = d1[(d1.nbuys >= lo) & (d1.nbuys <= hi)]; put(f"1 pearson(top-1 share, entry priority_fee) in the {nm} stratum", lab, pear(s_.top1, s_.pf.astype(float))); extra.append(f"{lab} #1 stratum {nm}: n = {len(s_):,}")
    put("1 median top-1 buyer share of the first-20 buys", lab, float(d1.top1.median()))
    extra.append(f"{lab} #1: mints with a dominant buyer and a txmeta row {len(d1):,}; pf non-null {d1.pf.notna().sum():,}")

t.p("\n=========== RESULTS (SEP = reference; AUG = n/a: txmeta not downloaded) ===========")
RULE = [("11 pearson", "corr", "0.001115 (pearson tx_index vs CU price, 3.7M rows)"), ("11 mean within-slot", "corr", None), ("9 median over hours of the hourly median compute", "level", "100,000-666,666 (hourly range, 29 h, Aug)"),
        ("9 median over hours of the hourly median priority", "level", "20,000-99,999 (hourly range)"), ("9 median over hours of the hourly p90", "level", "999,999-1,000,000"), ("9 share of txs", "share", None),
        ("9 corr(", "corr", "'no clean n_tx-vs-fee correlation'"), ("9 hourly median CU price: max", "level", None), ("9 hours whose", "ratio", None),
        ("3 pearson", "corr", "max |corr| 0.007249"), ("3 spearman", "corr", "max |corr| 0.007249"),
        ("1 pearson(top-1 buyer share of first-20 buys, dominant wallet's entry priority", "corr", "-0.0163 (w20)"), ("1 pearson(top-1 buyer share of first-20 buys, dominant wallet's entry compute", "corr", "-0.0158"),
        ("1 pearson(top-1 buyer share of first-20 buys, dominant wallet's entry tip", "corr", "-0.0238"), ("1 spearman", "corr", None), ("1 pearson(top-1 share, entry priority_fee) in the 1-4", "corr", "-0.0116"),
        ("1 pearson(top-1 share, entry priority_fee) in the 5-11", "corr", "-0.0046"), ("1 pearson(top-1 share, entry priority_fee) in the 12-20", "corr", "-0.0004"), ("1 median top-1", "share", "0.5657 (graduated) / 0.6109 (not)")]
for k, vals in M.items():
    kind, orig = next((r[1], r[2]) for r in RULE if k.startswith(r[0]))
    V2.rec(t, k.split()[0], k[len(k.split()[0]) + 1:], vals, kind, orig)
t.p("\nmore detail:"); [t.p("  " + e) for e in extra]
for idea in ("1", "3", "9", "11"): t.verdict(f"#{idea} (val13)", V2.overall(idea) + " (SEP vs OCT only; AUG txmeta not downloaded)", "see rows above")
V2.save("val13_priority_fee"); t.close()
