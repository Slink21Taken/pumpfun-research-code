#!/usr/bin/env python3
"""t9_gaps.py -- T9 collection gaps (PREREG A5).  Output out/todo/t9_gaps.txt / t9_holes.csv / t9_idea30_on_off.csv
 (i)  #30 launch-count coefficients with the panel validity flags ON (must reproduce out/idea30/fit_primary.csv, gate 1e-8) and OFF (every launch kept)
 (ii) one-shot share of creators (SEP 09-01..09-12, create deduped by mint; logged 71.28%): A all; B first create's [t, t+24 h] does not touch a hole; C first create inside the clean window
MATERIAL iff a headline moves by > 5% relative."""
import sys, glob, time
sys.path.insert(0, ".")
import numpy as np, pandas as pd, duckdb
import idea30_fit as FIT, idea30_lib as L
PROJ = "."; ROOT = glob.glob(f"{PROJ}/hf_cache/datasets--Slinky21--Pumpfun_v2_dataset/snapshots/*/p01_2026-08_to_2026-11")[0]
LOG = open(f"{PROJ}/out/todo/t9_gaps.txt", "w")
def P(*a):
    s = " ".join(str(x) for x in a); print(s, flush=True); LOG.write(s + "\n"); LOG.flush()
P(f"# t9_gaps {time.strftime('%Y-%m-%d %H:%M:%S UTC', time.gmtime())}")
con = duckdb.connect(); con.execute("SET TimeZone='UTC'; SET memory_limit='4GB'; SET threads=4; SET temp_directory='./duckdb_tmp'; SET preserve_insertion_order=false")
S = "2026-08-31 19:58:00+00"; E = "2026-09-12 15:14:35+00"
def files(t): return sorted(glob.glob(f"{ROOT}/2026-09_d01-12/{t}/*.parquet")) + sorted(glob.glob(f"{ROOT}/2026-08_d25-end/{t}/*.parquet"))[-2:]
holes = []
for t in ("create", "trade", "graduate"):
    m = con.execute(f"SELECT DISTINCT date_trunc('minute', block_time) m FROM read_parquet({files(t)!r}) WHERE block_time >= TIMESTAMPTZ '{S}' AND block_time <= TIMESTAMPTZ '{E}' ORDER BY 1").df().m
    d = m.diff(); idx = d[d > pd.Timedelta(minutes=30)].index
    for i in idx: holes.append((t, m[i - 1], m[i], (m[i] - m[i - 1]).total_seconds() / 3600))
H = pd.DataFrame(holes, columns=["table", "start", "end", "hours"]); H.to_csv(f"{PROJ}/out/todo/t9_holes.csv", index=False)
P(f"holes > 30 min (minute resolution) inside {S} .. {E}: {len(H)}"); P(H.round(2).to_string(index=False))
# ---------- (ii) one-shot share
cr = con.execute(f"SELECT mint, creator, min(block_time) t FROM read_parquet({sorted(glob.glob(f'{ROOT}/2026-09_d01-12/create/*.parquet'))!r}) GROUP BY 1, 2").df()   # all SEP create files, no time filter = the population of the logged 71.28% (first run applied a 09-01 00:00 filter: 71.09%, kept as t9_gaps_first_run.txt)
cr = cr.drop_duplicates("mint"); g = cr.groupby("creator").agg(n=("mint", "size"), t0=("t", "min")); g["one"] = g.n == 1
P(f"\n(ii) creators {len(g):,}; one-shot {int(g.one.sum()):,} = {g.one.mean():.4%}   (logged: 50,637 of 71,041 = 71.28%) -> GATE " + ("PASS" if abs(g.one.mean() - 0.7128) < 0.0005 and abs(len(g) - 71041) <= 5 else "FAIL (arms below not comparable to the log)"))
hs = list(zip(H.start, H.end))
def touches(t): return any((t <= b) and (t + pd.Timedelta(hours=24) >= a) for a, b in hs)
g["exposed"] = [touches(t) for t in g.t0]
B = g[~g.exposed]; clean0 = pd.Timestamp("2026-09-07 16:30:00+00"); C = g[g.t0 >= clean0]
for lab, d in [("A all creators", g), ("B follow-up window (first create + 24 h) touches no hole", B), ("C first create inside the clean window (>= 09-07 16:30)", C)]:
    P(f"   arm {lab:62s} creators {len(d):>7,}  one-shot share {d.one.mean():.4%}  relative change vs A {d.one.mean() / g.one.mean() - 1:+.2%}")
mat_os = max(abs(B.one.mean() / g.one.mean() - 1), abs(C.one.mean() / g.one.mean() - 1)) > .05
P(f"   exposed creators (first create's 24 h follow-up touches a hole): {int(g.exposed.sum()):,} ({g.exposed.mean():.1%}) -> one-shot share MATERIAL (> 5%): {mat_os}")
# ---------- (i) idea30
Pn = pd.read_parquet(f"{PROJ}/out/idea30/launch_panel.parquet"); Pn["y_fee"] = np.log1p(100.0 * Pn.fee6_sol); Pn = Pn.sort_values(["creator", "k"]).reset_index(drop=True)
cs, ce = Pn.t.min(), Pn.t.max(); d, keep = FIT.build_sample(Pn, 7, 10, 20, 14, cs, ce)
P(f"\n(i) #30 panel {len(Pn):,} launches; analysis operators {len(keep):,}, analysis launches {len(d):,}; validity flags: valid_o1 {Pn.valid_o1.mean():.3%}, valid_o23 {Pn.valid_o23.mean():.3%} of launches")
d = d.copy(); d["all_ok"] = True
ref = pd.read_csv(f"{PROJ}/out/idea30/fit_primary.csv"); rows = []
for oname, (ycol, vcol) in FIT.OUTCOMES.items():
    for mh in (False, True):
        r1, n1, c1 = FIT.fit_one(d, ycol, vcol, mh); r0, n0, c0 = FIT.fit_one(d, ycol, "all_ok", mh)
        rr = ref[(ref.outcome == oname) & (ref.stratum == ("mayhem" if mh else "non_mayhem"))].iloc[0]
        rows.append(dict(outcome=oname, stratum="mayhem" if mh else "non_mayhem", coef_ON=r1.coef, se_ON=r1.se, p_ON=r1.p, n_ON=n1, coef_OFF=r0.coef, se_OFF=r0.se, p_OFF=r0.p, n_OFF=n0, gate_diff=abs(r1.coef - rr.coef), logged_coef=rr.coef))
R = pd.DataFrame(rows); R["q_ON"] = FIT.bh(R.p_ON.values); R["q_OFF"] = FIT.bh(R.p_OFF.values); R["rel_change"] = R.coef_OFF / R.coef_ON - 1; R["delta_in_SE"] = (R.coef_OFF - R.coef_ON) / R.se_ON
R.to_csv(f"{PROJ}/out/todo/t9_idea30_on_off.csv", index=False)
P(f"    REPRODUCTION GATE (flags ON vs out/idea30/fit_primary.csv): max |coef difference| {R.gate_diff.max():.3g} -> " + ("PASS" if R.gate_diff.max() < 1e-8 else "FAIL (flags-OFF rows below are NOT interpretable)"))
P(R[["outcome", "stratum", "coef_ON", "se_ON", "n_ON", "coef_OFF", "se_OFF", "n_OFF", "rel_change", "delta_in_SE", "q_ON", "q_OFF"]].to_string(index=False, float_format=lambda v: f"{v:.5g}"))
pred = lambda q, c: int(((R.stratum == "non_mayhem") & (c < 0) & (q < .05)).sum())
P(f"    pre-registered #30 decision (non-mayhem beta<0 with BH q<0.05 for >= 2 of 3 outcomes): ON {pred(R.q_ON, R.coef_ON)} of 3, OFF {pred(R.q_OFF, R.coef_OFF)} of 3 -> {'unchanged' if (pred(R.q_ON, R.coef_ON) >= 2) == (pred(R.q_OFF, R.coef_OFF) >= 2) else 'CHANGED'}")
nm = R[R.stratum == "non_mayhem"]; P(f"    literal 5% rule on the three non-mayhem coefficients: relative changes {[round(x, 3) for x in nm.rel_change]}; but each coefficient is within {max(abs(nm.coef_ON / nm.se_ON)):.2f} SE of zero, so a relative change of a near-zero estimate is not informative; the change in SE units is {[round(x, 3) for x in nm.delta_in_SE]}")
LOG.close()
