#!/usr/bin/env python3
"""analyze_blocks.py -- Round 5, Part 2 analysis (extended_validation.txt section 11, amendment A2).
Collects the outputs of the ORIGINAL validation scripts run on the 12 five-day blocks by claims_suite/run_blocks.py:
  (1) rec-based, all labels in one run:  out/suite/blocks/<script>/<script>.csv                 (val10)           columns idea, metric, rule, val_SEP, val_Bnn, verdict_Bnn
  (2) rec-based, pair mode X,X:           out/suite/blocks_pair/<script>/<X>_<X>/<script>.csv   (val13, val14)   the OCT column holds block X
  (3) val01 pair mode X,Y:                out/suite/blocks_pair/val01_base_rates/<X>_<Y>/...csv                  (verdict columns = the script's own val_common.judge, 25% relative)
  (4) legacy long-format CSVs (val02, val04, val05, val06, val07, val08) judged here with the UNCHANGED val_common2.verdict_for rules (kind per metric, written in LEGACY below, fixed before the block values were read).
A block is VALID for a script iff every table it reads covers >= 90% of the block (hole manifest; txmeta file ranges); masked blocks are never counted.
Labels (A2): UNDERPOWERED if < 3 valid blocks; STAYED-CONTINUOUS iff no valid block is DRIFTED; DRIFTED with BREAK = first valid block that leaves the band and never returns; INTERMITTENT if it leaves and returns;
HOLDOUT label on B08..B12 (>= 2 valid blocks), and the B08 verdict alone (the only block no earlier test used).
Outputs: out/suite/block_series.csv, metric_labels.csv, idea_labels.csv, blocks_report.txt."""
import glob, json, os, re, sys
import numpy as np, pandas as pd
PROJ = "."; OUT = os.environ.get("SUITE_OUT", f"{PROJ}/out/suite"); sys.path.insert(0, f"{PROJ}/validation_diag")   # SUITE_OUT: 2026-12-09, masked reruns; unset = unchanged
import val_common2 as V2
STARTS = ["2026-08-09", "2026-08-14", "2026-08-19", "2026-08-24", "2026-08-29", "2026-09-03", "2026-09-08", "2026-09-13", "2026-09-18", "2026-09-23", "2026-09-28", "2026-10-03", "2026-10-08"]
BL = {f"B{i+1:02d}": (pd.Timestamp(STARTS[i], tz="UTC"), pd.Timestamp(STARTS[i + 1], tz="UTC")) for i in range(12)}; BLOCKS = list(BL); HOLD = BLOCKS[7:]
NEEDS = {"val10_timing_grad_nonswap": ["create", "trade", "graduate"], "val13_priority_fee": ["txmeta", "trade", "create", "graduate"], "val14_fingerprints": ["txmeta", "create", "trade", "graduate"], "val01_base_rates": ["create", "trade", "graduate"],
         "val02_winrate_edge": ["trade", "create"], "val04_concentration_agent": ["trade", "create"], "val05_simpson_strata": ["trade", "create", "graduate"], "val06_operator_decay_and_fees": ["create", "trade", "graduate"],
         "val07_pair_persistence": ["trade"], "val08_mayhem_seed_cranks": ["create", "graduate"]}
# legacy long-format extractions: (claim label, script, csv, filter dict, value spec, rule kind, bound)
LEGACY = [
    ("A-02 fees on top: share of fee-charging rows with |rho-1| < 0.001", "val06_operator_decay_and_fees", "val06_fees.csv", {}, "share_rho_1", "share", None),
    ("A-03 normal launches: excess top-1 concentration vs exchangeable null", "val04_concentration_agent", "val04_concentration_agent.csv", {"group": "normal"}, "excess", "null", 0.02),
    ("A-03 mayhem without agent: excess top-1 concentration", "val04_concentration_agent", "val04_concentration_agent.csv", {"group": "mayhem_no_agent"}, "excess", "null", 0.02),
    ("A-03 mayhem launches: excess top-1 concentration (agent)", "val04_concentration_agent", "val04_concentration_agent.csv", {"group": "mayhem"}, "excess", "level", None),
    ("A-06 #30 shape, non-mayhem: graduation within 6 h, creator launches 1-5", "val06_operator_decay_and_fees", "val06_operator_decay.csv", {"is_may": False, "bucket": "1-5"}, "grad6", "level", None),
    ("A-06 #30 shape, non-mayhem: graduation within 6 h, creator launches 6-20", "val06_operator_decay_and_fees", "val06_operator_decay.csv", {"is_may": False, "bucket": "6-20"}, "grad6", "level", None),
    ("A-06 #30 shape, non-mayhem: graduation within 6 h, creator launches >100", "val06_operator_decay_and_fees", "val06_operator_decay.csv", {"is_may": False, "bucket": ">100"}, "grad6", "level", None),
    ("A-04 mayhem graduates with a NORMAL (80-90) seed (share of mayhem graduates)", "val08_mayhem_seed_cranks", "val08_seed_classes.csv", {}, "mayhem_normal_seed_share", "null", 0.01),
    ("A-05 top-2 cranks' share of mayhem graduations", "val08_mayhem_seed_cranks", "val08_cranks.csv", {}, "top2_crank_share", "share", None),
]
man = pd.read_csv(f"{PROJ}/out/improvements/coverage_manifest.csv", parse_dates=["tmin", "tmax"])
def intervals(table):
    if table == "txmeta": return sorted((pd.Timestamp(a), pd.Timestamp(b)) for a, b in json.load(open(f"{OUT}/txmeta_ranges.json")).values())
    return sorted(zip(man[man.table == table].tmin, man[man.table == table].tmax))
def coverage(table, b):
    t0, t1 = BL[b]; cur = None; tot = pd.Timedelta(0)
    for a, c in intervals(table):
        a, c = max(a, t0), min(c, t1)
        if c <= a: continue
        if cur is None: cur = [a, c]
        elif a <= cur[1]: cur[1] = max(cur[1], c)
        else: tot += cur[1] - cur[0]; cur = [a, c]
    if cur: tot += cur[1] - cur[0]
    return tot / (t1 - t0)
COV = {t: {b: coverage(t, b) for b in BLOCKS} for t in ("create", "trade", "graduate", "txmeta")}
NEEDS_METRIC = {("val05_simpson_strata", "2"): ["trade", "create", "graduate", "txmeta"]}   # D52 (2026-12-09): idea2 uses txmeta compute-unit prices; val14 also reads graduate
def valid(script, b, idea=None): return all(COV[t][b] >= 0.90 for t in NEEDS_METRIC.get((script, str(idea)), NEEDS[script]))
NOV = ("n/a", "MASKED", "underpowered", "nan", "first read")   # verdicts that are not a test result ("first read" = the original script has no rule for this metric: descriptive only)
def label(blocks, verd):
    if any(str(verd.get(b, "")).startswith("first read") for b in blocks): return "NO-RULE (descriptive)", ""
    v = [(b, verd[b]) for b in blocks if b in verd and not str(verd[b]).startswith(NOV)]
    if len(v) < 3: return "UNDERPOWERED", ""
    out = [b for b, x in v if str(x).startswith("DRIFTED")]
    if not out: return "STAYED-CONTINUOUS", ""
    seq = [str(x).startswith("DRIFTED") for _, x in v]
    for i in range(len(seq)):
        if seq[i] and all(seq[i:]): return "DRIFTED", v[i][0]
    return "INTERMITTENT", ",".join(out)
recs = []   # one dict per metric: script, idea, metric, rule, sep_ref, vals{b}, verd{b}
def add(script, idea, metric, rule, sep, vals, verd):
    recs.append({"script": script, "idea": idea, "metric": metric, "rule": rule, "sep_ref": sep, "vals": vals, "verd": {b: (verd.get(b, "n/a") if valid(script, b, idea) and b in vals else ("MASKED" if b in vals else "n/a")) for b in BLOCKS}, "vals_all": vals})
# (1) val10
f = f"{OUT}/blocks/val10_timing_grad_nonswap/val10_timing_grad_nonswap.csv"
if os.path.exists(f):
    d = pd.read_csv(f)
    for _, r in d.iterrows():
        bl = [c[4:] for c in d.columns if c.startswith("val_B")]; add("val10_timing_grad_nonswap", str(r.idea), r.metric, r.rule, r.val_SEP, {b: r[f"val_{b}"] for b in bl}, {b: r[f"verdict_{b}"] for b in bl})
# (2) val13 / val14 per block (OCT column = block X)
for script in ("val13_priority_fee", "val14_fingerprints"):
    per = {}
    for f in sorted(glob.glob(f"{OUT}/blocks_pair/{script}/B*_B*/{script}.csv")):
        b = os.path.basename(os.path.dirname(f)).split("_")[0]; per[b] = pd.read_csv(f)
    if not per: continue
    base = next(iter(per.values()))
    for i, r in base.iterrows():
        vals, verd = {}, {}
        for b, d in per.items():
            m = d[(d.idea.astype(str) == str(r.idea)) & (d.metric == r.metric)]
            if len(m): vals[b] = m.iloc[0]["val_OCT"]; verd[b] = m.iloc[0]["verdict_OCT"]
        add(script, str(r.idea), r.metric, r.rule, r.val_SEP, vals, verd)
# (3) val01 pair mode (script's own judge)
vv, vd, ref = {}, {}, {}
for f in sorted(glob.glob(f"{OUT}/blocks_pair/val01_base_rates/B*_B*/val01_base_rates.csv")):
    x, y = os.path.basename(os.path.dirname(f)).split("_"); d = pd.read_csv(f)
    for _, r in d.iterrows():
        ref[r.metric] = r.SEP; vv.setdefault(r.metric, {}).update({x: r.AUG, y: r.OCT}); vd.setdefault(r.metric, {}).update({x: r.AUG_vs_SEP, y: r.OCT_vs_SEP})
for m in vv: add("val01_base_rates", "base rates", m, "judge 25% rel.", ref[m], vv[m], vd[m])
# (4) legacy long-format
def legacy_values(csv, flt, spec, script):
    d = pd.read_csv(csv)
    for k, v in flt.items(): d = d[d[k] == v]
    if spec == "mayhem_normal_seed_share":
        g = pd.read_csv(csv); g = g[g.is_may == True]; out = {}
        for w, x in g.groupby("window"): out[w] = x[x.cls.str.startswith("NORMAL")].n.sum() / max(x.n.sum(), 1)
        return out
    if spec == "top2_crank_share":
        g = pd.read_csv(csv); g = g[g.is_may == True]; out = {}
        for w, x in g.groupby("window"): out[w] = x.sort_values("n", ascending=False).head(2).share.sum()
        return out
    return {r.window: r[spec] for _, r in d.iterrows()}
for claim, script, csv, flt, spec, kind, bound in LEGACY:
    p = f"{OUT}/blocks/{script}/{csv}"
    if not os.path.exists(p): continue
    vals = legacy_values(p, flt, spec, script); sep = vals.get("SEP"); bl = [b for b in BLOCKS if b in vals]
    add(script, claim.split(" ")[0], claim, kind, sep, {b: vals[b] for b in bl}, {b: V2.verdict_for(kind, 0.0 if kind == "null" else sep, vals[b], bound) for b in bl})
# (5) pair-mode legacy extractors (val07 groups per day; val02 win-rate sums) and val05 pattern rules -- the rules are the ORIGINAL scripts' pre-declared rules, written here before the block values were read
def pair_series(script, csv, fn):
    out = {}
    for f in sorted(glob.glob(f"{OUT}/blocks_pair/{script}/B*_B*/{csv}")):
        x, y = os.path.basename(os.path.dirname(f)).split("_"); d = pd.read_csv(f)
        v = fn(d)
        out[x] = v["AUG"]; out[y] = v["OCT"]
        out.setdefault("SEP", v["SEP"])
    return out
g = pair_series("val07_pair_persistence", "val07_groups.csv", lambda d: {r.window: r.groups_per_day for r in d.itertuples()})
if g:
    sep = g.pop("SEP"); add("val07_pair_persistence", "A-08", "A-08 exact mint-set wallet groups per day (#6)", "level", sep, g, {b: V2.verdict_for("level", sep, v, None) for b, v in g.items()})
for col, nm in (("sum_pre", "A-09 win-rate sum before the trade (all traders): |sum-1| <= 0.02 (val02 rule)"), ("sum_post", "A-09 win-rate sum after the trade (all traders): within 0.02 of SEP (val02 rule)")):
    g = pair_series("val02_winrate_edge", "val02_winrate_edge.csv", lambda d, col=col: {r.window: getattr(r, col) for r in d[d.scope == "all traders"].itertuples()})
    if g:
        sep = g.pop("SEP"); ref = 1.0 if col == "sum_pre" else sep
        add("val02_winrate_edge", "A-09", nm, "abs 0.02", sep, g, {b: ("stayed" if abs(v - ref) <= 0.02 else "DRIFTED") for b, v in g.items()})
f10 = f"{OUT}/blocks/val05_simpson_strata/val05_idea10.csv"; f2 = f"{OUT}/blocks/val05_simpson_strata/val05_idea2.csv"
if os.path.exists(f10):
    d = pd.read_csv(f10); vals, verd = {}, {}
    for w, x in d.groupby("window"):
        pool = x[x.stratum == "pooled"].AUC.iloc[0]; non = x[x.stratum == "non-mayhem"].AUC.iloc[0]; vals[w] = non; verd[w] = "stayed" if (pool > 0.5 and non < 0.5) else "DRIFTED"
    sep = vals.pop("SEP"); verd.pop("SEP"); add("val05_simpson_strata", "10", "#10 distinct-slot AUC, non-mayhem (rule: pooled AUC > 0.5 AND non-mayhem AUC < 0.5)", "pattern", sep, vals, verd)
if os.path.exists(f2):
    d = pd.read_csv(f2); vals, verd = {}, {}
    for w, x in d.groupby("window"):
        ok = True; nm = []
        for rk, y in x.groupby("rank"):
            pool = y[y.stratum == "pooled"].AUC.iloc[0]; non = y[y.stratum == "non-mayhem"].AUC.iloc[0]; nm.append(non); ok &= bool(non >= 0.53 and abs(pool - 0.5) <= 0.03)
        vals[w] = float(np.mean(nm)); verd[w] = "stayed" if ok else "DRIFTED"
    sep = vals.pop("SEP"); verd.pop("SEP"); add("val05_simpson_strata", "2", "idea2 AUC rank 2-5, non-mayhem mean (rule: non-mayhem >= 0.53 AND pooled within 0.03 of 0.5, every rank)", "pattern", sep, vals, verd)
LOG = open(f"{OUT}/blocks_report.txt", "w")
def P(*a):
    s = " ".join(str(x) for x in a); print(s, flush=True); LOG.write(s + "\n"); LOG.flush()
P("# analyze_blocks: coverage of each table per 5-day block (fraction):"); P(pd.DataFrame(COV).T.round(3).to_string())
rows, labs = [], []
for r in recs:
    for b in BLOCKS:
        if b in r["vals_all"]: rows.append({"script": r["script"], "idea": r["idea"], "metric": r["metric"], "rule": r["rule"], "block": b, "value": r["vals_all"][b], "verdict": r["verd"][b], "sep_ref": r["sep_ref"]})
    lab, brk = label(BLOCKS, r["verd"]); labH, _ = label(HOLD, {b: r["verd"][b] for b in HOLD})
    vH = [b for b in HOLD if not str(r["verd"][b]).startswith(NOV)]
    if len(vH) < 2: labH = "UNDERPOWERED"
    vv = [(b, str(r["verd"][b]).startswith("DRIFTED")) for b in BLOCKS if not str(r["verd"][b]).startswith(NOV)]
    outb = [b for b, d in vv if d]
    # post-hoc DESCRIPTIVE refinement (not in the frozen A2 labels; declared in the report): where the out-of-band blocks lie relative to the SEP reference (B06/B07 = SEP-aligned, 09-03..09-13)
    if lab == "INTERMITTENT": ref_ = "early-only (out of band only before 09-03; in band from the SEP window on)" if all(b <= "B06" for b in outb) else ("late-intermittent (in band through B07, out of band later but not permanently)" if all(b >= "B08" for b in outb) else "mixed")
    elif lab == "DRIFTED": ref_ = "break " + brk + (" (first block after the SEP reference window: coincides with the 09-12 fee/regime change)" if brk == "B08" else "")
    else: ref_ = ""
    kind_ = "persistence-vs-SEP (decays with distance by construction; not a stability claim)" if re.search(r"SEP (top|candidate|signer|single)|SEP vs|again|SEP\)|overlap of the top-10|ever active|train", r["metric"]) else "level/share/relationship"
    labs.append({"script": r["script"], "idea": r["idea"], "metric": r["metric"], "rule": r["rule"], "sep_ref": r["sep_ref"], "label": lab, "break_or_out_blocks": brk, "holdout_label": labH, "B08_verdict": r["verd"]["B08"], "refinement": ref_, "metric_kind": kind_,
                 "n_valid": sum(not str(r["verd"][b]).startswith(NOV) for b in BLOCKS)})
S = pd.DataFrame(rows); S.to_csv(f"{OUT}/block_series.csv", index=False); L = pd.DataFrame(labs); L.to_csv(f"{OUT}/metric_labels.csv", index=False)
g = L.groupby(["script", "idea"]).agg(metrics=("metric", "count"), stayed=("label", lambda x: (x == "STAYED-CONTINUOUS").sum()), drifted=("label", lambda x: x.isin(["DRIFTED", "INTERMITTENT"]).sum()), underpowered=("label", lambda x: (x == "UNDERPOWERED").sum()),
                                      hold_stayed=("holdout_label", lambda x: (x == "STAYED-CONTINUOUS").sum()), hold_drifted=("holdout_label", lambda x: x.isin(["DRIFTED", "INTERMITTENT"]).sum())).reset_index()
g["idea_label"] = np.where(g.drifted == 0, "ALL STAYED", np.where(g.drifted * 2 > g.metrics, "MOSTLY DRIFTED", "PARTLY DRIFTED")); g.to_csv(f"{OUT}/idea_labels.csv", index=False)
P(f"\n{len(L)} metrics from {L.script.nunique()} scripts.  IDEA-LEVEL (metrics: stayed-continuous / drifted+intermittent / underpowered; holdout stayed / drifted):"); P(g.to_string(index=False))
P("\nMETRIC LABELS:"); P(L[["script", "idea", "metric", "rule", "sep_ref", "label", "break_or_out_blocks", "holdout_label", "B08_verdict"]].to_string(index=False, max_colwidth=60, float_format=lambda x: f"{x:.4g}"))
LOG.close()
