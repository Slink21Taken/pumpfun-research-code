#!/usr/bin/env python3
"""step4_labels.py -- Round 5, section 15 step 4: turn the step-4 runs into per-claim updates (declared 2026-12-09 07:28 UTC, extended_validation.txt section 12).
  (c) val12 on B08..B12 (out/suite/blocks_val12/<B>/val12_cross_launchpad.csv; the script's own verdict_OCT = the block vs SEP): REPRODUCTION GATE first -- every block run's val_SEP must equal the original run's val_SEP
      (out/validation/val12_cross_launchpad.csv) to 1e-9 relative; then per metric the A2 label over the 5 holdout blocks (>= 3 valid; STAYED-CONTINUOUS / DRIFTED with break / INTERMITTENT); per claim the worst label.
      Map: XWIN_G-07 <- all '24 ...' metrics; XWIN_G-08 <- all '27 ...'; NEW-05 <- '27 rarity-filtered (<= 1x'; NEW-06 <- '27 excess ... (<= 1x)' and '(<= 3x)'; NEW-07 <- '24 enrichment of creators vs all pump traders among Meteora';
      NEW-08 <- both '25 ...' counts (premise: must stay 0); XWIN_G-05 gains the two '25 ...' counts (its val12 part).  Labels are HOLDOUT-ONLY (no program table before 09-08 12:10).
  (b) P1 on B08 (out/suite/p1_b08/pred1_B08_result.json): NEW-01 gets the B08 window verdict and the PREREG overall verdict re-stated over NEW1 + OCT2 + B08.
  (d) 12-h panel (out/suite_panel12/panel12_breaks.csv): break_date_12h for the claims of the 7 panel metrics (manifest validity = primary; the c1g-mask sensitivity is printed next to it).
Output: out/suite/claim_labels_step4.csv, out/suite/step4_labels.txt."""
import glob, json, os
import numpy as np, pandas as pd
PROJ = "."; OUT = f"{PROJ}/out/suite"
LOG = open(f"{OUT}/step4_labels.txt", "w")
def P(*a):
    s = " ".join(str(x) for x in a); print(s, flush=True); LOG.write(s + "\n")
upd = {}
# ---------------- (c) val12
orig = pd.read_csv(f"{PROJ}/out/validation/val12_cross_launchpad.csv"); BL = ["B08", "B09", "B10", "B11", "B12"]; per = {}
for b in BL:
    f = f"{OUT}/blocks_val12/{b}/val12_cross_launchpad.csv"
    if os.path.exists(f): per[b] = pd.read_csv(f)
P(f"# step4_labels {pd.Timestamp.now(tz='UTC'):%Y-%m-%d %H:%M:%S} UTC\n(c) val12 block outputs found: {sorted(per)}")
gate_ok = True
for b, d in per.items():
    m = d.merge(orig[["idea", "metric", "val_SEP"]], on=["idea", "metric"], suffixes=("", "_orig"), how="outer", indicator=True)
    bad = m[(m._merge != "both") | ~np.isclose(m.val_SEP.astype(float), m.val_SEP_orig.astype(float), rtol=1e-9, atol=0, equal_nan=True)]
    P(f"  GATE {b}: SEP values vs original run: {len(m) - len(bad)} of {len(m)} equal" + ("" if bad.empty else f"  -- MISMATCH: {bad[['metric', 'val_SEP', 'val_SEP_orig']].values.tolist()}"))
    gate_ok &= bad.empty
P(f"  GATE overall: {'PASS' if gate_ok else 'FAIL (val12 block labels not used)'}")
def a2(verd):
    v = [(b, verd[b]) for b in BL if b in verd and not str(verd[b]).startswith(("n/a", "underpowered", "nan", "UNDERPOWERED"))]
    if len(v) < 3: return "UNDERPOWERED", ""
    out = [b for b, x in v if str(x).startswith("DRIFTED")]
    if not out: return "STAYED-CONTINUOUS", ""
    seq = [str(x).startswith("DRIFTED") for _, x in v]
    for i in range(len(seq)):
        if seq[i] and all(seq[i:]): return "DRIFTED", v[i][0]
    return "INTERMITTENT", ",".join(out)
L12 = []
if per and gate_ok:
    base = next(iter(per.values()))
    for r in base.itertuples():
        vals = {b: per[b][per[b].metric == r.metric].iloc[0].val_OCT for b in per}; verd = {b: per[b][per[b].metric == r.metric].iloc[0].verdict_OCT for b in per}
        lab, brk = a2(verd); L12.append({"idea": r.idea, "metric": r.metric, "rule": r.rule, "sep": r.val_SEP, **{f"val_{b}": vals.get(b) for b in BL}, **{f"verdict_{b}": verd.get(b) for b in BL}, "label": lab, "break": brk})
    L12 = pd.DataFrame(L12); L12.to_csv(f"{OUT}/val12_block_labels.csv", index=False)
    with pd.option_context("display.width", 260, "display.max_colwidth", 70): P(L12[["metric", "sep"] + [f"val_{b}" for b in BL] + ["label", "break"]].to_string(index=False, float_format=lambda x: f"{x:.4g}"))
    ORDER = {"DRIFTED": 3, "INTERMITTENT": 2, "UNDERPOWERED": 1, "STAYED-CONTINUOUS": 0}
    def sel(idea, prefix=""): return L12[(L12.idea.astype(str) == idea) & L12.metric.str.startswith(prefix)]   # val12 keeps the idea number in its own column (D60)
    M = {"XWIN_G-07": sel("24"), "XWIN_G-08": sel("27"), "NEW-05": sel("27", "rarity-filtered (<= 1x"), "NEW-06": sel("27", "excess over the time-shifted null"), "NEW-07": sel("24", "enrichment of creators vs all pump traders among Meteora"),
         "NEW-08": sel("25")}
    for k, g in M.items(): assert len(g) >= 1, k
    for cid, g in M.items():
        lab = max(g.label, key=lambda l: ORDER.get(l, -1)); br = "; ".join(f"{m[:55]}:{b}" for m, b, l in zip(g.metric, g["break"], g.label) if l == "DRIFTED" and b)
        upd[cid] = {"suite_label": lab, "n_metrics": len(g), "n_stayed": int((g.label == "STAYED-CONTINUOUS").sum()), "n_intermittent": int((g.label == "INTERMITTENT").sum()), "n_drifted": int((g.label == "DRIFTED").sum()),
                    "break_blocks": br, "holdout_label": lab, "B08_label": "DRIFTED" if any(str(v).startswith("DRIFTED") for v in g.verdict_B08) else ("STAYED" if all(str(v) == "stayed" for v in g.verdict_B08) else "n/a"),
                    "suite_scripts": "val12_cross_launchpad (holdout blocks B08-B12 only)", "suite_note": "step 4: val12 on B08-B12 (program table downloaded 2026-12-08); HOLDOUT-ONLY label, no discovery blocks (no program table before 09-08 12:10)"}
    g25 = sel("25"); upd["XWIN_G-05_val12"] = {"suite_note_add": f"val12 #25 premise counts on B08-B12: {', '.join(f'{b} {int(g25[f'val_{b}'].max())}' for b in BL if f'val_{b}' in g25)} (max of the two counts per block)"}
# ---------------- (b) P1 on B08
pj = f"{OUT}/p1_b08/pred1_B08_result.json"
if os.path.exists(pj):
    r = json.load(open(pj)); P(f"\n(b) P1 B08 result: {json.dumps(r)}")
    prev = {w: json.load(open(f"{PROJ}/out/todo/pred1_{w}_result.json")) for w in ("NEW1", "OCT2")}; allw = {**prev, "B08": r}
    test = {w: x for w, x in allw.items() if x.get("testable")}
    if not test: overall = "UNTESTABLE"
    elif all(x.get("e1_pass") and x.get("placebo_ok", True) for x in test.values()):
        overall = "CONFIRMED" if all(x.get("e2_pass") for x in test.values()) else "PARTLY CONFIRMED (win rate)"
    else: overall = "NOT CONFIRMED"
    P(f"   PREREG overall verdict over {sorted(test)}: {overall}  (2026-12-08 over NEW1 + OCT2: CONFIRMED)")
    upd["NEW-01"] = {"suite_label": f"P1 B08: {r.get('window_verdict')}; overall with B08: {overall}", "B08_label": r.get("window_verdict"), "suite_scripts": "pred1_run.py (unmodified) on B08",
                     "suite_note": f"E1 adj gap {r.get('e1_adj', float('nan')):+.4f} [{r.get('e1_lo', float('nan')):+.4f}, {r.get('e1_hi', float('nan')):+.4f}]; E2 diff {r.get('e2_diff', float('nan')):+.4f} [{r.get('e2_lo', float('nan')):+.4f}, {r.get('e2_hi', float('nan')):+.4f}]; placebo within {r.get('placebo_n_within')}/5"}
else: P("\n(b) P1 B08: result file missing (NOT RUN or failed)")
# ---------------- (d) 12-h panel
pb = f"{PROJ}/out/suite_panel12/panel12_breaks.csv"
if os.path.exists(pb):
    B = pd.read_csv(pb, parse_dates=["break_at"]) if "break_at" in pd.read_csv(pb, nrows=0).columns else pd.read_csv(pb)
    P("\n(d) 12-h panel breaks:"); P(B.to_string(index=False, max_colwidth=40))
    for cl in B.claim.unique():
        for cid in [c.strip() for c in cl.split("/")]:
            g = B[(B.claim == cl)]; pm = g[g.validity == "valid"]; ps = g[g.validity == "valid_sens"]
            def txt(x): return "; ".join((f"{r.metric[:40]}: BREAK {pd.Timestamp(r.break_at):%Y-%m-%d %H:%M} (shift {r.shift:+.4g}, p {r.p_circular:.4f}, {r.hours_from_event:+.0f} h from {r.nearest_event})" if r.FLAG == True
                                         else f"{r.metric[:40]}: {r.status}") for r in x.itertuples())
            upd.setdefault(cid, {})["break_date_12h"] = txt(pm); upd[cid]["break_date_12h_masked_sens"] = txt(ps)
else: P("\n(d) panel breaks file missing")
U = pd.DataFrame([{"id": k, **v} for k, v in upd.items()]); U.to_csv(f"{OUT}/claim_labels_step4.csv", index=False)
P(f"\nclaim updates written: {len(U)} rows -> out/suite/claim_labels_step4.csv"); LOG.close()
