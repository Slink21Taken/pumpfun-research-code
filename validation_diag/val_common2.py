#!/usr/bin/env python3
"""
val_common2.py -- helpers for the second validation round (ideas #1,3,4,5,7,8,9,11,12,14,15,16,17,18,24,25,27; 2026-12-08).
Imports val_common unchanged. Adds the pre-declared stayed/drifted rules used by val10..val14 and a collector that writes one CSV row per metric.

RULES (declared before looking at the AUG / OCT numbers; same in every script):
  'share'  : a proportion in [0,1]            -> STAYED if |x - SEP| <= 0.05 (5 percentage points)
  'level'  : a median / mean / rate / count   -> STAYED if |x - SEP| <= 25% of SEP
  'ratio'  : a rare-event rate (small counts) -> STAYED if x / SEP is within [0.5, 2.0]
  'corr'   : a correlation coefficient        -> STAYED if |x - SEP| <= 0.05 and the sign is the same (or both |x| < 0.02)
  'persist': a set found in SEP reappears   -> STAYED if >= 50% of it is found again (bound=0.2 for the signer-group partners, as val07)
  'rho'    : rank correlation across windows -> STAYED if rho >= 0.7
  'null'   : a result that was a NULL         -> STAYED if |x| <= bound given (e.g. |r| < 0.02)
SEP is always the reference (the window the original result came from); AUG / OCT are the comparison windows. A window that was not testable (no data) is
reported as 'n/a', never as stayed.
"""
import sys; sys.path.insert(0, "./validation_diag")
import val_common as V
import pandas as pd, numpy as np, os

ROWS = []


def verdict_for(kind, ref, x, bound=None):
    if x is None or ref is None or x != x or ref != ref: return "n/a"
    if kind == "share": return "stayed" if abs(x - ref) <= 0.05 else ("DRIFTED up" if x > ref else "DRIFTED down")
    if kind == "level": return "stayed" if abs(x - ref) <= 0.25 * abs(ref) else ("DRIFTED up" if x > ref else "DRIFTED down")
    if kind == "ratio":
        if ref == 0: return "stayed" if x == 0 else "DRIFTED up"
        r = x / ref; return "stayed" if 0.5 <= r <= 2.0 else ("DRIFTED up" if r > 2 else "DRIFTED down")
    if kind == "corr":
        if abs(x) < 0.02 and abs(ref) < 0.02: return "stayed"
        return "stayed" if (abs(x - ref) <= 0.05 and np.sign(x) == np.sign(ref)) else ("DRIFTED up" if x > ref else "DRIFTED down")
    if kind == "persist":   # a structure from the SEP reference reappears: STAYED if >= bound (default 0.5) of the reference set is found again
        b = bound if bound is not None else 0.5; return "stayed" if x >= b else "DRIFTED down"
    if kind == "rho":       # rank correlation of a profile across windows: STAYED if >= 0.7
        return "stayed" if x >= 0.7 else "DRIFTED down"
    if kind == "null": return "stayed" if abs(x) <= (bound if bound is not None else 0.02) else "DRIFTED (no longer null)"
    raise ValueError(kind)


def rec(t, idea, metric, vals, kind, orig=None, note="", bound=None, events=None):
    """vals: dict label -> value (SEP is the reference). Prints one line and stores a CSV row. orig = the number logged in research_done.txt (text)."""
    ref = vals.get("SEP"); out = {}
    for lab in V.LABELS:
        if lab == "SEP": continue
        out[lab] = verdict_for(kind, ref if kind != "null" else 0.0, vals.get(lab), bound)
    if events and events.get("SEP") is not None and events["SEP"] < 5:   # reference has < 5 events: no stayed / drifted call is possible
        out = {k: f"underpowered (SEP events={events['SEP']})" for k in out}
    fmt = lambda v: "n/a" if v is None or v != v else ("0" if v == 0 else (f"{v:.2e}" if abs(v) < 1e-3 else (f"{v:.4f}" if abs(v) < 100 else f"{v:,.1f}")))
    t.p(f"  [{idea}] {metric}: " + " | ".join(f"{lab} {fmt(vals.get(lab))}" for lab in V.LABELS) + "   ->  " + ", ".join(f"{k}: {v}" for k, v in out.items())
        + (f"   (logged original: {orig})" if orig else "") + (f"   [{note}]" if note else ""))
    ROWS.append({"idea": idea, "metric": metric, "rule": kind, **{f"val_{l}": vals.get(l) for l in V.LABELS}, **{f"verdict_{k}": v for k, v in out.items()}, "original_logged": orig or "", "note": note, "events": str(events) if events else ""})
    return out


def overall(idea, rows=None):
    """one-line summary verdict for an idea from the stored rows (any DRIFTED -> 'partly drifted')."""
    rs = [r for r in ROWS if r["idea"] == idea]
    v = [x for r in rs for k, x in r.items() if k.startswith("verdict_") and x != "n/a"]
    if not v: return "not testable"
    v = [x for x in v if not x.startswith("underpowered")]
    if not v: return "underpowered"
    d = sum(1 for x in v if x.startswith("DRIFTED")); return f"{len(v) - d}/{len(v)} comparisons stayed" + ("" if d == 0 else f", {d} drifted")


def save(name):
    pd.DataFrame(ROWS).to_csv(f"{V.OUT}/{name}.csv", index=False)
