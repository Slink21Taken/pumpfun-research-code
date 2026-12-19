#!/usr/bin/env python3
"""step3/p4_extract.py -- Round 5 step 3, MULTIPLICITY part 1 (amendment A3): list every p-value and z-score QUOTED in improvements_results.txt PART 1 + PART 2 (lines 'PART 1 --' .. 'PART 3 --') and PART 5 ('PART 5 --' .. 'PART 6 --'),
and in the registry's original text columns (claim, verdict_log_before_todo_run, verdict_log_after_todo_run, verdict_word_cross_window).  PARTs 3 / 4 / 4b / 6 are verbatim program outputs and are excluded.
Pattern: a standalone 'p' or 'z' followed by an operator (=, ~, <, <=) or a space, then a number (so 'p95', 'p01', addresses and 'q = ...' do not match; q-values are already adjusted and excluded).
Value -> p: 'p = x' / 'p ~ x' -> x ('p ~ 0' -> 1e-300); 'p < x', 'p <= x' -> x (the bound); 'z x' -> two-sided normal p of |x| (for a quoted range the FIRST number, i.e. the reported minimum |z|).
Item = the [C/S/T/H/X n] tag of the PART-2 entry the line belongs to; elsewhere the first such tag on the line (or the registry id / 'PART1 line k' / 'PART5 line k'); identical (item, quoted value) pairs are counted ONCE.
Output (written and hashed BEFORE any adjustment): out/step3/p4_pvalues.csv, p4_extract.txt."""
import re, sys
import numpy as np, pandas as pd
from math import erfc, sqrt
sys.path.insert(0, "./step3"); import common as C
L = open(f"{C.PROJ}/improvements_results.txt").read().split("\n")
def at(prefix): return next(i for i, l in enumerate(L) if l.startswith(prefix))
segs = [("PART1-2", at("PART 1 --"), at("PART 3 --")), ("PART5", at("PART 5 --"), at("PART 6 --"))]
PAT = re.compile(r"(?<![A-Za-z0-9_.\-])([pz])(\s*(?:<=|=|~|<)\s*|\s+)(-?\d+(?:\.\d+)?(?:e-?\d+)?)")
TAG = re.compile(r"\[?\b([CSTHX]\d{1,2})\b\]?")
rows = []
def add(src, item, quoted, kind, val, ctx):
    p = max(1e-300, val if kind == "p" else erfc(abs(val) / sqrt(2)))   # p ~ 0 and huge |z| floored at 1e-300
    rows.append({"source": src, "item": item, "quoted": quoted.strip().replace("\n", " "), "kind": kind, "value": val, "p": p, "context": ctx.strip()[:220]})
for name, a, b in segs:   # match on the segment joined across line breaks (a quoted value may be split over two lines); item = the PART-2 entry tag at or before the match, else the nearest tag before it on its line
    starts = []; buf = []; pos = 0
    for k in range(a, b): starts.append(pos); buf.append(L[k]); pos += len(L[k]) + 1
    text = " ".join(buf); entry = []
    for k in range(a, b):
        m = re.match(r"^\[([CSTHX]\d{1,2})\]", L[k])
        entry.append(m.group(1) if m else (None if re.match(r"^PRIORITIZED ACTION LIST|^HONEST|^={5}|^PART ", L[k]) else (entry[-1] if entry else None)))
    for h in PAT.finditer(text):
        li = int(np.searchsorted(starts, h.start(), side="right")) - 1; line = L[a + li]
        before = TAG.findall(line[:max(0, h.start() - starts[li])]); item = entry[li] or (before[-1] if before else (TAG.findall(line)[0] if TAG.findall(line) else f"{name} line {a + li + 1}"))
        add(f"improvements_results.txt {name} line {a + li + 1}", item, h.group(0), h.group(1).lower(), float(h.group(3)), text[max(0, h.start() - 150):h.end() + 60])
R = pd.read_csv(f"{C.PROJ}/reports/claims_registry.csv", dtype=str, keep_default_na=False)
for r in R.itertuples():
    ctag = TAG.findall(r.claim)
    for col in ("claim", "verdict_log_before_todo_run", "verdict_log_after_todo_run", "verdict_word_cross_window"):
        t = getattr(r, col)
        for h in PAT.finditer(t):
            before = TAG.findall(t[:h.start()]); item = before[-1] if before else (ctag[0] if ctag else r.id)
            add(f"registry {r.id}.{col}", item, h.group(0), h.group(1).lower(), float(h.group(3)), t[max(0, h.start() - 150):h.end() + 60])
D = pd.DataFrame(rows); n0 = len(D)
D["key"] = D.item + "|" + D.kind + "|" + D.value.map(lambda v: f"{v:.6g}")
U = D.drop_duplicates("key", keep="first").reset_index(drop=True)
U.to_csv(f"{C.OUT}/p4_pvalues.csv", index=False)
with open(f"{C.OUT}/p4_extract.txt", "w") as f:
    s = f"# p4_extract: {n0} matches, {len(U)} distinct (item, value) tests; p from p-values {int((U.kind == 'p').sum())}, from z-scores {int((U.kind == 'z').sum())}\n"
    with pd.option_context("display.width", 250, "display.max_colwidth", 90, "display.max_rows", 500): s += U[["item", "source", "quoted", "p", "context"]].to_string(index=False)
    f.write(s + "\n"); print(s)
