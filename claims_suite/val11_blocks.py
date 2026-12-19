#!/usr/bin/env python3
"""val11_blocks.py -- SW1 (extended_validation.txt 19.1): runs the ORIGINAL validation_diag/val11_swap_graduation.py on SEP + the 5-day blocks.
 --gate : original slices and labels SEP / AUG / OCT, script text unmodified (gate G1); output out/swap_suite/val11_gate/
 default: labels SEP + --blocks (default all); ONE line of the script text is replaced (SL := the label windows); output out/swap_suite/val11_blocks/
The OCT cross-check at the end of the script keeps its own OCT window (it reads the earlier remote scan)."""
import sys, os, argparse
PROJ = "."; sys.path[:0] = [f"{PROJ}/claims_suite", f"{PROJ}/validation_diag"]
import swap_lib as L, val_common as V
ap = argparse.ArgumentParser(); ap.add_argument("--gate", action="store_true"); ap.add_argument("--blocks", default="all"); a = ap.parse_args()
src = open(f"{PROJ}/validation_diag/val11_swap_graduation.py").read(); orig = dict(V.WINDOWS)
import imp_common as C
V.connect = lambda mem="4GB", threads=3: C.connect("4GB", 3)
if a.gate: V.OUT = f"{L.OUT}/val11_gate"
else:
    labs = ["SEP"] + (L.BLOCKS if a.blocks == "all" else a.blocks.split(",")); V.LABELS = tuple(labs); V.WINDOWS = {**{l: L.WIN[l] for l in labs}, "OCT": orig["OCT"]}; V.OUT = f"{L.OUT}/val11_blocks"
    V.tfiles = lambda table, label: L.files(table, *V.WINDOWS[label])
    line = [l for l in src.split("\n") if l.startswith("SL = {")]; assert len(line) == 1; src = src.replace(line[0], "SL = {l: tuple(V.WINDOWS[l]) for l in V.LABELS}")
os.makedirs(V.OUT, exist_ok=True); exec(compile(src, "val11_swap_graduation.py", "exec"), {"__name__": "__main__"})
