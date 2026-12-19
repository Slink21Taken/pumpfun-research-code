#!/usr/bin/env python3
"""p1_b08.py -- Round 5, section 15 step 4: replication of the pre-registered prediction P1 (persistent wallets) on block B08, the only holdout block no earlier test used.
Runs the UNMODIFIED todo_diag/pred1_run.run() with one extra window  B08 = 2026-09-13 00:00 -> 2026-09-17 22:00 UTC  (same length and end margin as NEW1 = 09-21 00:00 -> 09-25 22:00).
The frozen inputs (500-wallet list, control draws, placebo groups) are COPIED into out/suite/p1_b08/ after their sha256 are checked against PREREG_todo_20261208.md; the scoring code is the file pred1_run.py
(the reproduction gate of 2026-12-08 is not re-run: its AUG cache lived in a deleted scratchpad; the scoring function is byte-identical, sha256 printed).  The PREREG decision rules apply unchanged:
E1 PASS iff adjusted gap >= +0.02 and CI lower bound > 0; E2 PASS iff diff > 0, CI lower bound > 0 and > 0 for all 5 control draws; TESTABLE iff >= 150 listed wallets active and >= 3,000 scored trades; placebo >= 4 of 5 within +-0.02.
B08 window verdict is reported alone; the PREREG overall verdict (CONFIRMED in NEW1 and OCT2) is re-stated with B08 added (CONFIRMED stays only if B08 passes both endpoints).
Resources: pred1_run.connect() = DuckDB 5 GB / 4 threads (as on 2026-12-08), under nice.  Output: out/suite/p1_b08/pred1_B08.txt, pred1_B08_result.json, *_e1/e2/placebo/horizon.csv."""
import sys, os, shutil, hashlib
sys.path.insert(0, "./todo_diag")
import pred1_run as P
SRC = "./out/todo"; DST = "./out/suite/p1_b08"; os.makedirs(DST, exist_ok=True)
EXP = {"pred1_frozen_list.csv": "49b87367c9c33ae13410292a149f28cb2a0ca759e6f1524251cd182fbf71d7e6", "pred1_control_draws.csv": "750338bfc0b134107518f286084454c160c77ad88cf9550def9444a34661c7e0",
       "pred1_placebo_groups.csv": "135627b95c378ec9eb2d7c43fd18a76eac99c6aced113c870d3b2f8e6555b56e"}
for f, h in EXP.items():
    got = hashlib.sha256(open(f"{SRC}/{f}", "rb").read()).hexdigest(); assert got == h, (f, got); shutil.copy(f"{SRC}/{f}", f"{DST}/{f}")
    assert hashlib.sha256(open(f"{DST}/{f}", "rb").read()).hexdigest() == h
print("frozen inputs verified (sha256 match PREREG) and copied; pred1_run.py sha256", hashlib.sha256(open("./todo_diag/pred1_run.py", "rb").read()).hexdigest(), flush=True)
P.OUT = DST; P.CACHE = "./out/cache/pred1_cache"; os.makedirs(P.CACHE, exist_ok=True)
P.WINDOWS["B08"] = ("2026-09-13 00:00:00+00", "2026-09-17 22:00:00+00")
P.run("B08")
