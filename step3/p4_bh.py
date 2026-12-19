#!/usr/bin/env python3
"""step3/p4_bh.py -- Round 5 step 3, MULTIPLICITY part 2 (amendment A3): Benjamini-Hochberg at q = 0.05 over the frozen list out/step3/p4_pvalues.csv (hashed before this ran).  Output out/step3/p4_bh.csv, p4_bh.txt."""
import sys, numpy as np, pandas as pd
sys.path.insert(0, "./step3"); import common as C
U = pd.read_csv(f"{C.OUT}/p4_pvalues.csv"); m = len(U); o = np.argsort(U.p.to_numpy()); ps = U.p.to_numpy()[o]
adj = np.minimum.accumulate((ps * m / np.arange(1, m + 1))[::-1])[::-1]; A = np.empty(m); A[o] = np.minimum(adj, 1.0)
U["p_bh"] = A; U["survives_q05"] = U.p_bh <= 0.05; U["nominal_05"] = U.p <= 0.05; U = U.sort_values("p"); U.to_csv(f"{C.OUT}/p4_bh.csv", index=False)
s = (f"# p4_bh: m = {m} quoted tests; nominal p <= 0.05: {int(U.nominal_05.sum())}; survive BH q = 0.05: {int(U.survives_q05.sum())}; nominal-but-not-surviving: {int((U.nominal_05 & ~U.survives_q05).sum())}\n")
with pd.option_context("display.width", 250, "display.max_colwidth", 70): s += U[["item", "quoted", "p", "p_bh", "nominal_05", "survives_q05", "source"]].to_string(index=False, float_format=lambda x: f"{x:.3g}")
open(f"{C.OUT}/p4_bh.txt", "w").write(s + "\n"); print(s)
