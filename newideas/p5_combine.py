#!/usr/bin/env python3
"""p5_combine.py -- P5 verdict from the per-block outputs of p5_dispo.py (each block was run as its own process)."""
from nlib import *
OUT = f"{PROJ}/out/lb5"; P = Log("p5_combine")
R = pd.concat([pd.read_csv(f"{OUT}/p5_main_{b}.csv") for b in ["B02", "B03", "B04", "B05", "B07"] + CONF]); E = pd.concat([pd.read_csv(f"{OUT}/p5_checks_{b}.csv") for b in ["B02", "B03", "B04", "B05", "B07"] + CONF])
P("MAIN (beta = extra chance in points of selling a paper loser rather than a paper winner before the next snapshot; > 0 losers sold faster, < 0 classic disposition)\n" + R.round(3).to_string(index=False))
P("\nS3 by block\n" + R[R.spec == "S3"][["block", "beta", "lo", "hi", "n"]].round(3).to_string(index=False))
P("\nCHECKS (S3)\n" + E.pivot_table(index="check", columns="block", values="beta").round(2).to_string())
P("\nCHECKS, 95% intervals\n" + E.assign(ci=E.apply(lambda r: f"{r.beta:+.2f} [{r.lo:+.2f}, {r.hi:+.2f}]", axis=1)).pivot_table(index="check", columns="block", values="ci", aggfunc="first").to_string())
cf = R[(R.spec == "S3") & R.block.isin(CONF)]; up, dn = int((cf.lo > 0).sum()), int((cf.hi < 0).sum())
P(f"\nP5 VERDICT: S3 interval above 0 in {up} of 5, below 0 in {dn} of 5 -> " + ("REVERSE DISPOSITION CONFIRMED" if up >= 4 else "CLASSIC DISPOSITION CONFIRMED" if dn >= 4 else "NOT SETTLED")); P.done()
