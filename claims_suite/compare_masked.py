#!/usr/bin/env python3
"""compare_masked.py -- Round 5, step 1D sensitivity reruns: compare the ORIGINAL scripts' block verdicts on the unmasked data (out/suite/block_series.csv) with the same scripts on the masked staging copies
(out/suite_masked/block_series.csv, built by claims_suite/analyze_blocks.py with SUITE_OUT=out/suite_masked).  Rule declared 2026-12-09 07:19 UTC (extended_validation.txt section 12) BEFORE the masked runs:
  per metric and block in {B04, B07, B08, B09}: CHANGED iff the normalized verdicts differ (stayed / DRIFTED up / DRIFTED down / DRIFTED / underpowered); a metric is MASK-SENSITIVE iff any block changed;
  also printed: SEP reference shift |masked - unmasked| / |unmasked| and the block value shifts.  Per claim (out/suite/claim_map.csv): UNCHANGED if none of its re-run metrics is MASK-SENSITIVE, CHANGED otherwise,
  NOT RUN if none of its metrics comes from a re-run script.  Output: out/coverage/d1_masked_compare.csv, d1_masked_claims.csv, d1_masked_compare.txt."""
import numpy as np, pandas as pd
PROJ = "."; OUT = f"{PROJ}/out/coverage"
RERUN = ["val10_timing_grad_nonswap", "val08_mayhem_seed_cranks", "val06_operator_decay_and_fees", "val01_base_rates", "val02_winrate_edge", "val04_concentration_agent", "val05_simpson_strata", "val07_pair_persistence"]; BLK = ["B04", "B07", "B08", "B09"]   # RERUN extended 2026-12-09 07:28 (a); BLK restored (D58)
U = pd.read_csv(f"{PROJ}/out/suite/block_series.csv"); M = pd.read_csv(f"{PROJ}/out/suite_masked/block_series.csv")
U = U[U.script.isin(RERUN) & U.block.isin(BLK)]; M = M[M.script.isin(RERUN) & M.block.isin(BLK)]
def norm(v):
    v = str(v)
    for k in ("DRIFTED up", "DRIFTED down"):
        if v.startswith(k): return k
    if v.startswith("DRIFTED"): return "DRIFTED"
    if v.startswith("stayed"): return "stayed"
    if v.lower().startswith("underpowered"): return "underpowered"
    return v
X = U.merge(M, on=["script", "idea", "metric", "block"], suffixes=("_u", "_m"), how="outer", indicator=True)
LOG = open(f"{OUT}/d1_masked_compare.txt", "w")
def P(*a):
    s = " ".join(str(x) for x in a); print(s, flush=True); LOG.write(s + "\n")
P(f"# compare_masked {pd.Timestamp.now(tz='UTC'):%Y-%m-%d %H:%M:%S} UTC: rows unmasked {len(U)}, masked {len(M)}, joined {int((X._merge == 'both').sum())}, only-unmasked {int((X._merge == 'left_only').sum())}, only-masked {int((X._merge == 'right_only').sum())}")
if (X._merge != "both").any(): P(X[X._merge != "both"][["script", "metric", "block", "_merge"]].to_string(index=False))
X = X[X._merge == "both"].copy()
X["v_u"] = X.verdict_u.map(norm); X["v_m"] = X.verdict_m.map(norm); X["changed"] = X.v_u != X.v_m
X["block_shift_rel"] = (X.value_m - X.value_u).abs() / X.value_u.abs().replace(0, np.nan); X["sep_shift_rel"] = (X.sep_ref_m - X.sep_ref_u).abs() / X.sep_ref_u.abs().replace(0, np.nan)
X.drop(columns=["_merge"]).to_csv(f"{OUT}/d1_masked_compare.csv", index=False)
per = X.groupby(["script", "metric"]).agg(sep_u=("sep_ref_u", "first"), sep_m=("sep_ref_m", "first"), sep_shift=("sep_shift_rel", "first"), max_block_shift=("block_shift_rel", "max"),
                                          changed=("changed", "sum"), blocks=("block", "size"), changes=("block", lambda b: ",".join(f"{x}" for x in b[X.loc[b.index, "changed"]]))).reset_index()
per["MASK_SENSITIVE"] = per.changed > 0
P(f"\nmetrics compared: {len(per)}; MASK-SENSITIVE: {int(per.MASK_SENSITIVE.sum())}; block verdicts compared {len(X)}, changed {int(X.changed.sum())} ({100*X.changed.mean():.1f}%)")
P(f"SEP reference shift (relative): median {per.sep_shift.median():.4f}, p90 {per.sep_shift.quantile(.9):.4f}, max {per.sep_shift.max():.4f};  block value shift: median {X.block_shift_rel.median():.4f}, p90 {X.block_shift_rel.quantile(.9):.4f}")
with pd.option_context("display.width", 250, "display.max_colwidth", 70, "display.max_rows", 100):
    P("\nPER METRIC:"); P(per.to_string(index=False, float_format=lambda x: f"{x:.4g}"))
    ch = X[X.changed][["script", "metric", "block", "value_u", "verdict_u", "value_m", "verdict_m", "sep_ref_u", "sep_ref_m"]]
    P(f"\nCHANGED BLOCK VERDICTS ({len(ch)}):"); P(ch.to_string(index=False, float_format=lambda x: f"{x:.4g}") if len(ch) else "  none")
CM = pd.read_csv(f"{PROJ}/out/suite/claim_map.csv"); sens = set(per[per.MASK_SENSITIVE].metric); rer = set(per.metric)
rows = []
for cid, g in CM.groupby("claim", sort=False):
    rr = [m for m in g.metric if m in rer]; ss = [m for m in rr if m in sens]
    rows.append({"id": cid, "metrics": len(g), "rerun_metrics": len(rr), "mask_sensitive": len(ss), "coverage_masked_rerun": "NOT RUN" if not rr else ("CHANGED" if ss else "UNCHANGED"), "sensitive_metrics": "; ".join(s[:70] for s in ss)})
C = pd.DataFrame(rows); C.to_csv(f"{OUT}/d1_masked_claims.csv", index=False)
P("\nPER CLAIM:"); P(C.to_string(index=False)); LOG.close()
