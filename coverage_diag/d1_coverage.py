#!/usr/bin/env python3
"""d1_coverage.py -- Round 5, step 1D (frozen plan 5.4 + the 2026-12-09 07:19 declaration (c)): claim -> table dependencies and the coverage status of each of the 101 registry claims.
INPUTS: out/suite/claim_map.csv (series-backed claims -> scripts), the TABLES that each original script reads (grep of validation_diag/*.py, 2026-12-09), a hand map for rows without a script (written from the registry text, listed
below), the census per-stratum recall (out/coverage/c1f_by_stratum.csv; FROZEN name rule = primary), txmeta's recall over its own population (pump-INVOKING successful transactions; c1h_by_window.csv + c1h2_sample_in_txmeta.csv),
c1g per-block loss (c1g_by_block.csv) and the masked reruns (d1_masked_claims.csv).
FROZEN STATUS (plan 5.4): a table's status = ROBUST if pooled and every per-stratum recall >= 99%, SENSITIVITY if the lowest is in [95, 99), LIMITED if any stratum < 95%; strata = date_dir and hour-of-day (the density tercile is reported,
  not used: it is a chain-block property and its low tercile is the 09-18 window).  Claim status = worst over its census-measured tables (LIMITED > SENSITIVITY > ROBUST); tables with no census (program, swap, transfers, RPC)
  are listed as UNMEASURED next to it; a claim that depends ONLY on unmeasured tables is COVERAGE-UNMEASURED; review / audit / design / hygiene rows with no data dependency are NOT-APPLICABLE.
POST HOC columns: coverage_note (set-rule census recall, c1g loss, txmeta population), coverage_masked_rerun (UNCHANGED / CHANGED / NOT RUN from compare_masked.py).
Outputs: out/coverage/claim_dependencies.csv, out/coverage/d1_coverage.txt."""
import numpy as np, pandas as pd
PROJ = "."; OUT = f"{PROJ}/out/coverage"
LOG = open(f"{OUT}/d1_coverage.txt", "w")
def P(*a):
    s = " ".join(str(x) for x in a); print(s); LOG.write(s + "\n")
SCRIPT_TABLES = {"val01_base_rates": "create trade graduate", "val02_winrate_edge": "create trade", "val04_concentration_agent": "create trade", "val05_simpson_strata": "create trade graduate txmeta",
                 "val06_operator_decay_and_fees": "create trade graduate", "val07_pair_persistence": "trade", "val08_mayhem_seed_cranks": "create graduate", "val10_timing_grad_nonswap": "create trade graduate",
                 "val13_priority_fee": "txmeta create trade graduate", "val14_fingerprints": "txmeta create trade graduate", "val11_swap_graduation": "swap graduate", "val12_cross_launchpad": "program create trade graduate",
                 "val15_transfer_ideas": "transfers trade"}
SCRIPT_OVERRIDE = {"XWIN_A-07": "create trade graduate", "XWIN_B-04": "create trade graduate"}   # the #10 metric of val05 does not read txmeta (only idea2 does)
HAND = {  # rows without a block script: tables from the registry text (review / audit rows)
 "XWIN_G-06": "swap graduate", "XWIN_G-07": "program create trade", "XWIN_G-08": "program create", "XWIN_M-01": "transfers trade", "XWIN_M-02": "transfers trade", "XWIN_M-03": "transfers trade", "XWIN_M-04": "transfers trade",
 "NEW-01": "create trade", "NEW-05": "program create", "NEW-06": "program create", "NEW-07": "program create trade", "NEW-08": "program graduate",
 "NEW-13": "transfers trade", "NEW-14": "transfers trade", "NEW-15": "transfers trade", "NEW-16": "transfers trade",
 "S5-01": "create", "S5-02": "txmeta create graduate", "S5-03": "txmeta trade", "S5-04": "txmeta", "S5-05": "txmeta trade", "S5-06": "transfers trade", "S5-07": "transfers trade create", "S5-08": "transfers trade",
 "S5-09": "trade create", "S5-10": "trade", "S5-11": "trade", "S5-12": "txmeta trade create graduate", "S5-13": "trade swap graduate RPC", "S5-14": "program create", "S5-15": "trade create program",
 "S5-16": "create graduate", "S5-17": "create trade", "S5-18": "txmeta trade create", "S5-19": "txmeta trade RPC", "S5-20": "create trade graduate txmeta",
 "P1L-01": "transfers trade", "P1L-02": "trade", "P1L-03": "trade create", "P1L-04": "create", "P1L-05": "create trade graduate txmeta", "P1L-06": "txmeta trade", "P1L-07": "trade create", "P1L-08": "trade create program",
 "P1L-09": "create graduate", "P1L-10": "txmeta trade", "P1L-11": "", "P1L-12": "",
 "NEW-17": "transfers trade RPC", "NEW-18": "trade RPC", "NEW-19": "swap trade graduate RPC", "NEW-20": "trade", "NEW-21": "trade", "NEW-22": "program RPC", "NEW-23": "txmeta", "NEW-24": "txmeta trade", "NEW-25": "trade",
 "NEW-26": "create trade", "NEW-27": "create", "NEW-28": "txmeta", "NEW-29": "program", "NEW-30": "create trade", "NEW-31": "", "NEW-32": "RPC trade"}
NOTES_NA = {"P1L-11": "hygiene facts (no git, stray backups, holes): no recall dependency", "P1L-12": "list of items not done at the time", "NEW-31": "code reproduction test (universe.py), not a data claim"}
R = pd.read_csv(f"{PROJ}/reports/claims_registry.csv"); CM = pd.read_csv(f"{PROJ}/out/suite/claim_map.csv")
# ---- census status per table
S = pd.read_csv(f"{OUT}/c1f_by_stratum.csv")
def band(x): return "ROBUST" if x >= 0.99 else ("SENSITIVITY" if x >= 0.95 else "LIMITED")
st = S[S.kind.isin(["pooled", "date_dir", "hour"])]
low_f = st.loc[st.recall_frozen.idxmin()]; low_s = st.loc[st.recall_set.idxmin()]
EVENT_STATUS = band(low_f.recall_frozen)
P(f"# d1_coverage {pd.Timestamp.now(tz='UTC'):%Y-%m-%d %H:%M:%S} UTC")
P(f"EVENT TABLES (create / trade / graduate), FROZEN name rule: pooled {100*st[st.kind=='pooled'].recall_frozen.iloc[0]:.3f}%; lowest stratum {low_f.stratum} {100*low_f.recall_frozen:.3f}% -> {EVENT_STATUS}")
P(f"   (set rule, post hoc: pooled {100*st[st.kind=='pooled'].recall_set.iloc[0]:.3f}%; lowest stratum {low_s.stratum} {100*low_s.recall_set:.3f}% -> {band(low_s.recall_set)}; 100% in every stratum once the two windows with whole-slot loss are excluded)")
for k in ("date_dir", "hour"):
    P(f"   {k:8s} frozen: " + "; ".join(f"{r.stratum} {100*r.recall_frozen:.2f}" for r in st[st.kind == k].itertuples()))
# ---- txmeta over its own population: pump-INVOKING successful transactions (c1h2: txmeta holds 0 of 582 account-only, 99.3% of controls)
H = pd.read_csv(f"{OUT}/c1h_by_window.csv"); D = pd.read_csv(f"{OUT}/c1h2_sample_in_txmeta.csv"); ms = D[D.kind == "miss"]
rows = []
for w in H.itertuples():
    g = ms[ms.wid == w.wid]
    if len(g) == 0: continue
    inv_share = g.invoked.mean(); inv = g[g.invoked]; in_tx = inv.in_txmeta.mean() if len(inv) else np.nan
    inv_miss = w.misses * inv_share; inv_miss_tx = inv_miss * (in_tx if len(inv) else 0.0)
    rows.append({"wid": w.wid, "dd": w.dd, "stratum": w.stratum, "pop": w.hits + inv_miss, "in_tx": w.hits_in_tx + inv_miss_tx})
T = pd.DataFrame(rows); T["recall"] = T.in_tx / T["pop"]
def agg(g): return g.in_tx.sum() / g["pop"].sum()
tx_pool = agg(T); tx_dd = T.groupby("dd").apply(agg, include_groups=False); tx_hr = T.groupby("stratum").apply(agg, include_groups=False)
tx_low = min(tx_dd.min(), tx_hr.min()); TX_STATUS = band(min(tx_low, tx_pool))
P(f"\nTXMETA over its own population (successful pump-INVOKING transactions; 16 census windows on txmeta days): pooled {100*tx_pool:.3f}%; by date_dir " + "; ".join(f"{k} {100*v:.2f}" for k, v in tx_dd.items())
  + "; by hour " + "; ".join(f"{k} {100*v:.2f}" for k, v in tx_hr.items()) + f" -> {TX_STATUS}")
P(f"   excluding the 09-18 dropout window: pooled {100*agg(T[T.wid != '2026-09_d13-24_h00']):.3f}%  (txmeta keeps 0 failed transactions and 0 account-only transactions; its lowest strata are the dropout window)")
# ---- c1g + masked
BK = pd.read_csv(f"{OUT}/c1g_by_block.csv"); MK = pd.read_csv(f"{OUT}/d1_masked_claims.csv").set_index("id")
UNMEASURED = {"program", "swap", "transfers", "RPC"}
ORDER = {"LIMITED": 2, "SENSITIVITY": 1, "ROBUST": 0}
out = []
for r in R.itertuples():
    g = CM[CM.claim == r.id]
    if r.id in SCRIPT_OVERRIDE: tabs = set(SCRIPT_OVERRIDE[r.id].split())
    elif len(g): tabs = set(" ".join(SCRIPT_TABLES[s] for s in g.script.unique()).split())
    else: tabs = set(HAND.get(r.id, "").split())
    meas = {t: (EVENT_STATUS if t in ("create", "trade", "graduate") else TX_STATUS) for t in tabs if t in ("create", "trade", "graduate", "txmeta")}
    unm = sorted(tabs & UNMEASURED)
    if r.id in NOTES_NA or not tabs: status = "NOT-APPLICABLE"
    elif meas: status = "COVERAGE-" + max(meas.values(), key=lambda s: ORDER[s])
    else: status = "COVERAGE-UNMEASURED"
    note = []
    if any(t in ("create", "trade", "graduate") for t in tabs):
        note.append(f"event tables: frozen-rule census recall {100*st[st.kind=='pooled'].recall_frozen.iloc[0]:.2f}% (lowest stratum {low_f.stratum} {100*low_f.recall_frozen:.1f}%); set rule 99.08% [96.9, 100], 100% outside the 2 census windows with whole-slot loss; "
                    "c1g: ~2.2% of event rows missing outside file holes (block-level dropouts), 0.25-3.8% per 5-day block")
    if "txmeta" in tabs: note.append(f"txmeta = pump-invoking successful transactions only; recall over that population {100*tx_pool:.1f}% (dropout window 09-18 lowest)")
    if "transfers" in tabs: note.append("transfer table captures ~1% of curve trades (T10): inference from absence void")
    if unm: note.append("no census for: " + ", ".join(unm))
    if r.id in NOTES_NA: note.append(NOTES_NA[r.id])
    mk = MK.coverage_masked_rerun.get(r.id, "NOT RUN") if r.id in MK.index else "NOT RUN"
    if status == "NOT-APPLICABLE": mk = "n/a"
    out.append({"id": r.id, "tables": " ".join(sorted(tabs)), "unmeasured_tables": " ".join(unm), "coverage_status": status + (f" (+ UNMEASURED: {', '.join(unm)})" if unm and meas else ""),
                "coverage_masked_rerun": mk, "masked_sensitive_metrics": MK.sensitive_metrics.get(r.id, "") if r.id in MK.index and isinstance(MK.sensitive_metrics.get(r.id, ""), str) else "", "coverage_note": " | ".join(note)})
C = pd.DataFrame(out); C.to_csv(f"{OUT}/claim_dependencies.csv", index=False)
P("\nCOVERAGE STATUS (frozen rule) over the 101 registry claims:"); P(C.coverage_status.value_counts().to_string())
P("\nMASKED SENSITIVITY RERUN (post hoc) over the 101 claims:"); P(C.coverage_masked_rerun.value_counts().to_string())
P("\nper-block estimated event-row loss in dropout bins (c1g): " + "; ".join(f"{b.block} {b.lost_pct:.2f}%" for b in BK.itertuples()))
with pd.option_context("display.width", 250, "display.max_colwidth", 60, "display.max_rows", 120): P("\n" + C[["id", "tables", "coverage_status", "coverage_masked_rerun", "masked_sensitive_metrics"]].to_string(index=False))
LOG.close()
