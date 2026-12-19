#!/usr/bin/env python3
"""make_sealed_answers.py -- section 17.3: the SEALED expected values for clean-room batch 1 (kept in this project, NEVER copied into the clean-room kit).  Values are read from the outputs (not typed): out/suite/metric_labels.csv
sep_ref (the original scripts' SEP values in the Round-5 block runs), out/step3/p3_summary.csv (val02 sums), and the stored log numbers that todo_diag/universe.py's tests reproduce (H4, 12 / 12 pass).
Output: out/replication/sealed_answers.csv (spec id, value, tolerance, source); its sha256 goes into out/ext/prereg_log.txt."""
import pandas as pd
P = "."; L = pd.read_csv(f"{P}/out/suite/metric_labels.csv"); W = pd.read_csv(f"{P}/out/step3/p3_summary.csv").set_index("window")
def sep(script, key):
    m = L[(L.script == script) & L.metric.str.contains(key, regex=False)]; assert len(m) == 1, key; return float(m.sep_ref.iloc[0])
v10, v01 = "val10_timing_grad_nonswap", "val01_base_rates"
rows = [("R01a", 18123, "count 1%", "universe.py H4 test (log: SEP create rows removed by mint dedup)"), ("R01b", 301432, "count 1%", "universe.py H4 test"), ("R01c", 71041, "count 1%", "universe.py H4 test"),
        ("R01d", 0.7128, "share 0.5pp", "universe.py H4 test (one-shot creator share)"), ("R02a", 1728193, "count 1%", "universe.py H4 test (imp03)"), ("R02b", 788855, "count 1%", "universe.py H4 test (imp03)"),
        ("R03a", sep(v10, "launches with a creator self-trade"), "share 0.5pp", "val10 SEP"), ("R03b", sep(v10, "self-trade first appears in the create slot"), "share 0.5pp", "val10 SEP"),
        ("R03c", sep(v10, "self-trade in the SAME signature"), "share 0.5pp", "val10 SEP"), ("R04a", sep(v10, "graduate signatures with ANY trade"), "share 0.1pp", "val10 SEP"),
        ("R04b", sep(v10, "graduate signatures with a SELL"), "share 0.1pp", "val10 SEP"), ("R04c", sep(v10, "graduate signatures per day"), "level 2%", "val10 SEP"),
        ("R05a", sep(v10, "seed class TINY"), "share 0.5pp", "val10 SEP"), ("R05b", sep(v10, "seed class MID"), "share 0.5pp", "val10 SEP"), ("R05c", sep(v10, "seed class NORMAL"), "share 0.5pp", "val10 SEP"),
        ("R05d", sep(v10, "seed class HIGH"), "share 0.5pp", "val10 SEP"), ("R06a", sep("val08_mayhem_seed_cranks", "A-04 mayhem graduates with a NORMAL"), "share 0.5pp", "val08 SEP"),
        ("R06b", sep("val08_mayhem_seed_cranks", "A-05 top-2 cranks"), "share 0.5pp", "val08 SEP"), ("R07", sep("val06_operator_decay_and_fees", "A-02 fees on top"), "share 0.5pp", "val06 SEP"),
        ("R08a", sep(v01, "instant_share_of_normal_grads"), "share 0.5pp", "val01 SEP"), ("R08b", sep(v01, "grad6_normal"), "share 0.5pp", "val01 SEP"), ("R08c", sep(v01, "grad6_mayhem"), "share 0.5pp", "val01 SEP"),
        ("R09", sep(v01, "zero_reserve_launch_share_all"), "share 0.5pp", "val01 SEP"),
        ("R10a", float(W.loc["SEP", "val02_pre"]), "sum 0.005", "val02 SEP"), ("R10b", float(W.loc["SEP", "val02_post"]), "sum 0.005", "val02 SEP"), ("R10c", float(W.loc["B03", "val02_pre"]), "sum 0.005", "val02 B03"),
        ("R10d", float(W.loc["B03", "val02_post"]), "sum 0.005", "val02 B03"), ("R10e", float(W.loc["B04", "val02_pre"]), "sum 0.005", "val02 B04"), ("R10f", float(W.loc["B04", "val02_post"]), "sum 0.005", "val02 B04")]
pd.DataFrame(rows, columns=["spec_id", "expected", "tolerance", "source"]).to_csv(f"{P}/out/replication/sealed_answers.csv", index=False); print(len(rows), "sealed values written")
