#!/usr/bin/env python3
"""s1_compare.py -- 21.2 S1: val13 / val14 block verdicts, original files vs files without the c1g-masked slots (normalisation of claims_suite/compare_masked.py)."""
from mv_lib import *; import re
P = L.Log(f"{O}/s1_compare.txt"); R = []
def norm(v):
    v = str(v)
    for k in ("DRIFTED up", "DRIFTED down", "DRIFTED", "stayed", "underpowered"):
        if v.lower().startswith(k.lower()): return k
    return v
for s in ("val13_priority_fee", "val14_fingerprints"):
    for b in ("B07", "B08", "B09", "B10", "B11", "B12"):
        a, m = [pd.read_csv(f"{L.PROJ}/{r}/blocks_pair/{s}/{b}_{b}/{s}.csv") for r in ("out/suite", "out/suite_masked_tx")]
        if b == "B07" : P(s, "columns", a.columns.tolist())
        vc = [c for c in a.columns if re.search("verdict.*OCT|OCT.*verdict|^OCT_vs", c)]; vv = [c for c in a.columns if c in ("val_OCT", "OCT")]; sv = [c for c in a.columns if c in ("val_SEP", "SEP")]
        x = a.merge(m, on=[c for c in ("idea", "metric") if c in a.columns], suffixes=("_u", "_m")); assert len(x) == len(a) == len(m), (s, b, len(x), len(a), len(m))
        for r in x.to_dict("records"): R.append(dict(script=s, idea=r.get("idea"), metric=r["metric"], block=b, u=r[vv[0] + "_u"], m=r[vv[0] + "_m"], sep_u=r[sv[0] + "_u"], sep_m=r[sv[0] + "_m"], vu=norm(r[vc[0] + "_u"]), vm=norm(r[vc[0] + "_m"])))
D = pd.DataFrame(R); D["changed"] = D.vu != D.vm; D.to_csv(f"{O}/s1_compare.csv", index=False); P(f"block verdicts compared {len(D)}, changed {D.changed.sum()} ({D.changed.mean():.1%}); metrics {D.metric.nunique()}, with any change {D[D.changed].metric.nunique()}")
P("verdict mix original:", D.vu.value_counts().to_dict(), "| masked:", D.vm.value_counts().to_dict()); P("changed:\n" + D[D.changed][["idea", "metric", "block", "u", "vu", "m", "vm", "sep_u", "sep_m"]].assign(metric=lambda d: d.metric.str[:80]).round(4).to_string(index=False))
P("per idea: changed verdicts / compared\n" + D.groupby("idea").changed.agg(["sum", "size"]).to_string())
