#!/usr/bin/env python3
"""compare_clean_room.py <clean-room directory> [top10|batch1] -- compares results.json of a clean-room session with the sealed answers (section 17.3 / 23). Run it only after that session has finished. Never edit the clean-room code afterwards."""
import json, re, sys; import pandas as pd
P0 = "./out/replication"; d = sys.argv[1]; k = sys.argv[2] if len(sys.argv) > 2 else "top10"; S = pd.read_csv(f"{P0}/{'sealed_top10' if k == 'top10' else 'sealed_answers'}.csv"); J = json.load(open(f"{d}/results.json")); S.columns = [c.strip() for c in S.columns]; v = next(c for c in S.columns if c in ("value", "expected", "sealed_value", "answer")); t = next((c for c in S.columns if "tol" in c), None); o = []
def ok(a, b, tol):
    m = re.search(r"([0-9.]+)\s*(%|pp)?", str(tol)); x = float(m.group(1)) if m else .01
    return abs(a - b) <= (x / 100 * abs(b) if m and m.group(2) == "%" else x / 100 if m and m.group(2) == "pp" else x)
for r in S.itertuples(): a = J.get(r.spec_id); b = float(getattr(r, v)); tol = getattr(r, t) if t else "1%"; o.append(dict(spec=r.spec_id, clean_room=a, sealed=b, tolerance=tol, result="missing" if a is None else "MATCH" if ok(float(a), b, tol) else "MISMATCH"))
D = pd.DataFrame(o); print(D.to_string(index=False)); print(D.result.value_counts().to_dict()); D.to_csv(f"{P0}/comparison_{k}.csv", index=False)
