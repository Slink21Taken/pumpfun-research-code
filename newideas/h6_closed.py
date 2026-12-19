#!/usr/bin/env python3
"""h6_closed.py -- POST HOC for #2 I3: where does the 24-h gap in the same token and slot come from?  Share of positions never sold, gap among positions that were sold (>= 95%), gap in holding time. Tokens moved to another wallet look 'never sold'."""
from nlib import *; import fe
P = L.Log(f"{PROJ}/out/newideas4/h6_closed.txt"); c = con("3GB", 2); AP = ["Pump App", "Terminal", "GMGN", "DFlow", "Jupiter", "Trojan", "own program", "direct", "direct + other"]; R = []
for b in CONF:
    d = c.execute(f"SELECT a.mid, a.slot, app, ln(sol) ls, 100 * least(greatest((a.cash + a.mk) / a.buy, -1), 3) ret, (po.tsc + po.tsp) / (po.tbc + po.tbp) sh, ln(greatest(a.hold, .3)) lh FROM '{BASE}/ap_{b}.parquet' a JOIN '{BASE}/po_{b}.parquet' po USING (mid, wid) WHERE pe > 0 AND p60 > 0 AND p300 > 0 AND sol > 0 QUALIFY min(app) OVER (PARTITION BY a.mid, a.slot) <> max(app) OVER (PARTITION BY a.mid, a.slot) ORDER BY a.mid, seq").df(); d["never"] = 100.0 * (d.sh <= 0); d["closed"] = d.sh >= .95
    for nm, y, q in (("never sold (points)", "never", d), ("24 h result, only positions sold >= 95%", "ret", d[d.closed]), ("log holding time, sold positions", "lh", d[d.closed])):
        q = q[np.isfinite(q[y])]; cell = pd.factorize(q.mid.to_numpy() * 10 ** 9 + q.slot.to_numpy())[0]; e, s, n = fe.ols(q[y], np.column_stack([(q.app == a) * 1.0 for a in AP + ["Photon", "Bloom", "Maestro"]] + [q.ls, q.ls ** 2]), [cell], q.mid); R += [dict(block=b, what=nm, app=a, txt=f"{e[i]:+.2f} [{e[i] - 1.96 * s[i]:+.2f},{e[i] + 1.96 * s[i]:+.2f}]") for i, a in enumerate(AP)]
    P(b, "never sold, share by label:", (d.groupby("app").never.mean() / 100).round(3).to_dict())
P("SAME TOKEN, SAME SLOT, against Axiom\n" + pd.DataFrame(R).pivot_table(index=["what", "app"], columns="block", values="txt", aggfunc="first").to_string()); P("# FINISHED")
