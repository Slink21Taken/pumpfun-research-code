#!/usr/bin/env python3
"""lb_diag_cons.py <block> -- post hoc: SOL conservation of PumpSwap pools in the position ledger (po_), all wallets incl. the vault and the agent.
 Pool in = migration SOL (gsol - 17.5845 vault for normal graduates) + pool buys (cp / 1.0102 = quote amount); out = pool sells (prp); reserve at 24 h = sqrt(k * price24).  A pool balances iff in - out ~ reserve."""
from nlib import *
b = sys.argv[1]; P = Log(f"lb_diag_cons_{b}"); c = con("4GB", 4)
q = c.execute(f"""WITH p AS (SELECT mid, sum(cp) / 1.0102 / 1e9 buys, sum(prp) / 1e9 sells, sum(cp) FILTER (WHERE mega) / 1.0102 / 1e9 mega_buys, sum(prp) FILTER (WHERE tsp > 1.001 * (tbc + tbp)) / 1e9 x_sells, count(*) FILTER (WHERE nbp > 0) nbuyers, count(*) FILTER (WHERE nsp > 0) nsellers FROM '{BASE}/po_{b}.parquet' GROUP BY 1)
    SELECT l.mid, (l.gt - l.ct <= 1000) inst, la.gsol / 1e9 gsol, CASE WHEN la.gsol BETWEEN 84e9 AND 86e9 THEN 17.5845 ELSE 0 END vv, p.*, sqrt(la.gsol::DOUBLE * la.gtok * s.pp24) / 1e9 res24
    FROM '{BASE}/lab_{b}.parquet' l JOIN '{BASE}/la.parquet' la USING (mid) JOIN p USING (mid) JOIN '{BASE}/st_{b}.parquet' s USING (mid) WHERE l.gt IS NOT NULL AND l.qsol AND NOT l.may AND l.msk = 0 AND l.full24""").df()
q["inn"] = q.gsol - q.vv + q.buys; q["gap"] = q.sells + q.res24.fillna(0) - q.inn
for k, g in q.groupby("inst"):
    P(f"\ninstant buyout = {k}: pools {len(g):,}; summed SOL: migration {(g.gsol - g.vv).sum():,.0f}, buys {g.buys.sum():,.0f} (megabuys {g.mega_buys.sum():,.0f}), sells {g.sells.sum():,.0f} (by received-token sellers {g.x_sells.sum():,.0f}), reserve at 24 h {g.res24.sum():,.0f}")
    P(f"   out + reserve - in = {g.gap.sum():,.0f} SOL ({g.gap.sum() / g.inn.sum():+.3f} of in); per pool median {g.gap.median():.2f}, share of pools with |gap| > 10% of in {(g.gap.abs() > .1 * g.inn).mean():.3f}; pools with sells > in {(g.sells > g.inn).mean():.3f}")
    P("   gap quantiles (SOL): " + ", ".join(f"{x:.0%} {v:,.1f}" for x, v in zip([.01, .1, .5, .9, .99], np.quantile(g.gap, [.01, .1, .5, .9, .99]))))
    P("   biggest 5 gaps:\n" + g.nlargest(5, "gap")[["mid", "gsol", "buys", "mega_buys", "sells", "x_sells", "res24", "gap", "nbuyers", "nsellers"]].round(1).to_string(index=False))
P.done()
