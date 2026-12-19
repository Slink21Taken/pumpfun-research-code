#!/usr/bin/env python3
"""lb_diag_mark.py <block> -- post hoc: in instant buyouts, is the all-wallet PnL gain cash or 24-h mark?  Sum over all positions (incl. vault, agent) of cash and mark, against the pool reserve at 24 h and the curve SOL paid."""
from nlib import *
b = sys.argv[1]; P = Log(f"lb_diag_mark_{b}"); c = con("4GB", 4)
q = c.execute(f"""WITH k AS (SELECT l.mid, la.gsol, la.gtok, s.pp24, CASE WHEN la.gsol BETWEEN 84e9 AND 86e9 THEN 17.5845e9 ELSE 0 END vv FROM '{BASE}/lab_{b}.parquet' l JOIN '{BASE}/la.parquet' la USING (mid) JOIN '{BASE}/st_{b}.parquet' s USING (mid) WHERE l.gt IS NOT NULL AND l.gt - l.ct <= 1000 AND l.qsol AND NOT l.may AND l.msk = 0 AND l.full24)
   SELECT count(DISTINCT p.mid) pools, sum(p.prc + p.prp - p.cc - p.cp) / 1e9 cash, sum(p.mk) / 1e9 mark, sum(p.cc) / 1e9 curve_paid, sum(p.prc) / 1e9 curve_sold, sum(p.cp) / 1e9 pool_paid, sum(p.prp) / 1e9 pool_sold,
     (SELECT sum(greatest(sqrt(gsol::DOUBLE * gtok * pp24) - vv, 0)) / 1e9 FROM k) reserve_less_vault, sum(p.mk) FILTER (WHERE p.mega) / 1e9 mark_mega, sum(p.mk) FILTER (WHERE p.cre OR p.itx) / 1e9 mark_launcher_side
   FROM '{BASE}/po_{b}.parquet' p JOIN k USING (mid)""").df()
P("instant buyouts, ALL wallets:\n" + q.T.round(0).to_string(header=False))
P(f"\nsum of marks / pool reserve that can be paid out: {q['mark'][0] / q['reserve_less_vault'][0]:.2f}")
P.done()
# part 2: the same for every launch type, per launch the payable value = what is left in the curve above 30 SOL (not graduated) or in the pool less the vault (graduated)
P2 = Log(f"lb_diag_mark2_{b}")
z = c.execute(f"""WITH k AS (SELECT l.mid, CASE WHEN l.gt IS NOT NULL AND l.gt - l.ct <= 1000 THEN 'instant buyout' WHEN l.gt IS NOT NULL THEN 'other graduate' ELSE 'not graduated' END typ,
        (NOT l.may AND NOT l.zr AND l.n_curve > 0 AND l.msk = 0 AND l.full24 AND NOT coalesce(l.gt - l.ct <= 1000, false)) popn,
        CASE WHEN l.gt IS NOT NULL THEN greatest(sqrt(la.gsol::DOUBLE * la.gtok * s.pp24) - CASE WHEN la.gsol BETWEEN 84e9 AND 86e9 THEN 17.5845e9 ELSE 0 END, 0) ELSE greatest(s.vs - 30e9, 0) END payable
      FROM '{BASE}/lab_{b}.parquet' l JOIN '{BASE}/la.parquet' la USING (mid) JOIN '{BASE}/st_{b}.parquet' s USING (mid) WHERE NOT l.zr AND l.msk = 0 AND l.full24 AND NOT l.may AND NOT (l.gt IS NOT NULL AND NOT l.qsol)),
   m AS (SELECT mid, sum(mk) mk, sum(prc + prp - cc - cp) cash, sum(cc + cp) paid FROM '{BASE}/po_{b}.parquet' GROUP BY 1)
   SELECT typ, popn, count(*) launches, sum(m.cash) / 1e9 cash, sum(m.mk) / 1e9 marks, sum(coalesce(payable, 0)) / 1e9 payable, sum(least(m.mk, coalesce(payable, 0))) / 1e9 marks_capped_per_launch, sum(m.paid) / 1e9 paid FROM k JOIN m USING (mid) GROUP BY 1, 2 ORDER BY 1, 2""").df()
z["marks_over_payable"] = z.marks / z.payable; z["excess_marks_share_of_paid"] = (z.marks - z.marks_capped_per_launch) / z.paid
P2("marks summed over holders against what the curve / pool can pay out at 24 h (popn = population N of P7 / P14 / rl_):\n" + z.round(3).to_string(index=False)); P2.done()
