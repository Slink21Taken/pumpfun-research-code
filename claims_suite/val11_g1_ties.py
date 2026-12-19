#!/usr/bin/env python3
"""val11_g1_ties.py -- explains the G1 residual: val11 picks the first meaningful swapper with min_by(trader, (slot offset, tx_index)); pools where >= 2 DIFFERENT traders share the minimal key have no defined answer."""
import sys; sys.path.insert(0, "./claims_suite"); import swap_lib as L, pandas as pd
P = L.Log(f"{L.OUT}/val11_g1_ties.txt"); con = L.connect(); WS = L.WS
for lab, s0, s1 in (("SEP", "2026-09-08 02:00:00+00", "2026-09-09 01:00:00+00"), ("AUG", "2026-08-16 02:02:15.84+00", "2026-08-17 01:02:00+00"), ("OCT", "2026-10-01 03:26:30+00", "2026-10-01 14:26:00+00")):
    dd = {"SEP": "2026-09_d01-12", "AUG": "2026-08_d13-24", "OCT": "2026-10_d01-12"}[lab]; sw = L.files("swap", s0, pd.Timestamp(s1) + pd.Timedelta(hours=1), dd); gr = L.files("graduate", s0, s1, dd)
    q = con.execute(f"""WITH g AS (SELECT mint, any_value(pool) pool, min(slot) gslot, min(block_time) gt FROM read_parquet({gr!r}) GROUP BY mint HAVING min(block_time) BETWEEN TIMESTAMPTZ '{s0}' AND TIMESTAMPTZ '{s1}'),
      w AS (SELECT g.mint, s.slot - g.gslot off, coalesce(s.tx_index, 0) ti, s.tx_index IS NULL nul, s.trader FROM read_parquet({sw!r}) s JOIN g ON g.pool = s.pool WHERE s.slot >= g.gslot AND s.block_time <= g.gt + INTERVAL 1 HOUR
            AND ((s.input_mint = '{WS}' AND s.input_amount >= 50000000) OR (s.output_mint = '{WS}' AND s.output_amount >= 50000000))),
      k AS (SELECT mint, min(off * 1000000 + ti) m FROM w GROUP BY 1)
      SELECT count(*) pools, sum((nt > 1)::int) tied, sum((nt > 1 AND nn > 0)::int) tied_with_null_tx_index FROM (SELECT k.mint, count(DISTINCT trader) nt, sum(nul::int) nn FROM w JOIN k ON k.mint = w.mint AND w.off * 1000000 + w.ti = k.m GROUP BY 1)""").fetchall()[0]
    P(f"{lab}: pools with a meaningful first swap {q[0]}; pools where >= 2 different traders tie for first {q[1]} (of them with a NULL tx_index row: {q[2]})")
