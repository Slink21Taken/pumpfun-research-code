#!/usr/bin/env python3
"""t6_followup.py -- T6 check on my own quote-classification rule (added after t6_custom.py printed 0 SOL-quoted custom launches): among custom-curve launches that DO have >= 1 trade in the first 60 s, what share of their early rows are zero-reserve (virtual_sol_reserves = 0)?
If ~100%, 'no valid-reserve trade in 60 s' really means non-SOL class and not just 'no early trade'.  Same window / dedup as t6_custom.py.  Output out/todo/t6_followup.txt"""
import sys, glob
sys.path.insert(0, "./todo_diag")
import universe as U
con = U.connect(mem="4GB", threads=3)
LOG = open(f"{U.PROJ}/out/todo/t6_followup.txt", "w")
def P(*a):
    s = " ".join(str(x) for x in a); print(s, flush=True); LOG.write(s + "\n"); LOG.flush()
W0, W1 = "2026-09-08 12:10:00+00", "2026-09-12 09:00:00+00"
con.execute(f"CREATE TABLE cr AS SELECT mint, block_time ct, (NOT (virtual_sol_reserves = 30000000000 AND virtual_token_reserves = 1073000000000000 AND real_token_reserves = 793100000000000)) custom FROM ({U.create_dedup_sql(U.files('create'))}) WHERE block_time BETWEEN TIMESTAMPTZ '{W0}' AND TIMESTAMPTZ '{W1}'")
con.execute(f"""CREATE TABLE e AS SELECT c.mint, c.custom, count(*) n_rows, sum((t.virtual_sol_reserves = 0)::INT) n_zero, sum((t.virtual_sol_reserves > 0)::INT) n_valid
   FROM cr c JOIN (SELECT DISTINCT ON (payload_hash) mint, block_time, virtual_sol_reserves, payload_hash FROM read_parquet({U.files('trade')!r}) WHERE block_time BETWEEN TIMESTAMPTZ '{W0}' AND TIMESTAMPTZ '{W1}') t ON t.mint = c.mint AND t.block_time BETWEEN c.ct AND c.ct + INTERVAL 60 SECOND GROUP BY 1, 2""")
r = con.execute("""SELECT custom, count(*) launches_with_trade, avg((n_valid = 0)::INT) share_all_zero, avg((n_zero = 0)::INT) share_no_zero, avg((n_valid > 0 AND n_zero > 0)::INT) share_mixed, sum(n_zero) / sum(n_rows) zero_row_share FROM e GROUP BY 1 ORDER BY 1""").df()
n_all = con.execute("SELECT custom, count(*) FROM cr GROUP BY 1 ORDER BY 1").df()
P("launches by custom flag:\n" + n_all.to_string(index=False)); P("\nlaunches with >= 1 trade in the first 60 s, by custom flag:\n" + r.round(4).to_string(index=False))
c = r[r.custom == True].iloc[0]; nc = int(n_all[n_all.custom == True].iloc[0, 1])
P(f"\ncustom-curve launches {nc:,}; with >= 1 early trade {int(c.launches_with_trade):,} ({c.launches_with_trade / nc:.1%}); of those {c.share_all_zero:.1%} have ONLY zero-reserve rows, {c.share_mixed:.1%} mixed, {c.share_no_zero:.1%} none; zero-reserve share of their early rows {c.zero_row_share:.1%}")
P("reading: the early rows of custom launches are zero-reserve rows, so 'no valid-reserve trade' is the non-SOL class (as C4), not merely 'no early trade'" if c.share_all_zero >= .95 else "reading: custom launches are NOT all zero-reserve in their early rows -> the T6 quote classification rule is too coarse; the 0 SOL-quoted custom launches is partly an artifact of the rule")
LOG.close()
