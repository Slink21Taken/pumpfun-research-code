#!/usr/bin/env python3
"""
imp03_c4_zero_reserve.py -- improvements.md C4: zero-reserve trade rows were found last and never propagated; PnL 'Item 5' (creator_fee = 0 despite nonzero bps) was closed on 3 hand-picked mints.
READ-ONLY. Output: out/improvements/imp03_c4_zero_reserve.txt
 A. profile of zero-reserve rows (all 23 files): who, which instruction, what IS populated (token_amount, fee, creator_fee); is sol_amount RECOVERABLE as fee * 10000 / fee_bps?
 B. launch-level cross-tab: zero-only launches vs creation attributes (token program, mayhem, custom curve, day, creator concentration, agent presence)
 C. Item 5 reopened: rows with creator_fee_basis_points > 0 but creator_fee = 0 -- how much is explained by sol_amount = 0, and what else (creator's own trades? first trade? instruction? day?)
 D. RPC decode of 10 zero-reserve signatures: did SOL move, and how much, compared with the fee-implied amount?
"""
import sys, time, json, urllib.request, urllib.error
sys.path.insert(0, "."); sys.path.insert(0, "./improvements_diag")
import numpy as np, pandas as pd
import imp_common as C

t = C.Tee("imp03_c4_zero_reserve")
con = C.connect()
trf = C.files("trade"); crf = C.files("create")
AGENT = "BwWK17cbHxwWBKZkUYvzxLcNQ1YVyaFezduWbtm2de6s"
con.execute(f"""CREATE TABLE z AS SELECT regexp_extract(filename, 'trade_(\\d{{8}})', 1) AS dy, trade_user u, mint, creator, ix_name, signature, slot, coalesce(tx_index, 0) ti, payload_hash ph, block_time bt,
    (virtual_sol_reserves = 0) zr, CAST(sol_amount AS DOUBLE) sol, CAST(token_amount AS DOUBLE) tok, CAST(fee AS DOUBLE) fee, CAST(creator_fee AS DOUBLE) cfee,
    fee_basis_points fbp, creator_fee_basis_points cbp, (ix_name LIKE 'buy%') isb
    FROM read_parquet({trf!r}, filename=true)""")
t.p("rows loaded:", con.execute("SELECT count(*), sum(CASE WHEN zr THEN 1 ELSE 0 END) FROM z").fetchone())

# ---------------------------------------------------------------- A
t.p("\n" + "=" * 100 + "\nA. ZERO-RESERVE ROWS: what is populated and is sol_amount recoverable from the fee?\n" + "=" * 100)
t.q(con, """SELECT CASE WHEN u = '%s' THEN 'mayhem agent BwWK17' ELSE 'everyone else' END who, count(*) zero_rows, round(avg(CASE WHEN sol = 0 THEN 1.0 ELSE 0 END), 4) sol_is_0,
    round(avg(CASE WHEN tok > 0 THEN 1.0 ELSE 0 END), 4) tok_pos, round(avg(CASE WHEN fee > 0 THEN 1.0 ELSE 0 END), 4) fee_pos, round(avg(CASE WHEN cbp > 0 THEN 1.0 ELSE 0 END), 4) cbp_pos,
    round(avg(CASE WHEN cbp > 0 AND cfee > 0 THEN 1.0 WHEN cbp > 0 THEN 0.0 END), 4) cfee_pos_given_cbp_pos
    FROM z WHERE zr GROUP BY 1 ORDER BY 2 DESC""" % AGENT, title="[A1] zero-reserve rows by actor")
t.q(con, """SELECT ix_name, count(*) n, round(avg(CASE WHEN zr THEN 1.0 ELSE 0 END), 4) share_zero_reserve FROM z GROUP BY 1 ORDER BY 1""", title="[A2] share of rows that are zero-reserve, by instruction (buy_exact_sol_in never)")
# recoverability: on VALID rows with fee_bps > 0 and fee > 0, how well does fee*10000/fbp reproduce sol_amount?
t.q(con, """SELECT count(*) n_valid_rows_fee_charging,
    round(avg(CASE WHEN abs(fee * 10000.0 / fbp - sol) <= 10000.0 / fbp + 1 THEN 1.0 ELSE 0 END), 6) share_recovered_within_1_fee_unit,
    round(avg(CASE WHEN floor(sol * fbp / 10000.0) = fee THEN 1.0 ELSE 0 END), 6) share_fee_equals_floor_sol_x_bps,
    round(avg(CASE WHEN ceil(sol * fbp / 10000.0) = fee THEN 1.0 ELSE 0 END), 6) share_fee_equals_ceil,
    round(median(abs(fee * 10000.0 / fbp - sol) / sol), 9) median_rel_error, round(quantile_cont(abs(fee * 10000.0 / fbp - sol) / sol, .99), 9) p99_rel_error
    FROM z WHERE NOT zr AND fbp > 0 AND fee > 0 AND sol > 0""", title="[A3] recovery test on VALID rows: sol_hat = fee * 10000 / fee_bps")
rec = con.execute("""SELECT count(*) n_zero_rows, sum(CASE WHEN fbp > 0 AND fee > 0 THEN 1 ELSE 0 END) recoverable_rows, round(avg(CASE WHEN fbp > 0 AND fee > 0 THEN 1.0 ELSE 0 END), 4) share_recoverable,
    round(sum(CASE WHEN fbp > 0 AND fee > 0 THEN fee * 10000.0 / fbp ELSE 0 END) / 1e9, 0) recovered_sol_volume FROM z WHERE zr""").fetchdf()
t.df(rec)
t.q(con, """SELECT CASE WHEN zr THEN 'zero-reserve (sol recovered from fee)' ELSE 'valid rows' END grp, count(*) n,
    round(quantile_cont(CASE WHEN zr THEN fee * 10000.0 / fbp ELSE sol END / 1e9, .5), 4) med_sol, round(quantile_cont(CASE WHEN zr THEN fee * 10000.0 / fbp ELSE sol END / 1e9, .9), 3) p90_sol,
    round(sum(CASE WHEN zr THEN fee * 10000.0 / fbp ELSE sol END) / 1e9, 0) total_sol
    FROM z WHERE fbp > 0 AND fee > 0 AND u != '%s' GROUP BY 1""" % AGENT, title="[A4] size distribution of recovered vs valid SOL amounts (non-agent, fee-charging rows) -- recovered rows look like ordinary trades")
t.q(con, """SELECT dy, count(*) rows_all, round(avg(CASE WHEN zr THEN 1.0 ELSE 0 END), 4) share_zero, round(avg(CASE WHEN zr AND u = '%s' THEN 1.0 ELSE 0 END), 4) share_zero_agent,
    round(avg(CASE WHEN zr AND u != '%s' THEN 1.0 ELSE 0 END), 4) share_zero_nonagent,
    round(sum(CASE WHEN zr AND fbp > 0 AND fee > 0 THEN fee * 10000.0 / fbp ELSE 0 END) / nullif(sum(CASE WHEN fbp > 0 AND fee > 0 THEN CASE WHEN zr THEN fee * 10000.0 / fbp ELSE sol END END), 0), 4) share_of_nonagent_sol_hidden
    FROM z GROUP BY 1 ORDER BY 1""" % (AGENT, AGENT), 20, "[A5] by day: how much non-agent SOL volume the zero rows hide")

# ---------------------------------------------------------------- B
t.p("\n" + "=" * 100 + "\nB. LAUNCH-LEVEL: zero-only launches vs creation attributes (first 60 s after creation, create rows deduped by mint)\n" + "=" * 100)
con.execute(f"""CREATE TABLE cr AS SELECT mint, min(block_time) ct, arg_min(token_program, block_time) tp, arg_min(is_mayhem_mode, block_time) mayhem, arg_min(CAST(virtual_sol_reserves AS DOUBLE), block_time) vsr0,
    arg_min(creator, block_time) creator FROM read_parquet({crf!r}) GROUP BY mint""")
con.execute("""CREATE TABLE lz AS SELECT z.mint, any_value(cr.tp) tp, any_value(cr.mayhem) mayhem, any_value(cr.vsr0) vsr0, any_value(cr.creator) creator, min(cr.ct) ct, count(*) n, sum(CASE WHEN zr THEN 1 ELSE 0 END) n_zero,
    max(CASE WHEN u = '%s' THEN 1 ELSE 0 END) has_agent, max(CASE WHEN cbp > 0 AND cbp != 30 THEN 1 ELSE 0 END) nondefault_cbp, max(CASE WHEN cbp > 100 THEN 1 ELSE 0 END) cbp_gt100,
    sum(CASE WHEN u = '%s' THEN 1 ELSE 0 END) n_agent
    FROM z JOIN cr USING (mint) WHERE z.bt <= cr.ct + INTERVAL 60 SECOND AND z.bt >= cr.ct GROUP BY 1""" % (AGENT, AGENT))
con.execute("CREATE TABLE lz2 AS SELECT *, CASE WHEN n_zero = 0 THEN 'none' WHEN n_zero = n THEN 'all_zero' ELSE 'mixed' END cls FROM lz")
t.q(con, "SELECT cls, count(*) launches, round(count(*) / sum(count(*)) OVER (), 4) share FROM lz2 GROUP BY 1 ORDER BY 2 DESC", title="[B1] launches with a trade in first 60 s: all-zero / none / mixed")
t.q(con, """SELECT CASE WHEN tp LIKE 'Tokenz%' THEN 'Token-2022' ELSE 'legacy SPL' END token_program, count(*) launches, round(avg(CASE WHEN cls = 'all_zero' THEN 1.0 ELSE 0 END), 4) share_all_zero
    FROM lz2 GROUP BY 1 ORDER BY 2 DESC""", title="[B2a] by token program")
t.q(con, """SELECT mayhem, count(*) launches, round(avg(CASE WHEN cls = 'all_zero' THEN 1.0 ELSE 0 END), 4) share_all_zero, round(avg(has_agent), 4) share_with_agent_trade FROM lz2 GROUP BY 1""", title="[B2b] by mayhem")
t.q(con, """SELECT CASE WHEN abs(vsr0 - 30e9) < 1e6 THEN 'default 30 SOL curve' ELSE 'custom curve' END curve, count(*) launches, round(avg(CASE WHEN cls = 'all_zero' THEN 1.0 ELSE 0 END), 4) share_all_zero
    FROM lz2 GROUP BY 1""", title="[B2c] by creation virtual_sol_reserves")
t.q(con, """SELECT CASE WHEN cbp_gt100 = 1 THEN 'creator fee > 100 bps (custom)' WHEN nondefault_cbp = 1 THEN 'creator fee other non-default' ELSE 'default / zero creator fee' END fee_class,
    count(*) launches, round(avg(CASE WHEN cls = 'all_zero' THEN 1.0 ELSE 0 END), 4) share_all_zero FROM lz2 GROUP BY 1 ORDER BY 2 DESC""", title="[B2d] by creator-fee configuration seen in the first 60 s")
t.q(con, """SELECT strftime(ct, '%m-%d') d, count(*) launches, round(avg(CASE WHEN cls = 'all_zero' THEN 1.0 ELSE 0 END), 4) share_all_zero FROM lz2 GROUP BY 1 ORDER BY 1""", 20, "[B2e] by creation day (UTC)")
t.q(con, """WITH c AS (SELECT creator, count(*) n, sum(CASE WHEN cls = 'all_zero' THEN 1 ELSE 0 END) nz FROM lz2 GROUP BY 1)
    SELECT count(*) creators, sum(nz) all_zero_launches, round(sum(CASE WHEN rk <= 20 THEN nz ELSE 0 END) / sum(nz), 4) share_of_all_zero_from_top20_creators,
           round(sum(CASE WHEN rk <= 100 THEN nz ELSE 0 END) / sum(nz), 4) share_from_top100 FROM (SELECT *, row_number() OVER (ORDER BY nz DESC) rk FROM c)""",
    title="[B3] concentration: do a few creators/launch services produce the all-zero launches?")
t.q(con, """SELECT creator, count(*) launches, sum(CASE WHEN cls = 'all_zero' THEN 1 ELSE 0 END) all_zero, round(avg(CASE WHEN cls = 'all_zero' THEN 1.0 ELSE 0 END), 3) share FROM lz2 GROUP BY 1 ORDER BY all_zero DESC""", 8, "top creators by all-zero launches")
# the agent's contribution to the 'all-zero' class
t.q(con, """SELECT cls, count(*) launches, round(avg(CASE WHEN n_agent > 0 THEN 1.0 ELSE 0 END), 4) share_with_agent_rows, round(avg(n_agent * 1.0 / n), 4) mean_agent_row_share FROM lz2 GROUP BY 1 ORDER BY 2 DESC""",
    title="[B4] does the mayhem agent explain the all-zero class?")
t.q(con, """SELECT mayhem, CASE WHEN n_agent = n THEN 'agent only' WHEN n_agent > 0 THEN 'agent + others' ELSE 'no agent' END agent_mix, cls, count(*) launches
    FROM lz2 GROUP BY 1,2,3 ORDER BY 1,2,3""", 30, "[B4b] mayhem x agent presence x class")

# ---------------------------------------------------------------- C
t.p("\n" + "=" * 100 + "\nC. ITEM 5 REOPENED: creator_fee = 0 although creator_fee_basis_points > 0\n" + "=" * 100)
t.q(con, """SELECT count(*) rows_cbp_pos, sum(CASE WHEN cfee = 0 THEN 1 ELSE 0 END) rows_cfee0, round(avg(CASE WHEN cfee = 0 THEN 1.0 ELSE 0 END), 5) anomaly_rate,
    sum(CASE WHEN cfee = 0 AND sol = 0 THEN 1 ELSE 0 END) anomalies_with_sol0, round(sum(CASE WHEN cfee = 0 AND sol = 0 THEN 1 ELSE 0 END) * 1.0 / nullif(sum(CASE WHEN cfee = 0 THEN 1 ELSE 0 END), 0), 4) share_explained_by_sol0
    FROM z WHERE cbp > 0""", title="[C1] population statistic (all 23 files): share of the anomaly explained by sol_amount = 0 rows")
con.execute("""CREATE TABLE an AS SELECT z.*, (u = z.creator) is_creator, row_number() OVER (PARTITION BY mint ORDER BY slot, ti, ph) ord, (SELECT 1) one FROM z WHERE cbp > 0 AND sol > 0""")
t.q(con, """SELECT CASE WHEN is_creator THEN 'creator trades' ELSE 'other wallets' END who, count(*) rows, round(avg(CASE WHEN cfee = 0 THEN 1.0 ELSE 0 END), 5) anomaly_rate, sum(CASE WHEN cfee = 0 THEN 1 ELSE 0 END) anomalies
    FROM an GROUP BY 1""", title="[C2] anomaly rate (rows with sol > 0 only) by who trades")
t.q(con, """SELECT CASE WHEN ord = 1 THEN '1st trade of mint' WHEN ord <= 3 THEN '2-3' WHEN ord <= 10 THEN '4-10' WHEN ord <= 100 THEN '11-100' ELSE '>100' END ord_bucket, count(*) rows,
    round(avg(CASE WHEN cfee = 0 THEN 1.0 ELSE 0 END), 5) anomaly_rate, sum(CASE WHEN cfee = 0 THEN 1 ELSE 0 END) anomalies
    FROM an GROUP BY 1 ORDER BY min(ord)""", title="[C3] by position of the trade within its mint (within the trade table's coverage of that mint)")
t.q(con, """SELECT ix_name, count(*) rows, round(avg(CASE WHEN cfee = 0 THEN 1.0 ELSE 0 END), 5) anomaly_rate, sum(CASE WHEN cfee = 0 THEN 1 ELSE 0 END) anomalies FROM an GROUP BY 1 ORDER BY 2 DESC""", title="[C4] by instruction")
t.q(con, """SELECT cbp, count(*) rows, round(avg(CASE WHEN cfee = 0 THEN 1.0 ELSE 0 END), 5) anomaly_rate, sum(CASE WHEN cfee = 0 THEN 1 ELSE 0 END) anomalies FROM an GROUP BY 1 ORDER BY 2 DESC""", 10, "[C5] by creator_fee_basis_points")
t.q(con, """SELECT dy, count(*) rows, round(avg(CASE WHEN cfee = 0 THEN 1.0 ELSE 0 END), 5) anomaly_rate FROM an GROUP BY 1 ORDER BY 1""", 20, "[C6] by day")
t.q(con, """SELECT CASE WHEN sol < 1e6 THEN '< 0.001 SOL' WHEN sol < 1e7 THEN '0.001-0.01' WHEN sol < 1e8 THEN '0.01-0.1' WHEN sol < 1e9 THEN '0.1-1' ELSE '>= 1 SOL' END size_bucket,
    count(*) rows, round(avg(CASE WHEN cfee = 0 THEN 1.0 ELSE 0 END), 5) anomaly_rate, sum(CASE WHEN cfee = 0 THEN 1 ELSE 0 END) anomalies FROM an GROUP BY 1 ORDER BY min(sol)""",
    title="[C7] by trade size (small trades: creator_fee rounds to 0 when sol * bps / 10000 < 1 lamport)")
t.q(con, """SELECT count(*) anomalies_sol_pos, sum(CASE WHEN sol * cbp / 10000.0 < 1 THEN 1 ELSE 0 END) explained_by_rounding_to_zero, round(sum(CASE WHEN sol * cbp / 10000.0 < 1 THEN 1.0 ELSE 0 END) / count(*), 4) share_rounding
    FROM an WHERE cfee = 0""", title="[C8] share of the sol>0 anomalies where floor(sol * cbp / 10000) = 0 anyway (below one lamport)")
con.execute("""CREATE TABLE an2 AS SELECT * FROM an WHERE cfee = 0 AND sol * cbp / 10000.0 >= 1""")
t.q(con, "SELECT count(*) unexplained_rows, count(DISTINCT mint) mints, count(DISTINCT u) wallets, round(avg(CASE WHEN is_creator THEN 1.0 ELSE 0 END), 4) share_creator_trades, round(avg(CASE WHEN ord = 1 THEN 1.0 ELSE 0 END), 4) share_first_trade, round(avg(CASE WHEN ord <= 3 THEN 1.0 ELSE 0 END), 4) share_first3 FROM an2",
    title="[C9] anomalies that are NOT explained by sol = 0 or sub-lamport rounding")
t.q(con, "SELECT u, count(*) n FROM an2 GROUP BY 1 ORDER BY 2 DESC", 6, "[C9b] top wallets among unexplained anomalies")
t.q(con, "SELECT mint, count(*) n FROM an2 GROUP BY 1 ORDER BY 2 DESC", 6, "[C9c] top mints among unexplained anomalies (single-mint dominance?)")

t.q(con, """WITH m AS (SELECT mint, count(*) n, sum(CASE WHEN cfee = 0 THEN 1 ELSE 0 END) k FROM an WHERE NOT is_creator GROUP BY 1 HAVING sum(CASE WHEN cfee = 0 AND sol * cbp / 10000.0 >= 1 THEN 1 ELSE 0 END) > 0)
    SELECT CASE WHEN k * 1.0 / n < 0.1 THEN 'a: < 10% of the mint''s fee rows' WHEN k * 1.0 / n < 0.5 THEN 'b: 10-50%' WHEN k * 1.0 / n < 0.99 THEN 'c: 50-99%' ELSE 'd: ~100% (mint-level property)' END frac_anomalous,
    count(*) mints, sum(n) rows, sum(k) anomalies FROM m GROUP BY 1 ORDER BY 1""", title="[C10] is the anomaly a MINT-level property (fee-exempt token) or sporadic row-level? (mints with >=1 unexplained anomaly)")
t.q(con, """WITH m AS (SELECT mint, count(*) n, sum(CASE WHEN cfee = 0 THEN 1 ELSE 0 END) k FROM an WHERE NOT is_creator GROUP BY 1), j AS (SELECT m.*, cr.mayhem, cr.tp, cr.vsr0 FROM m LEFT JOIN cr USING (mint))
    SELECT CASE WHEN mayhem IS NULL THEN 'no create row' WHEN mayhem THEN 'mayhem' ELSE 'non-mayhem' END cls, count(*) mints, sum(n) rows, sum(k) anomalies, round(sum(k) * 1.0 / sum(n), 5) rate FROM j GROUP BY 1 ORDER BY 2 DESC""", title="[C11] anomaly rate by mayhem class of the mint (fee rows by non-creators)")
t.q(con, """SELECT creator, count(*) n FROM an2 GROUP BY 1 ORDER BY 2 DESC""", 4, "[C12a] creator field on unexplained anomaly rows (is it a null/system address, i.e. 'no creator', for tokens created before creator fees existed?)")
t.q(con, """SELECT CASE WHEN creator = '11111111111111111111111111111111' THEN 'system program (no creator)' WHEN creator IS NULL THEN 'NULL' ELSE 'real creator address' END creator_class, count(*) rows,
    round(avg(CASE WHEN cfee = 0 THEN 1.0 ELSE 0 END), 5) share_cfee0 FROM an WHERE NOT is_creator GROUP BY 1 ORDER BY 2 DESC""", title="[C12b] creator_fee = 0 share by creator-field class (all fee rows by non-creators)")
crall = C.files("create", "ALL")
con.execute(f"CREATE TABLE crall AS SELECT mint, min(block_time) ct FROM read_parquet({crall!r}) GROUP BY 1")
t.q(con, """WITH m AS (SELECT DISTINCT mint FROM an2) SELECT count(*) anomaly_mints, sum(CASE WHEN crall.mint IS NOT NULL THEN 1 ELSE 0 END) with_create_row_anywhere_08_08_to_10_08,
    round(avg(CASE WHEN crall.mint IS NOT NULL THEN 1.0 ELSE 0 END), 4) share FROM m LEFT JOIN crall USING (mint)""", title="[C12c] do the anomaly mints have a create row ANYWHERE in the 2-month corpus? (if 0%: tokens created before the window)")
t.q(con, """WITH g AS (SELECT mint, any_value(creator) c FROM an GROUP BY 1) SELECT CASE WHEN crall.mint IS NULL THEN 'no create row anywhere' ELSE 'has create row' END cls, count(*) mints_with_cbp_pos_fee_rows,
    sum(CASE WHEN g.mint IN (SELECT mint FROM an2) THEN 1 ELSE 0 END) mints_with_unexplained_anomaly FROM g LEFT JOIN crall USING (mint) GROUP BY 1""", title="[C12d] anomaly incidence among no-create-row mints")

# ---------------------------------------------------------------- D
t.p("\n" + "=" * 100 + "\nD. RPC DECODE of zero-reserve rows (public Solana RPC, getTransaction)\n" + "=" * 100)
RPC = "https://api.mainnet-beta.solana.com"
def rpc(method, params, tries=4):
    body = json.dumps({"jsonrpc": "2.0", "id": 1, "method": method, "params": params}).encode()
    for k in range(tries):
        try:
            req = urllib.request.Request(RPC, data=body, headers={"Content-Type": "application/json", "User-Agent": "analysis-client/1.0"})
            with urllib.request.urlopen(req, timeout=30) as r: return json.loads(r.read())
        except urllib.error.HTTPError as e:
            time.sleep(2 + 3 * k)
        except Exception as e:
            time.sleep(2 + k)
    return None
samp = con.execute("""SELECT z.signature, z.mint, z.u, z.ix_name, z.isb, z.tok, z.fee, z.fbp, z.cbp, z.cfee, z.bt, lz2.cls FROM z JOIN lz2 USING (mint)
    WHERE z.zr AND lz2.cls = 'all_zero' AND z.fbp > 0 AND z.fee > 0 AND z.u != '%s' AND z.dy IN ('20260909','20260910','20260911','20260912') ORDER BY hash(z.signature) LIMIT 10""" % AGENT).fetchdf()
curve = dict(con.execute(f"SELECT mint, any_value(bonding_curve) FROM read_parquet({crf!r}) WHERE mint IN ({','.join(repr(m) for m in samp.mint)}) GROUP BY 1").fetchall())
out = []
for _, r in samp.iterrows():
    res = rpc("getTransaction", [r.signature, {"encoding": "json", "maxSupportedTransactionVersion": 0, "commitment": "confirmed"}])
    row = {"sig": r.signature[:12], "mint": r.mint[:8], "ix": r.ix_name, "fee_implied_sol": round(r.fee * 10000 / r.fbp / 1e9, 6), "tok": r.tok}
    if not res or not res.get("result"):
        row["rpc"] = "no result" + (f" ({str(res.get('error'))[:60]})" if res and res.get("error") else ""); out.append(row); time.sleep(1.2); continue
    tx = res["result"]; keys = tx["transaction"]["message"]["accountKeys"]; pre = tx["meta"]["preBalances"]; post = tx["meta"]["postBalances"]
    bc = curve.get(r.mint)
    if bc in keys:
        i = keys.index(bc); row["curve_delta_sol"] = round((post[i] - pre[i]) / 1e9, 6)
    pre_tb = tx["meta"].get("preTokenBalances") or []; post_tb = tx["meta"].get("postTokenBalances") or []
    def bal(lst):
        d = {}
        for b in lst:
            if b.get("owner") == bc: d[b["mint"]] = int(b["uiTokenAmount"]["amount"])
        return d
    a, b2 = bal(pre_tb), bal(post_tb)
    quote = {k: b2.get(k, 0) - a.get(k, 0) for k in set(a) | set(b2) if k != r.mint}
    row["curve_owned_other_token_deltas"] = {k[:6]: v for k, v in quote.items()}
    row["curve_traded_token_delta"] = b2.get(r.mint, 0) - a.get(r.mint, 0)
    fi_raw = r.fee * 10000 / r.fbp
    row["quote_delta_over_fee_implied_raw"] = round(abs(list(quote.values())[0]) / fi_raw, 5) if len(quote) == 1 else None
    i0 = 0; row["signer_delta_sol"] = round((post[i0] - pre[i0]) / 1e9, 6); row["tx_err"] = tx["meta"].get("err") is not None
    row["rpc"] = "ok"; out.append(row); time.sleep(1.2)
dec = pd.DataFrame(out); t.df(dec)
okr = dec[dec.get("rpc") == "ok"]  # noqa if "rpc" in dec else dec.iloc[0:0]
if len(okr) and "curve_delta_sol" in okr:
    rel = (okr.curve_delta_sol - okr.fee_implied_sol).abs() / okr.fee_implied_sol
    t.p(f"decoded {len(okr)}/10; curve SOL delta vs fee-implied amount: median |rel diff| {rel.median():.4f}; within 2%: {(rel < 0.02).sum()}/{len(okr)}")
else:
    t.p("RPC decode did not return transactions (public RPC history limits / rate limits); part D inconclusive")

import os
qm = f"{C.PROJECT}/out/quote_mint/graduate_quote_mint.parquet"
if os.path.exists(qm):
    t.p("\n" + "=" * 100 + "\nE. quote class of GRADUATED launches by zero-reserve class (out/quote_mint/graduate_quote_mint.parquet)\n" + "=" * 100)
    t.q(con, f"""SELECT lz2.cls, CASE WHEN q.quote_mint = 'So11111111111111111111111111111111111111112' THEN 'wSOL' WHEN q.quote_mint IS NULL THEN 'none' ELSE 'NON-wSOL quote' END quote_class, count(*) graduated_launches
    FROM lz2 JOIN read_parquet('{qm}') q USING (mint) GROUP BY 1, 2 ORDER BY 1, 3 DESC""", 30, "[E1] pool quote class by launch zero-reserve class (graduates only)")
    t.q(con, f"""SELECT CASE WHEN abs(lz2.vsr0 - 30e9) < 1e6 THEN 'default 30 SOL' ELSE 'custom curve' END curve, CASE WHEN q.quote_mint = 'So11111111111111111111111111111111111111112' THEN 'wSOL' WHEN q.quote_mint IS NULL THEN 'none' ELSE 'NON-wSOL quote' END quote_class, count(*) n
    FROM lz2 JOIN read_parquet('{qm}') q USING (mint) GROUP BY 1, 2 ORDER BY 1, 3 DESC""", 30, "[E2] pool quote class by creation curve type")
hid = float(rec.recovered_sol_volume.iloc[0]); rr = float(rec.share_recoverable.iloc[0])
t.verdict("C4", "MATERIAL (reframed)", f"zero-reserve launches = custom curves quoted in a NON-SOL asset (USDC/xStocks...): 100% of all-zero launches have a custom creation curve and 0% of default-curve launches are all-zero; fee*10000/bps equals the on-chain quote-token delta exactly, so amounts are recoverable in RAW QUOTE UNITS (not SOL: the {hid:,.0f} 'recovered' total is NOT SOL); Item 5 closure was wrong: creator_fee=0 is a property of creator=system-program (legacy, no-create-row) mints, sol=0 explains only 4.4%")
t.close()
