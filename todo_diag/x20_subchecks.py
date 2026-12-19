#!/usr/bin/env python3
"""x20_subchecks.py -- X20 'smaller propagation gaps' (PREREG Part D): five sub-checks, each MATERIAL iff a headline changes by > 5% relative.
 (a) #7 metadata-host counts and #13 reserve-triple counts: raw create rows vs create deduped by mint (one SEP create file for #7 as in the log; the first August file for #13)
 (b) creator_past_tokens (creator-history state): the pipeline is NOT in the project -> the inflation of a 'number of earlier creates by the same creator' feature under raw vs deduped counting is measured on SEP (a bound, not an audit)
 (c) null-tx_index rows inside the first 60 s of a launch: share of launches affected and share whose first trade user changes when NULLs are ordered first (as 0) vs last
 (d) creator != tx_signer: share of creates, and the effect on creator-keyed units (distinct units, industrial units with >= 20 mints)
 (e) #16 'trickle after death' examples (num2.run_idea_16 on the first August trade file, as in the log) vs zero-reserve launches
Output out/todo/x20_subchecks.txt"""
import sys, glob, time, re
sys.path.insert(0, ".")
import numpy as np, pandas as pd, duckdb
import num2
PROJ = "."
ROOT = glob.glob(f"{PROJ}/hf_cache/datasets--Slinky21--Pumpfun_v2_dataset/snapshots/*/p01_2026-08_to_2026-11")[0]
LOG = open(f"{PROJ}/out/todo/x20_subchecks.txt", "w")
def P(*a):
    s = " ".join(str(x) for x in a); print(s, flush=True); LOG.write(s + "\n"); LOG.flush()
con = duckdb.connect(); con.execute("SET TimeZone='UTC'; SET memory_limit='4GB'; SET threads=4; SET temp_directory='./duckdb_tmp'; SET preserve_insertion_order=false")
sepc = sorted(glob.glob(f"{ROOT}/2026-09_d01-12/create/*.parquet")); sept = sorted(glob.glob(f"{ROOT}/2026-09_d01-12/trade/*.parquet"))
augc = sorted(glob.glob(f"{ROOT}/2026-08_d01-12/create/*.parquet")); augt = sorted(glob.glob(f"{ROOT}/2026-08_d01-12/trade/*.parquet"))
P(f"# x20_subchecks {time.strftime('%Y-%m-%d %H:%M:%S UTC', time.gmtime())}")
# ---------------- (a)
P("\n(a) #7 metadata hosts / #13 reserve triples: raw vs deduped create rows")
for f in sepc[:3]: P(f"   SEP create file {f.split('/')[-1]}: rows {con.execute(f'select count(*) from read_parquet(\'{f}\')').fetchone()[0]:,}, distinct mint {con.execute(f'select count(distinct mint) from read_parquet(\'{f}\')').fetchone()[0]:,}")
f7 = next((f for f in augc if con.execute(f"select count(distinct mint) from read_parquet('{f}')").fetchone()[0] == 43699), None); assert f7, "the #7 file (43,699 mints) was not found among the August create files"
P(f"   file used for #7 (the one create file with 43,699 distinct mints, as in the log): {f7.split('/')[-1]}  [first run used a SEP file by fallback -- kept as x20_subchecks_first_run.txt; this is a labelled correction]")
H = """SELECT regexp_extract(uri, '^https?://([^/]+)', 1) host, count(*) tokens, count(DISTINCT creator) creators FROM {src} WHERE uri IS NOT NULL GROUP BY 1 ORDER BY tokens DESC LIMIT 6"""
raw = con.execute(H.format(src=f"read_parquet('{f7}')")).df(); dd = con.execute(H.format(src=f"(SELECT DISTINCT ON (mint) * FROM read_parquet('{f7}'))")).df()
m = raw.merge(dd, on="host", suffixes=("_raw", "_dedup")); m["tokens_chg"] = m.tokens_dedup / m.tokens_raw - 1; m["creators_chg"] = m.creators_dedup / m.creators_raw - 1
tr = con.execute(f"select count(*) from read_parquet('{f7}')").fetchone()[0]; td = con.execute(f"select count(distinct mint) from read_parquet('{f7}')").fetchone()[0]
m["share_raw"] = m.tokens_raw / tr; m["share_dedup"] = m.tokens_dedup / td; m["share_chg"] = m.share_dedup / m.share_raw - 1
P(m.round(4).to_string(index=False)); P(f"   #7 headline counts: max |relative change| of top-6 host token counts {m.tokens_chg.abs().max():.3%}; of creator counts {m.creators_chg.abs().max():.3%}; of shares {m.share_chg.abs().max():.3%}  -> counts MATERIAL iff > 5%: {m.tokens_chg.abs().max() > .05}; shares MATERIAL: {m.share_chg.abs().max() > .05}")
T = """SELECT virtual_sol_reserves vsr, virtual_token_reserves vtr, real_token_reserves rtr, count(*) n FROM {src} GROUP BY ALL ORDER BY n DESC LIMIT 5"""
f13 = augc[0]; r13 = con.execute(T.format(src=f"read_parquet('{f13}')")).df(); d13 = con.execute(T.format(src=f"(SELECT DISTINCT ON (mint) * FROM read_parquet('{f13}'))")).df()
n13r = con.execute(f"select count(*) from read_parquet('{f13}')").fetchone()[0]; n13d = con.execute(f"select count(distinct mint) from read_parquet('{f13}')").fetchone()[0]
j = r13.merge(d13, on=["vsr", "vtr", "rtr"], suffixes=("_raw", "_dedup"), how="outer").fillna(0); j["count_chg"] = j.n_dedup / j.n_raw.replace(0, np.nan) - 1; j["share_raw"] = j.n_raw / n13r; j["share_dedup"] = j.n_dedup / n13d
P(f"   #13 first August file {f13.split('/')[-1]}: rows {n13r:,}, distinct mints {n13d:,} (duplicate share {1 - n13d / n13r:.2%}); top triples raw vs dedup:"); P(j.round(4).to_string(index=False))
P(f"   #13 headline (top-triple count / share): count change {j.count_chg.iloc[0]:+.2%}, share change {j.share_dedup.iloc[0] / j.share_raw.iloc[0] - 1:+.2%} -> counts MATERIAL iff > 5%: {abs(j.count_chg.iloc[0]) > .05}")
# ---------------- (b)
P("\n(b) creator_past_tokens (pipeline not in the project -> bound only): SEP, number of EARLIER creates by the same creator, raw rows vs deduped by mint")
con.execute(f"CREATE TABLE cr AS SELECT mint, creator, block_time, tx_index, payload_hash FROM read_parquet({sepc!r})")
con.execute("CREATE TABLE crd AS SELECT * FROM (SELECT *, row_number() OVER (PARTITION BY mint ORDER BY block_time, payload_hash) rn FROM cr) WHERE rn = 1")
b = con.execute("""WITH r AS (SELECT creator, count(*) - 1 prior_raw_max FROM cr GROUP BY 1), d AS (SELECT creator, count(*) - 1 prior_dedup_max FROM crd GROUP BY 1)
   SELECT count(*) creators, avg(prior_raw_max) mean_raw, avg(prior_dedup_max) mean_dedup, avg(prior_raw_max) / avg(prior_dedup_max) - 1 rel_mean, avg((prior_raw_max != prior_dedup_max)::INT) share_creators_changed FROM r JOIN d USING (creator)""").fetchone()
P(f"   creators {b[0]:,}; mean 'creates before the last one' raw {b[1]:.3f} vs deduped {b[2]:.3f} (relative inflation {b[3]:+.2%}); share of creators whose count differs {b[4]:.2%}")
w = con.execute("""WITH x AS (SELECT creator, block_time, row_number() OVER (PARTITION BY creator ORDER BY block_time, payload_hash) - 1 pr FROM cr), y AS (SELECT creator, block_time, row_number() OVER (PARTITION BY creator ORDER BY block_time) - 1 pd FROM crd)
   SELECT avg(x.pr) mean_raw_per_row, (SELECT avg(pd) FROM y) mean_dedup_per_row FROM x""").fetchone()
P(f"   per create row: mean prior count raw {w[0]:.3f} vs dedup {w[1]:.3f} (relative {w[0] / w[1] - 1:+.2%}) -> a feature built from raw rows is inflated by this; MATERIAL (> 5%): {abs(w[0] / w[1] - 1) > .05}.  The original pipeline cannot be audited here (not in the project).")
# ---------------- (c)
P("\n(c) null tx_index in the first 60 s of a launch (SEP)")
con.execute(f"""CREATE TABLE tr AS SELECT * FROM (SELECT t.mint, t.trade_user u, t.slot, t.tx_index ti, t.block_time bt, t.creator, c.ct, row_number() OVER (PARTITION BY t.payload_hash ORDER BY t.block_time) rn
   FROM read_parquet({sept!r}) t JOIN (SELECT mint, min(block_time) ct FROM cr GROUP BY 1) c ON c.mint = t.mint WHERE t.block_time <= c.ct + INTERVAL 60 SECOND) WHERE rn = 1""")
c = con.execute("""SELECT count(DISTINCT mint) launches, count(DISTINCT mint) FILTER (WHERE ti IS NULL) with_null, count(*) rows, sum((ti IS NULL)::INT) null_rows FROM tr""").fetchone()
P(f"   launches with trades in the first 60 s {c[0]:,}; with >= 1 NULL tx_index row {c[1]:,} ({c[1] / c[0]:.3%}); rows {c[2]:,}, NULL rows {c[3]:,} ({c[3] / c[2]:.4%})")
o = con.execute("""WITH a AS (SELECT mint, arg_min(u, (slot, coalesce(ti, 0), bt)) f0 FROM tr GROUP BY 1), b AS (SELECT mint, arg_min(u, (slot, coalesce(ti, 2147483647), bt)) f1 FROM tr GROUP BY 1), cc AS (SELECT mint, any_value(creator) cr FROM tr GROUP BY 1)
   SELECT count(*) n, avg((f0 != f1)::INT) share_first_trader_differs, avg((f0 = cr)::INT) first_is_creator_rule0, avg((f1 = cr)::INT) first_is_creator_rule1 FROM a JOIN b USING (mint) JOIN cc USING (mint)""").fetchone()
P(f"   first trader identity under 'NULL = 0' vs 'NULL last': differs for {o[1]:.4%} of {o[0]:,} launches; 'first trader is the creator' {o[2]:.4%} vs {o[3]:.4%} (relative change {o[3] / o[2] - 1:+.4%}) -> MATERIAL (> 5%): {abs(o[3] / o[2] - 1) > .05}")
# ---------------- (d)
P("\n(d) creator != tx_signer (SEP, deduped by mint)")
d = con.execute(f"""CREATE TABLE cx AS SELECT mint, any_value(creator) creator, any_value(tx_signer) tx_signer FROM read_parquet({sepc!r}) GROUP BY 1""")
x = con.execute("SELECT count(*) n, avg((creator != tx_signer)::INT) share_diff, count(DISTINCT creator) uc, count(DISTINCT tx_signer) us FROM cx").fetchone()
ic = con.execute("SELECT count(*) FROM (SELECT creator FROM cx GROUP BY 1 HAVING count(*) >= 20)").fetchone()[0]; isg = con.execute("SELECT count(*) FROM (SELECT tx_signer FROM cx GROUP BY 1 HAVING count(*) >= 20)").fetchone()[0]
mc = con.execute("SELECT sum(c) FROM (SELECT count(*) c FROM cx GROUP BY creator HAVING count(*) >= 20)").fetchone()[0]; ms = con.execute("SELECT sum(c) FROM (SELECT count(*) c FROM cx GROUP BY tx_signer HAVING count(*) >= 20)").fetchone()[0]
P(f"   creates {x[0]:,}; creator != tx_signer {x[1]:.2%}; distinct creators {x[2]:,} vs distinct tx_signers {x[3]:,} ({x[3] / x[2] - 1:+.2%}); industrial units (>= 20 mints) by creator {ic:,} vs by tx_signer {isg:,} ({isg / ic - 1:+.2%}); mints covered by industrial units {mc / x[0]:.2%} vs {ms / x[0]:.2%} ({ms / mc - 1:+.2%}) -> MATERIAL (> 5%): {abs(isg / ic - 1) > .05 or abs(ms / mc - 1) > .05}")
# ---------------- (e)
P("\n(e) #16 'trickle after death' examples vs zero-reserve launches (num2.run_idea_16 on the first August trade file, as in the log)")
import io, contextlib
buf = io.StringIO()
with contextlib.redirect_stdout(buf): df = num2.run_idea_16(con, [augt[0]])
P(f"   run_idea_16 returned {len(df)} rows; first logged: DH74kvaSQPeR2... trickle 91,341 s -> got top row {df.mint.iloc[0][:14]}... {int(df.trickle_seconds_after_death.iloc[0]):,} s; top-8 prefixes {[m_[:8] for m_ in df.mint.head(8)]}")
con.register("fl", df[["mint", "last_reserve_change_ts", "last_trade_ts_any", "trickle_seconds_after_death"]])
z = con.execute(f"""WITH t AS (SELECT t.mint, t.block_time, t.virtual_sol_reserves, t.real_token_reserves, f.last_reserve_change_ts, f.trickle_seconds_after_death FROM read_parquet('{augt[0]}') t JOIN fl f USING (mint))
   SELECT mint, any_value(trickle_seconds_after_death) trickle_s, count(*) rows_all, sum((virtual_sol_reserves = 0)::INT) zero_rows, sum((block_time > last_reserve_change_ts)::INT) rows_after, sum((block_time > last_reserve_change_ts AND virtual_sol_reserves = 0)::INT) zero_rows_after,
      sum((block_time >= last_reserve_change_ts AND block_time < last_reserve_change_ts + INTERVAL 1 SECOND AND virtual_sol_reserves = 0)::INT) zero_at_change FROM t GROUP BY 1 ORDER BY trickle_s DESC""").df()
z["share_zero_after"] = z.zero_rows_after / z.rows_after.replace(0, np.nan); z["flag_zero_reserve"] = (z.share_zero_after >= 0.5) | (z.zero_at_change > 0)
P(z.round(3).head(12).to_string(index=False)); fz = z.flag_zero_reserve.mean()
P(f"   flagged launches that are zero-reserve launches (>= 50% of the post-'death' rows have virtual_sol_reserves = 0, or the 'change' row itself is a zero row): {int(z.flag_zero_reserve.sum())} of {len(z)} = {fz:.1%}; among the 8 longest: {int(z.head(8).flag_zero_reserve.sum())} -> the #16 headline 'trickle >> after death' is " + ("an ARTEFACT of zero-reserve rows (MATERIAL)" if fz >= 0.5 or int(z.head(8).flag_zero_reserve.sum()) >= 4 else "NOT mainly zero-reserve rows"))
LOG.close()
