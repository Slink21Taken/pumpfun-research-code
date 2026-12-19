#!/usr/bin/env python3
"""
val04_concentration_agent.py -- S5 / X8: (a) mayhem 'extreme repeat-buyer concentration' is the platform agent, (b) normal pump launches show no excess top-1 concentration beyond buy-size dispersion.
SIMPLE version of imp22: pump.fun only (no Meteora/Raydium: program table exists only for Oct), first 10 buys per launch (dedup, buy% rows, ordering slot/tx_index/payload_hash), launches created in the cohort window.
Exchangeable null: replace each launch's 10 buy sizes by i.i.d. draws from the group's pooled sizes (wallet pattern kept) -> top-1 SOL share; excess = observed - null (mean over 3 draws).
Groups: normal, mayhem, mayhem WITHOUT the agent (agent buys removed before taking the first 10).  Sep reference (imp22, window 09-09 12:00 -> 09-12 09:14): normal -0.012, mayhem -0.204, mayhem-no-agent +0.013; reach-10 26.9% / 68.4% / 34.3%.
Pre-declared rule: stayed if the excess is within +-0.03 of the SEP value of the SAME script (same window rule as val01) and the mayhem-minus-no-agent gap keeps its sign.   Output: out/validation/val04_concentration_agent.txt
"""
import sys; sys.path.insert(0, "./validation_diag")
import val_common as V, pandas as pd, numpy as np
t = V.Tee("val04_concentration_agent"); con = V.connect("8GB", 8); rng = np.random.default_rng(11); K = 10; rows = []
def top1(codes, sizes):
    L = codes.shape[0]; acc = np.zeros((L, K)); np.add.at(acc, (np.repeat(np.arange(L), K), codes.ravel()), sizes.ravel()); return acc.max(1) / acc.sum(1)
for lab in V.LABELS:
    W0, W1 = V.WINDOWS[lab]; CE = V.cohort_end(lab); trf = V.win_files(con, "trade", lab, t1=pd.Timestamp(CE) + pd.Timedelta(hours=6)); crf = V.tfiles("create", lab)
    for tb in ("cre", "b0"): con.execute(f"DROP TABLE IF EXISTS {tb}")
    con.execute(f"""CREATE TABLE cre AS SELECT mint, min(block_time) ct, bool_or(is_mayhem_mode) is_may FROM read_parquet({crf!r}) WHERE block_time >= TIMESTAMPTZ '{W0}' AND block_time <= TIMESTAMPTZ '{CE}' GROUP BY 1""")
    con.execute(f"""CREATE TABLE b0 AS SELECT * FROM (SELECT c.mint, c.is_may, t.trade_user u, CAST(t.sol_amount AS DOUBLE) sol, (t.trade_user = '{V.AGENT}') is_agent, t.slot, coalesce(t.tx_index, 0) txi, t.payload_hash ph,
        row_number() OVER (PARTITION BY t.payload_hash ORDER BY t.block_time) dd FROM read_parquet({trf!r}) t JOIN cre c ON c.mint = t.mint AND t.block_time >= c.ct AND t.block_time <= c.ct + INTERVAL 6 HOUR
        WHERE t.ix_name LIKE 'buy%' AND t.sol_amount > 0) WHERE dd = 1""")
    n_l = con.execute("SELECT count(*), avg(is_may::int) FROM cre").fetchall()[0]
    for grp, filt, may in (("normal", "NOT is_may", False), ("mayhem", "is_may", True), ("mayhem_no_agent", "is_may AND NOT is_agent", True)):
        d = con.execute(f"""SELECT mint, u, sol FROM (SELECT mint, u, sol, row_number() OVER (PARTITION BY mint ORDER BY slot, txi, ph) rn FROM b0 WHERE {filt}) WHERE rn <= {K} ORDER BY mint, rn""").fetchdf()
        n_launch = n_l[0] * ((1 - n_l[1]) if grp == "normal" else n_l[1])
        cnt = d.groupby("mint").size(); full = cnt[cnt == K].index; d = d[d.mint.isin(full)]
        if len(full) < 200: rows.append(dict(window=lab, group=grp, launches_reach10=len(full))); continue
        codes = pd.factorize(d.u.astype(str) + "|" + d.mint.astype(str))[0]; per = pd.Series(codes).groupby(d.mint.values).transform(lambda x: pd.factorize(x)[0]).values.reshape(-1, K)
        sizes = d.sol.values.reshape(-1, K); obs = top1(per, sizes); pool = d.sol.values; nulls = [top1(per, rng.choice(pool, size=sizes.shape)) for _ in range(3)]
        ex = obs - np.mean(nulls, axis=0); rows.append(dict(window=lab, group=grp, launches=int(n_launch), launches_reach10=len(full), reach10=len(full) / n_launch, top1_obs=obs.mean(), top1_null=np.mean(nulls), excess=ex.mean(),
                                                           excess_se=ex.std() / np.sqrt(len(ex)), median_distinct_buyers=float(np.median([len(set(x)) for x in per[: min(len(per), 20000)]]))))
    t.p(f"{lab}: cohort launches {n_l[0]:,}, mayhem share {n_l[1]:.1%}")
T = pd.DataFrame(rows); t.p("\n" + "=" * 120 + "\nFIRST-10-BUYS TOP-1 SOL SHARE vs EXCHANGEABLE NULL (excess = observed - null)\n" + "=" * 120); t.df(T)
x = T.set_index(["window", "group"]); out = []
for lab in ("AUG", "OCT"):
    for g in ("normal", "mayhem", "mayhem_no_agent"):
        try: d = x.loc[(lab, g), "excess"] - x.loc[("SEP", g), "excess"]; out.append(f"{lab} {g}: excess {x.loc[(lab, g), 'excess']:+.3f} vs SEP {x.loc[('SEP', g), 'excess']:+.3f} -> {'stayed' if abs(d) <= 0.03 else 'DRIFTED'}")
        except Exception: pass
    try: gap = x.loc[(lab, "mayhem"), "excess"] - x.loc[(lab, "mayhem_no_agent"), "excess"]; out.append(f"{lab} mayhem minus no-agent gap {gap:+.3f} (SEP {x.loc[('SEP','mayhem'),'excess'] - x.loc[('SEP','mayhem_no_agent'),'excess']:+.3f})")
    except Exception: pass
for o in out: t.p("  " + o)
t.verdict("val04", f"{sum('DRIFTED' in o for o in out)} of {sum('->' in o for o in out)} excess comparisons drifted", "; ".join(out))
T.to_csv(f"{V.OUT}/val04_concentration_agent.csv", index=False); t.close()
