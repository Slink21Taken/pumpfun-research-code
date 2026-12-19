#!/usr/bin/env python3
"""td2_p1.py -- C26 / C27 / C1(1): P1's E2 without own-token positions and positions entered <= 10 s after creation; behaviour classes of the 500 wallets (extended_validation.txt 21.3). E1 under the same exclusions is in mv2_winrate.py (M10)."""
from mv_lib import *; import ast, math
src = open(f"{L.PROJ}/todo_diag/pred1_run.py").read(); tr = ast.parse(src); exec(compile(ast.Module([n for n in tr.body if isinstance(n, ast.FunctionDef) and n.name in ("trimmed_pooled", "e2_compare")], []), "pred1_run", "exec"))   # the original E2 functions, unchanged
c = L.connect(); c.execute("SET memory_limit='2GB'"); c.execute("SET threads=2"); P = L.Log(f"{O}/td2_p1.txt"); T = pd.read_csv(f"{L.PROJ}/out/todo/pred1_frozen_list.csv"); C = pd.read_csv(f"{L.PROJ}/out/todo/pred1_control_draws.csv"); P("list", T.shape, T.columns.tolist(), "controls", C.shape, C.columns.tolist())
uc = [x for x in T.columns if T[x].astype(str).str.len().median() > 40][0]; top = list(T[uc]); dr = {}
cu = [x for x in C.columns if C[x].astype(str).str.len().median() > 40]; dc = [x for x in C.columns if x not in cu and C[x].nunique() == 5]
dr = {i: list(C[x]) for i, x in enumerate(cu)} if len(cu) >= 5 else {i: list(g[cu[-1]]) for i, (_, g) in enumerate(C.groupby(dc[0]))}; P("draws", {k: len(v) for k, v in dr.items()})
W = {"NEW1": ("2026-09-21 00:00:00+00", "2026-09-25 22:00:00+00"), "B08": ("2026-09-13 00:00:00+00", "2026-09-17 22:00:00+00"), "OCT2": ("2026-10-06 03:28:06+00", "2026-10-08 03:30:05+00")}
al = pd.DataFrame({"u": sorted(set(top) | {x for v in dr.values() for x in v})}); c.register("alv", al); c.execute("CREATE TABLE al AS SELECT * FROM alv"); ok = {}; K = []
for w, (a, z) in W.items():
    fs = L.files("trade", a, z)
    p = c.execute(f"""WITH t AS (SELECT DISTINCT ON (payload_hash) * FROM read_parquet({fs!r}) WHERE block_time BETWEEN TIMESTAMPTZ '{a}' AND TIMESTAMPTZ '{z}' AND trade_user IN (SELECT u FROM al) AND virtual_sol_reserves > 0 AND (ix_name LIKE 'buy%' OR ix_name = 'sell'))
      SELECT t.trade_user u, t.mint, sum(token_amount::DOUBLE) FILTER (ix_name LIKE 'buy%') bt, sum(sol_amount::DOUBLE + fee::DOUBLE + creator_fee::DOUBLE) FILTER (ix_name LIKE 'buy%') bc, coalesce(sum(token_amount::DOUBLE) FILTER (ix_name = 'sell'), 0) st,
        coalesce(sum(sol_amount::DOUBLE - fee::DOUBLE - creator_fee::DOUBLE) FILTER (ix_name = 'sell'), 0) sp, min(epoch(t.block_time) - epoch(l.ct)) FILTER (ix_name LIKE 'buy%') age, any_value(coalesce(l.creator = t.trade_user, false)) own, max(epoch(t.block_time)) FILTER (ix_name = 'sell') - min(epoch(t.block_time)) FILTER (ix_name LIKE 'buy%') hold
      FROM t LEFT JOIN '{O}/launch.parquet' l USING (mint) GROUP BY 1, 2 HAVING sum(token_amount::DOUBLE) FILTER (ix_name LIKE 'buy%') > 0""").df(); c.execute("SELECT 1").fetchall()
    cl = np.minimum(1, p.st / p.bt); p["cc"] = p.bc * cl; p["pnl"] = p.sp * np.minimum(1, p.bt / np.maximum(p.st, 1e-9)) * (p.st > 0) - p.cc; p["early"] = p.age <= 10; P(f"\n=== {w}: positions {len(p):,}; list {p.u.isin(top).sum():,}")
    for exn, k in (("none", np.ones(len(p), bool)), ("own", ~p.own), ("early", ~p.early), ("both", ~(p.own | p.early))):
        g = p[k].groupby("u").agg(closed_cost=("cc", "sum"), realized=("pnl", "sum")); rng = np.random.default_rng(7); r = [e2_compare(g, top, d, rng) for d in dr.values()]; r0 = r[0]; ps = r0["diff"] > 0 and r0["ci_lo"] > 0 and all(x["diff"] > 0 for x in r); ok[w, exn] = ps; tot = g[g.index.isin(top)].realized.sum() / 1e9
        P(f"  E2 excluding {exn:5s}: wallets {r0['n_top']}, trimmed list {r0['top_trim']:+.3f} vs control {r0['ctrl_trim']:+.3f}; diff {r0['diff']:+.4f} [{r0['ci_lo']:+.4f}, {r0['ci_hi']:+.4f}], draws {min(x['diff'] for x in r):+.3f}..{max(x['diff'] for x in r):+.3f} -> {'PASS' if ps else 'FAIL'}; list PnL {tot:,.0f} SOL, untrimmed {r0['top_untrimmed']:+.3f}, top-10 share {r0['top10_share']:.2f}")
    q = p[p.u.isin(top)].groupby("u").agg(n=("mint", "size"), own=("own", "mean"), early=("early", "mean"), hold=("hold", "median"), pnl=("pnl", "sum"), cost=("cc", "sum")); q["w"] = w; K.append(q.reset_index())
K = pd.concat(K); K["cls"] = np.select([K.own >= .5, K.early >= .5, K.hold < 60], ["creator trading own tokens", "launch sniper (<= 10 s)", "fast round trips (< 60 s)"], "slower trader"); K["pnl"] /= 1e9; K["cost"] /= 1e9
P("\nC27 classes of the active list wallets (per window):\n" + K.groupby(["w", "cls"]).agg(wallets=("u", "size"), pnl=("pnl", "sum"), cost=("cost", "sum"), positive=("pnl", lambda x: (x > 0).mean()), med_hold=("hold", "median")).round(2).to_string())
for w in W: P(f"C1(1) top 10 by PnL in {w}:\n" + K[K.w == w].nlargest(10, "pnl")[["u", "n", "own", "early", "hold", "pnl", "cls"]].assign(u=lambda d: d.u.str[:8]).round(2).to_string(index=False))
P("\nC26 E2:", {f"{w} {e}": v for (w, e), v in ok.items()}); P("FINISHED")
