#!/usr/bin/env python3
"""lb_board.py <blocks...> -- profit leaderboard Q1 + Q2 (rules out/lb5/rules.txt, section LB).  Writes out/lb5/w_<b>.parquet (one row per wallet: PnL and stake by category)
 and out/lb5/pos_<b>.parquet (one row per kept position: category, PnL, stake, cell); prints the decomposition and the luck test per block."""
from nlib import *
PR = os.environ.get("LB_MARK") == "prorata"   # post-hoc variant (added after the run, D-list): 24-h marks scaled per launch so that their sum never exceeds what the curve / pool can pay out
OUT = f"{PROJ}/out/lb5" + ("/prorata" if PR else ""); os.makedirs(OUT, exist_ok=True); NDRAW = 50
P = Log(("lb_board_prorata_" if PR else "lb_board_") + "_".join(sys.argv[1:])); c = con("4500MB", 4)
ag = c.execute(f"SELECT wid FROM '{X}/wallets.parquet' WHERE wallet = '{AG}'").fetchall()[0][0]
c.execute(f"CREATE TABLE bv AS SELECT DISTINCT wid FROM '{BASE}/boost.parquet'"); P(f"boost-vault wallets dropped: {c.execute('SELECT count(*) FROM bv').fetchall()[0][0]:,}; agent wid {ag}")
CATS = ["L", "X", "S", "M", "O"]
for b in sys.argv[1:]:
    t0 = time.time(); P(f"\n================ {b}  {L.WIN[b][0]} -> {L.WIN[b][1]}")
    c.execute(f"""CREATE OR REPLACE TABLE k AS SELECT l.mid, l.cslot, l.may, l.gt IS NOT NULL AND l.gt - l.ct <= 1000 inst FROM '{BASE}/lab_{b}.parquet' l WHERE NOT l.zr AND l.msk = 0 AND l.full24 AND NOT (l.gt IS NOT NULL AND NOT l.qsol)""")
    nk = c.execute("SELECT count(*), sum(may::INT), sum(inst::INT) FROM k").fetchall()[0]; nl = c.execute(f"SELECT count(*) FROM '{BASE}/lab_{b}.parquet'").fetchall()[0][0]
    P(f"launches kept {nk[0]:,} of {nl:,} (mayhem {nk[1]:,}, instant buyouts {nk[2]:,})")
    c.execute(f"""CREATE OR REPLACE TABLE fct AS WITH pay AS (SELECT l.mid, CASE WHEN l.gt IS NOT NULL THEN greatest(sqrt(la.gsol::DOUBLE * la.gtok * s.pp24) - CASE WHEN NOT la.may AND la.gsol BETWEEN 84e9 AND 86e9 THEN 17.5845e9 ELSE 0 END, 0) ELSE greatest(s.vs - 30e9, 0) END pay
        FROM '{BASE}/lab_{b}.parquet' l JOIN '{BASE}/la.parquet' la USING (mid) JOIN '{BASE}/st_{b}.parquet' s USING (mid)), m AS (SELECT mid, sum(mk) mk FROM '{BASE}/po_{b}.parquet' GROUP BY 1)
        SELECT mid, CASE WHEN {PR} AND m.mk > 0 THEN least(1, coalesce(pay.pay, 0) / m.mk) ELSE 1 END f FROM m LEFT JOIN pay USING (mid)""")
    if PR: P("mark scaling (post hoc): " + str(c.execute("SELECT round(avg(f), 3), round(sum((f < 1)::INT) / count(*), 3) FROM fct WHERE mid IN (SELECT mid FROM k)").fetchall()[0]) + " = mean factor, share of launches scaled")
    c.execute(f"""CREATE OR REPLACE TABLE pos AS SELECT p.mid, p.wid, (p.prc + p.prp - p.cc - p.cp + p.mk * fct.f) / 1e9 pnl, (p.cc + p.cp) / 1e9 stake, (p.nsc + p.nsp = 0) unsold, k.may,
        CASE WHEN p.wid = ln.lw OR p.cre OR p.itx THEN 'L' WHEN p.tsc + p.tsp > 1.001 * (p.tbc + p.tbp) THEN 'X' WHEN p.cs THEN 'S' WHEN p.mega THEN 'M' ELSE 'O' END cat,
        CASE WHEN p.nbc = 0 AND p.nbp = 0 THEN -1 WHEN p.nbc = 0 THEN 6 WHEN p.s0 - k.cslot = 0 THEN 0 WHEN p.s0 - k.cslot <= 2 THEN 1 WHEN p.s0 - k.cslot <= 25 THEN 2 WHEN p.s0 - k.cslot <= 200 THEN 3 WHEN p.s0 - k.cslot <= 2000 THEN 4 ELSE 5 END ab,
        (coalesce(p.tb0, p.ptb0) // 86400000)::INTEGER d, CASE WHEN (p.cc + p.cp) < 1e8 THEN 0 WHEN (p.cc + p.cp) < 5e8 THEN 1 WHEN (p.cc + p.cp) < 2e9 THEN 2 WHEN (p.cc + p.cp) < 1e10 THEN 3 ELSE 4 END sb
        FROM '{BASE}/po_{b}.parquet' p JOIN k USING (mid) JOIN fct USING (mid) JOIN '{BASE}/ln.parquet' ln USING (mid) WHERE NOT p.ag AND p.wid <> {ag} AND p.wid NOT IN (SELECT wid FROM bv)""")
    put(c, "SELECT * FROM pos", f"{OUT}/pos_{b}.parquet", "wid, mid")
    put(c, f"""SELECT wid, count(*) npos, sum(stake) stake, sum(pnl) pnl, {', '.join(f"coalesce(sum(pnl) FILTER (WHERE cat = '{k}'), 0) pnl_{k}, count(*) FILTER (WHERE cat = '{k}') n_{k}" for k in CATS)},
        coalesce(sum(stake) FILTER (WHERE cat = 'O'), 0) stake_O, coalesce(sum(pnl) FILTER (WHERE unsold), 0) pnl_unsold, coalesce(sum(pnl) FILTER (WHERE NOT unsold), 0) pnl_sold, coalesce(sum(pnl) FILTER (WHERE cat = 'O' AND NOT unsold), 0) pnl_O_sold, coalesce(sum(pnl) FILTER (WHERE may), 0) pnl_may FROM pos GROUP BY 1""", f"{OUT}/w_{b}.parquet", "wid")
    W = pd.read_parquet(f"{OUT}/w_{b}.parquet"); np_ = c.execute("SELECT count(*), sum(stake), sum(pnl) FROM pos").fetchall()[0]
    P(f"positions {np_[0]:,}; wallets {len(W):,}; all positions: stake {np_[1]:,.0f} SOL, PnL {np_[2]:,.0f} SOL")
    W = W.sort_values("pnl", ascending=False).reset_index(drop=True); W["rank"] = np.arange(1, len(W) + 1); T = W.head(1000)
    # ---------- Q1
    P(f"\nQ1  TOP 1,000 BY PnL: PnL {T.pnl.sum():,.0f} SOL (all wallets with PnL > 0: {W.pnl[W.pnl > 0].sum():,.0f}; top 1,000 = {T.pnl.sum() / W.pnl[W.pnl > 0].sum():.3f} of it); 1st {T.pnl.iloc[0]:,.0f}, 10th {T.pnl.iloc[9]:,.0f}, 100th {T.pnl.iloc[99]:,.0f}, 1,000th {T.pnl.iloc[999]:,.1f} SOL")
    sh = {k: T[f"pnl_{k}"].sum() / T.pnl.sum() for k in CATS}; P("   share of their PnL by category (L launcher side, X sold received tokens, S create slot, M megabuy, O other): " + ", ".join(f"{k} {v:+.3f}" for k, v in sh.items()) + f";  L+X+S = {sh['L'] + sh['X'] + sh['S']:.3f}")
    P(f"   same, positions with at least one sale only (unsold positions give {T.pnl_unsold.sum():,.0f} SOL of the top 1,000's PnL): sold-only PnL {T.pnl_sold.sum():,.0f}, of which O {T.pnl_O_sold.sum():,.0f} -> L+X+S+M share {1 - T.pnl_O_sold.sum() / T.pnl_sold.sum():.3f}")
    pos_ = T[[f"pnl_{k}" for k in CATS]].clip(lower=0); dom = pos_.idxmax(axis=1).str[-1].where(pos_.sum(1) > 0, "none"); P("   wallets by the category giving most of their positive PnL: " + ", ".join(f"{k} {v}" for k, v in dom.value_counts().items()))
    lxs = (T.pnl_L + T.pnl_X + T.pnl_S) / T.pnl; P(f"   wallets with > 50% of their PnL from L+X+S: {(lxs > .5).sum()};  with any launcher-side position {(T.n_L > 0).sum()}, any received-token sale {(T.n_X > 0).sum()}, any create-slot buy {(T.n_S > 0).sum()};  mayhem launches give {T.pnl_may.sum() / T.pnl.sum():+.3f} of their PnL")
    P("   by rank band:\n" + pd.DataFrame([dict(ranks=f"{a + 1}-{z}", pnl=T.pnl.iloc[a:z].sum(), **{k: T[f"pnl_{k}"].iloc[a:z].sum() / T.pnl.iloc[a:z].sum() for k in CATS}, med_positions=T.npos.iloc[a:z].median(), med_stake=T.stake.iloc[a:z].median()) for a, z in [(0, 10), (10, 100), (100, 1000)]]).round(3).to_string(index=False))
    # ---------- Q2
    W["clean"] = W.pnl_O; C = W.sort_values("clean", ascending=False).reset_index(drop=True); ctop = set(C.wid.head(1000))
    P(f"\nQ2  CLEAN PnL (category O only): top 1,000 wallets with clean PnL > 0: {(T.pnl_O > 0).sum()}; with clean PnL >= half their PnL: {(T.pnl_O >= .5 * T.pnl).sum()}; also in the clean top 1,000: {T.wid.isin(ctop).sum()}")
    P(f"   clean leaderboard: 1st {C.clean.iloc[0]:,.0f}, 10th {C.clean.iloc[9]:,.0f}, 100th {C.clean.iloc[99]:,.0f}, 1,000th {C.clean.iloc[999]:,.1f} SOL; all O positions pooled return {W.pnl_O.sum() / W.stake_O.sum():+.4f}")
    o = c.execute("SELECT wid, stake, pnl / stake r, d, ab, sb FROM pos WHERE cat = 'O' AND stake > 0 ORDER BY wid, mid").df(); P(f"   luck null on {len(o):,} O positions, {o.groupby(['d', 'ab', 'sb']).ngroups:,} cells, {NDRAW} draws (returns permuted inside cells)")
    cell = o.groupby(["d", "ab", "sb"]).ngroup().to_numpy(); wi, wu = pd.factorize(o.wid); st = o.stake.to_numpy(); r = o.r.to_numpy(); rng = np.random.default_rng(0); nw = len(wu)
    real = np.bincount(wi, st * r, minlength=nw); assert abs(real.sum() - W.pnl_O.sum()) < 1 + 1e-6 * abs(W.pnl_O.sum()), (real.sum(), W.pnl_O.sum())
    order0 = np.argsort(cell, kind="stable"); nulls = []
    for k in range(NDRAW):
        perm = np.lexsort((rng.random(len(o)), cell)); rr = np.empty_like(r); rr[order0] = r[perm]   # within each cell: positions in stable order receive the returns of a random order of the same cell
        nulls.append(np.sort(np.bincount(wi, st * rr, minlength=nw))[::-1])
    NL = np.array(nulls); rs = np.sort(real)[::-1]; ASC = np.sort(NL[:, :20000], axis=1)   # null counts above a threshold are capped at 20,000 (harmless: T* needs N0 <= 1,000)
    N0v = lambda Tv: np.mean([20000 - np.searchsorted(a, Tv, "left") for a in ASC], axis=0)
    N0 = lambda T_: float(N0v(np.array([T_]))[0]) if T_ > 0 else np.nan
    P("   real clean PnL vs luck: " + "; ".join(f"place {j}: real {rs[j - 1]:,.1f}, null mean {NL[:, j - 1].mean():,.1f} [95th pct {np.percentile(NL[:, j - 1], 95):,.1f}], null wallets above the real value {N0(rs[j - 1]):.1f}" for j in (10, 100, 1000)))
    Ts = rs[:10000]; n0s = N0v(Ts); ok = [j for j in range(len(Ts)) if Ts[j] > 0 and n0s[j] <= .10 * (j + 1)]; Tstar = Ts[max(ok)] if ok else np.inf
    nreal = int((real >= Tstar).sum()) if ok else 0; surv = int((T.pnl_O >= Tstar).sum()) if ok else 0
    P(f"   T* (false-discovery share <= 10%) = {Tstar:,.2f} SOL: {nreal:,} wallets beyond luck on the clean board, null expects {N0(Tstar) if ok else float('nan'):.1f}")
    P(f"   SURVIVORS (raw top 1,000 with clean PnL >= T*): {surv}   [LB2 needs < 500]")
    sv = T[T.pnl_O >= Tstar] if ok else T.head(0); P(f"   survivors' share of the top 1,000's PnL {sv.pnl.sum() / T.pnl.sum():.3f}; their clean PnL {sv.pnl_O.sum():,.0f} SOL; median positions {sv.npos.median()}, median stake {sv.stake.median():,.1f} SOL")
    pd.DataFrame({"wid": T.wid, "rank": T["rank"], "surv": T.pnl_O >= Tstar}).to_parquet(f"{OUT}/top_{b}.parquet"); pd.DataFrame({"wid": C.wid.head(1000), "rank": np.arange(1, 1001)}).to_parquet(f"{OUT}/ctop_{b}.parquet")
    pd.DataFrame([dict(block=b, top_pnl=T.pnl.sum(), **{f"sh_{k}": sh[k] for k in CATS}, lxs=sh["L"] + sh["X"] + sh["S"], w_lxs50=int((lxs > .5).sum()), clean_pos=int((T.pnl_O > 0).sum()), in_clean_top=int(T.wid.isin(ctop).sum()), Tstar=Tstar, beyond_luck=nreal, n0_1000=N0(rs[999]), survivors=surv)]).to_csv(f"{OUT}/q12_{b}.csv", index=False)
    P(f"{b} done {time.time() - t0:.0f}s"); gc.collect()
P.done()
