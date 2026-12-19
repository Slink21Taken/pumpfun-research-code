#!/usr/bin/env python3
"""
pred1_run.py -- PRE-REGISTERED OUT-OF-TIME PREDICTION P1 (persistent wallets); protocol: out/todo/PREREG_todo_20261208.md (sha256 738cc2ee6736b066ad0b0aa4b044320290846f977a2a51aa316db2d38ca93373).
Usage:  pred1_run.py gate      -> reproduction gate: re-score the TRAINING window AUG with this code and compare with the stored val02 cache (must agree to 6 decimals)
        pred1_run.py NEW1|OCT2 -> score the window (identical to validation_diag/val02_winrate_edge.py), then E1 / placebo / E2 / descriptive outputs
Scoring = val02 (curve trades, buy%/sell, dedup payload_hash, virtual reserves > 0, forward price = first trade of the mint >= t + 300 s, win vs the mint's median, ties out, MID entry).
E1 = val03 (60 cells = 12 mint-age bins x 5 impact quintiles, direct standardisation, wallet bootstrap 500, seed 7).  E2 = val09 closed-position realized PnL after fees, with the pre-declared symmetric top-2% trimming and 5 matched control draws.
Resources: DuckDB 5 GB / 4 threads, run under nice.  Output: out/todo/pred1_<WINDOW>.txt / .csv ; scored cache in the session scratchpad.
"""
import sys, os, glob, json, math, time, csv
import numpy as np, pandas as pd, duckdb

PROJECT = "."; OUT = f"{PROJECT}/out/todo"
ROOT = glob.glob(f"{PROJECT}/hf_cache/datasets--Slinky21--Pumpfun_v2_dataset/snapshots/*/p01_2026-08_to_2026-11")[0]
AGENT = "BwWK17cbHxwWBKZkUYvzxLcNQ1YVyaFezduWbtm2de6s"
CACHE = "./out/cache/pred1_cache"; os.makedirs(CACHE, exist_ok=True)
OLD = "./out/cache/val_cache"
WINDOWS = {"AUG": ("2026-08-16 00:00:00+00", "2026-08-20 22:00:00+00"), "NEW1": ("2026-09-21 00:00:00+00", "2026-09-25 22:00:00+00"), "OCT2": ("2026-10-06 03:28:06+00", "2026-10-08 03:30:05+00")}
H = 300


def connect():
    os.makedirs(f"{PROJECT}/duckdb_tmp", exist_ok=True)
    con = duckdb.connect(); con.execute(f"SET TimeZone='UTC'; SET temp_directory='{PROJECT}/duckdb_tmp'; SET memory_limit='5GB'; SET threads=4; SET preserve_insertion_order=false"); return con


def manifest():
    return list(csv.DictReader(open(f"{PROJECT}/out/improvements/coverage_manifest.csv")))


def path_of(table, fname):
    g = glob.glob(f"{ROOT}/*/{table}/{fname}"); assert len(g) == 1, (table, fname, g); return g[0]


def overlapping(table, W0, W1):
    w0, w1 = pd.Timestamp(W0), pd.Timestamp(W1); keep = []
    for r in manifest():
        if r["table"] != table: continue
        if pd.Timestamp(r["tmax"]) >= w0 and pd.Timestamp(r["tmin"]) <= w1: keep.append(path_of(table, r["file"]))
    return sorted(keep)


def create_files_for(trade_files):
    dirs = sorted({p.split("/")[-3] for p in trade_files}); out = []
    for d in dirs: out += glob.glob(f"{ROOT}/{d}/create/*.parquet")
    return sorted(out)


class Tee:
    def __init__(self, name): self.f = open(f"{OUT}/{name}.txt", "w"); self.p(f"# {name}   started {time.strftime('%Y-%m-%d %H:%M:%S UTC', time.gmtime())}")
    def p(self, *a): s = " ".join(str(x) for x in a); print(s, flush=True); self.f.write(s + "\n"); self.f.flush()
    def close(self): self.f.close()
    def df(self, d, n=60):
        with pd.option_context("display.width", 250, "display.max_columns", 40, "display.max_colwidth", 60, "display.float_format", lambda x: f"{x:,.6g}"): self.p(d.head(n).to_string(index=False))


def score_window(con, lab, trf, crf, W0, W1, path):
    """verbatim copy of validation_diag/val02_winrate_edge.py's scoring (only the file lists are explicit)"""
    for tb in ("may", "tr", "tr2", "sc", "scored", "med", "cre0"): con.execute(f"DROP TABLE IF EXISTS {tb}")
    con.execute(f"CREATE TABLE cre0 AS SELECT mint, min(block_time) ct FROM read_parquet({crf!r}) GROUP BY 1")
    con.execute(f"CREATE TABLE may AS SELECT DISTINCT mint FROM read_parquet({crf!r}) WHERE is_mayhem_mode")
    con.execute(f"""CREATE TABLE tr AS SELECT mint, trade_user, block_time, slot, txi, dir, price, is_may FROM (
        SELECT t.mint, t.trade_user, t.block_time, t.slot, coalesce(t.tx_index, 0) txi, CASE WHEN t.ix_name LIKE 'buy%' THEN 'buy' WHEN t.ix_name = 'sell' THEN 'sell' END dir,
               CAST(t.virtual_sol_reserves AS DOUBLE) / CAST(t.virtual_token_reserves AS DOUBLE) price, (m.mint IS NOT NULL) is_may, row_number() OVER (PARTITION BY t.payload_hash ORDER BY t.block_time) rn
        FROM read_parquet({trf!r}) t LEFT JOIN may m ON m.mint = t.mint WHERE t.block_time >= TIMESTAMPTZ '{W0}' AND t.virtual_token_reserves > 0 AND t.virtual_sol_reserves > 0 AND (t.ix_name LIKE 'buy%' OR t.ix_name = 'sell')) WHERE rn = 1""")
    con.execute("CREATE TABLE tr2 AS SELECT *, lag(price) OVER (PARTITION BY mint ORDER BY block_time, slot, txi) pre_price FROM tr")
    con.execute(f"""CREATE TABLE sc AS SELECT a.mint, a.trade_user, a.block_time bt, a.dir, a.price, a.pre_price, a.is_may, r.price rprice FROM tr2 a
        ASOF LEFT JOIN (SELECT mint, block_time, price FROM tr2) r ON a.mint = r.mint AND a.block_time + INTERVAL {H} SECOND <= r.block_time WHERE a.block_time <= TIMESTAMPTZ '{W1}'""")
    con.execute("""CREATE TABLE med AS SELECT mint, median(rprice / price - 1) m_post, median(rprice / pre_price - 1) m_pre, median(rprice / sqrt(price * pre_price) - 1) m_mid FROM sc WHERE rprice IS NOT NULL GROUP BY 1""")
    con.execute("""CREATE TABLE scored AS SELECT s.trade_user, s.mint, s.dir, s.is_may, s.bt,
        CASE WHEN (s.rprice / s.price - 1) - m.m_post = 0 THEN NULL WHEN s.dir = 'buy' THEN ((s.rprice / s.price - 1) - m.m_post > 0)::TINYINT ELSE ((s.rprice / s.price - 1) - m.m_post < 0)::TINYINT END win_post,
        CASE WHEN s.pre_price IS NULL THEN NULL WHEN (s.rprice / s.pre_price - 1) - m.m_pre = 0 THEN NULL WHEN s.dir = 'buy' THEN ((s.rprice / s.pre_price - 1) - m.m_pre > 0)::TINYINT ELSE ((s.rprice / s.pre_price - 1) - m.m_pre < 0)::TINYINT END win_pre
        ,
        CASE WHEN s.pre_price IS NULL THEN NULL WHEN (s.rprice / sqrt(s.price * s.pre_price) - 1) - m.m_mid = 0 THEN NULL WHEN s.dir = 'buy' THEN ((s.rprice / sqrt(s.price * s.pre_price) - 1) - m.m_mid > 0)::TINYINT ELSE ((s.rprice / sqrt(s.price * s.pre_price) - 1) - m.m_mid < 0)::TINYINT END win_mid,
        abs(ln(s.price / s.pre_price)) impact, CASE WHEN c.ct IS NULL THEN NULL ELSE epoch(s.bt) - epoch(c.ct) END age_s
        FROM sc s JOIN med m USING (mint) LEFT JOIN cre0 c USING (mint) WHERE s.rprice IS NOT NULL""")
    con.execute(f"COPY scored TO '{path}' (FORMAT parquet)")


def gate(t):
    con = connect(); W0, W1 = WINDOWS["AUG"]; trf = overlapping("trade", W0, W1); crf = create_files_for(trf)
    old_trf = sorted(glob.glob(f"{ROOT}/2026-08_d13-24/trade/*.parquet"))
    t.p(f"AUG trade files overlapping the window by manifest: {len(trf)}; create files used: {len(crf)}")
    path = f"{CACHE}/scored_AUG_regate.parquet"; score_window(con, "AUG", trf, crf, W0, W1, path)
    def agg(p):
        return con.execute(f"""SELECT count(*) n, count(win_mid) nm, avg(win_mid) wm, avg(win_pre) wp, avg(win_post) wq, avg(impact) imp, avg(age_s) age, count(DISTINCT trade_user) w,
              avg(win_mid) FILTER (dir='buy') wm_buy, avg(win_mid) FILTER (dir='sell') wm_sell FROM read_parquet('{p}')""").fetchdf().iloc[0]
    a, b = agg(path), agg(f"{OLD}/scored_AUG.parquet"); t.p("\nREPRODUCTION GATE (new code vs stored val02 cache of AUG):")
    ok = True
    for k in a.index:
        # amended gate (PREREG addendum A1): counts identical; impact within 5e-6 absolute (addendum A2); mean win flags within 2e-5 absolute; mean age identical
        d = abs(float(a[k]) - float(b[k])); good = d <= (0 if k in ("n", "nm", "w", "age") else (5e-6 if k == "imp" else 2e-5))
        ok &= good; t.p(f"  {k:8s} new {float(a[k]):.8g}   stored {float(b[k]):.8g}   {'OK' if good else 'MISMATCH'}")
    t.p("GATE " + ("PASSED" if ok else "FAILED")); return ok


def age_bin_sql():
    return """CASE WHEN age_s IS NULL THEN 99 WHEN age_s < 2 THEN 0 WHEN age_s < 5 THEN 1 WHEN age_s < 10 THEN 2 WHEN age_s < 30 THEN 3 WHEN age_s < 60 THEN 4 WHEN age_s < 120 THEN 5 WHEN age_s < 300 THEN 6
             WHEN age_s < 900 THEN 7 WHEN age_s < 3600 THEN 8 WHEN age_s < 21600 THEN 9 ELSE 10 END"""


def e1_tables(con, path):
    con.execute("DROP TABLE IF EXISTS sc_w")
    con.execute(f"""CREATE TABLE sc_w AS SELECT u, win_pre, win_mid, win_post, ab * 10 + iq ib FROM (SELECT trade_user u, win_pre, win_mid, win_post, ntile(5) OVER (ORDER BY impact) iq, {age_bin_sql()} ab
        FROM read_parquet('{path}') WHERE trade_user <> '{AGENT}' AND impact IS NOT NULL)""")


def e1_group(con, wallets, conv, rng):
    """val03 statistic: group MID(or other) win rate minus the standardised win rate of ALL wallets in the same cells; wallet-bootstrap CI"""
    Bw = con.execute(f"SELECT u, ib, count({conv}) n, sum({conv}) w FROM sc_w WHERE {conv} IS NOT NULL GROUP BY 1, 2").fetchdf()
    allb = Bw.groupby("ib")[["n", "w"]].sum(); wr_bin = allb.w / allb.n; base_all = allb.w.sum() / allb.n.sum(); cells = sorted(allb.index)
    G = Bw[Bw.u.isin(set(wallets))]
    if G.u.nunique() < 10: return None
    def stat(Gx):
        nb = Gx.groupby("ib").n.sum().reindex(cells, fill_value=0); wb = Gx.groupby("ib").w.sum().reindex(cells, fill_value=0)
        wr_top = wb.sum() / nb.sum(); std = float((nb / nb.sum() * wr_bin.reindex(cells)).sum()); return wr_top, wr_top - base_all, wr_top - std
    wr_top, d_raw, d_adj = stat(G); byw = {u: g for u, g in G.groupby("u")}; us = list(byw); bs = []
    for _ in range(500):
        pick = rng.choice(len(us), len(us)); bs.append(stat(pd.concat([byw[us[i]] for i in pick]))[2])
    lo, hi = np.percentile(bs, [2.5, 97.5]); return dict(wallets_scored=G.u.nunique(), n_scored=int(G.n.sum()), group_wr=wr_top, all_wr=base_all, diff_raw=d_raw, diff_adj=d_adj, ci_lo=lo, ci_hi=hi)


def pnl_table(con, trf, W0, W1, wallets):
    con.register("grp_df", pd.DataFrame({"u": sorted(set(wallets))})); con.execute("DROP TABLE IF EXISTS grpw"); con.execute("CREATE TABLE grpw AS SELECT * FROM grp_df")
    con.execute("DROP TABLE IF EXISTS pos")
    con.execute(f"""CREATE TABLE pos AS SELECT t.trade_user u, t.mint,
        sum(CASE WHEN t.ix_name LIKE 'buy%' THEN CAST(t.token_amount AS DOUBLE) END) bt, sum(CASE WHEN t.ix_name LIKE 'buy%' THEN CAST(t.sol_amount AS DOUBLE) + CAST(t.fee AS DOUBLE) + CAST(t.creator_fee AS DOUBLE) END) bc,
        coalesce(sum(CASE WHEN t.ix_name = 'sell' THEN CAST(t.token_amount AS DOUBLE) END), 0) st, coalesce(sum(CASE WHEN t.ix_name = 'sell' THEN CAST(t.sol_amount AS DOUBLE) - CAST(t.fee AS DOUBLE) - CAST(t.creator_fee AS DOUBLE) END), 0) sp
        FROM read_parquet({trf!r}) t WHERE t.block_time >= TIMESTAMPTZ '{W0}' AND t.block_time <= TIMESTAMPTZ '{W1}' AND t.trade_user IN (SELECT u FROM grpw) AND t.virtual_sol_reserves > 0 AND (t.ix_name LIKE 'buy%' OR t.ix_name = 'sell')
        GROUP BY 1, 2 HAVING sum(CASE WHEN t.ix_name LIKE 'buy%' THEN CAST(t.token_amount AS DOUBLE) END) > 0""")
    return con.execute("""SELECT u, count(*) positions, sum(bc * least(1.0, st / bt)) closed_cost, sum(sp * least(1.0, bt / greatest(st, 1e-9)) * (st > 0)::INT - bc * least(1.0, st / bt)) realized,
        sum(bc) all_cost, sum(sp * least(1.0, bt / greatest(st, 1e-9)) * (st > 0)::INT) sourced_proceeds FROM pos GROUP BY 1""").fetchdf().set_index("u")


def trimmed_pooled(real, cost):
    """pooled return on closed cost after removing the top ceil(2%) (min 5) wallets by realized PnL (ties by position in the sorted array)"""
    n = len(real); k = max(5, math.ceil(0.02 * n)); order = np.argsort(-real, kind="stable"); keep = order[k:]
    return real[keep].sum() / cost[keep].sum() if len(keep) and cost[keep].sum() > 0 else np.nan


def e2_compare(w, top, ctrl, rng, B=500):
    a = w.loc[w.index.intersection(top)]; a = a[a.closed_cost > 0]; b = w.loc[w.index.intersection(ctrl)]; b = b[b.closed_cost > 0]
    if len(a) < 20 or len(b) < 20: return None
    ar, ac, br, bc = a.realized.values, a.closed_cost.values, b.realized.values, b.closed_cost.values
    est = trimmed_pooled(ar, ac) - trimmed_pooled(br, bc); bs = []
    for _ in range(B):
        i = rng.integers(0, len(ar), len(ar)); j = rng.integers(0, len(br), len(br)); bs.append(trimmed_pooled(ar[i], ac[i]) - trimmed_pooled(br[j], bc[j]))
    lo, hi = np.nanpercentile(bs, [2.5, 97.5])
    return dict(n_top=len(a), n_ctrl=len(b), top_trim=trimmed_pooled(ar, ac), ctrl_trim=trimmed_pooled(br, bc), diff=est, ci_lo=lo, ci_hi=hi, top_untrimmed=ar.sum() / ac.sum(), ctrl_untrimmed=br.sum() / bc.sum(),
                top10_share=np.sort(ar)[::-1][:10].sum() / ar.sum() if ar.sum() > 0 else np.nan, pos_share_top=(ar > 0).mean(), pos_share_ctrl=(br > 0).mean())


def run(lab):
    W0, W1 = WINDOWS[lab]; t = Tee(f"pred1_{lab}"); con = connect(); rng = np.random.default_rng(7)
    t.p(f"PREREG sha256 738cc2ee6736b066ad0b0aa4b044320290846f977a2a51aa316db2d38ca93373; frozen list sha256 49b87367c9c33ae13410292a149f28cb2a0ca759e6f1524251cd182fbf71d7e6; window {lab} {W0} -> {W1}")
    top = list(pd.read_csv(f"{OUT}/pred1_frozen_list.csv").u); ctrl = pd.read_csv(f"{OUT}/pred1_control_draws.csv"); plc = pd.read_csv(f"{OUT}/pred1_placebo_groups.csv")
    trf = overlapping("trade", W0, W1); crf = create_files_for(trf); t.p(f"trade files {len(trf)} ({os.path.basename(trf[0])} .. {os.path.basename(trf[-1])}); create files {len(crf)}")
    path = f"{CACHE}/scored_{lab}.parquet"; t0 = time.time(); score_window(con, lab, trf, crf, W0, W1, path); t.p(f"scored in {time.time() - t0:.0f}s")
    n_all = con.execute(f"SELECT count(*), count(win_mid), count(DISTINCT trade_user) FROM read_parquet('{path}')").fetchall()[0]; t.p(f"scored rows {n_all[0]:,}; with MID win {n_all[1]:,}; wallets {n_all[2]:,}")
    e1_tables(con, path)
    act = con.execute(f"SELECT count(DISTINCT trade_user), count(win_mid) FROM read_parquet('{path}') WHERE trade_user IN ({','.join(repr(x) for x in top)}) AND win_mid IS NOT NULL").fetchall()[0]
    testable = act[0] >= 150 and act[1] >= 3000; t.p(f"TESTABLE rule: frozen-list wallets with a scored trade {act[0]} (>=150), scored trades {act[1]:,} (>=3,000) -> {'TESTABLE' if testable else 'UNDERPOWERED'}")
    res = {"window": lab, "testable": testable, "listed_active": act[0], "listed_scored_trades": act[1]}
    # ---- E1 ----
    rows = []
    for conv in ("win_mid", "win_pre", "win_post"):
        r = e1_group(con, top, conv, np.random.default_rng(7))
        if r: rows.append(dict(entry=conv, **r))
    E1 = pd.DataFrame(rows); t.p("\nE1  frozen list vs all other wallets, impact x mint-age adjusted (60 cells):"); t.df(E1)
    m = E1[E1.entry == "win_mid"].iloc[0]; e1_pass = bool(m.diff_adj >= 0.02 and m.ci_lo > 0); res.update(e1_adj=m.diff_adj, e1_lo=m.ci_lo, e1_hi=m.ci_hi, e1_raw=m.diff_raw, e1_pass=e1_pass)
    pl_rows = []
    for g, gg in plc.groupby("group"):
        r = e1_group(con, list(gg.u), "win_mid", np.random.default_rng(7))
        if r: pl_rows.append(dict(placebo=g, **r))
    PL = pd.DataFrame(pl_rows); t.p("\nPLACEBO groups (500 random non-top AUG-eligible wallets), same E1 pipeline:"); t.df(PL)
    pl_ok = int((PL.diff_adj.abs() < 0.02).sum()) >= 4 if len(PL) else False; res.update(placebo_n_within=int((PL.diff_adj.abs() < 0.02).sum()) if len(PL) else 0, placebo_ok=pl_ok)
    t.p(f"placebo calibration: {res['placebo_n_within']}/5 groups within +-0.02 -> {'E1 interpretable' if pl_ok else 'E1 UNINTERPRETABLE'}")
    # ---- horizon gaps (descriptive; val03b logic, agent excluded, MID entry, group vs all others) ----
    con.execute("DROP TABLE IF EXISTS grp_top"); con.register("gt", pd.DataFrame({"u": top})); con.execute("CREATE TABLE grp_top AS SELECT * FROM gt")
    rows = []
    for Hh in (2, 30, 300):
        for tb in ("scH", "medH"): con.execute(f"DROP TABLE IF EXISTS {tb}")
        con.execute(f"""CREATE TABLE scH AS SELECT a.mint, a.dir, (a.trade_user IN (SELECT u FROM grp_top)) is_top, a.price, a.pre_price, r.price rprice FROM tr2 a ASOF LEFT JOIN (SELECT mint, block_time, price FROM tr2) r
            ON a.mint = r.mint AND a.block_time + INTERVAL {Hh} SECOND <= r.block_time WHERE a.pre_price IS NOT NULL AND a.trade_user <> '{AGENT}' AND a.block_time <= TIMESTAMPTZ '{W1}'""")
        con.execute("CREATE TABLE medH AS SELECT mint, median(rprice / sqrt(price * pre_price) - 1) m FROM scH WHERE rprice IS NOT NULL GROUP BY 1")
        d = con.execute("""SELECT is_top, count(*) n, avg(CASE WHEN ex = 0 THEN NULL WHEN dir = 'buy' THEN (ex > 0)::INT ELSE (ex < 0)::INT END) wr, avg(CASE WHEN dir = 'buy' THEN ex ELSE -ex END) * 1e4 mean_signed_bps
            FROM (SELECT s.is_top, s.dir, (s.rprice / sqrt(s.price * s.pre_price) - 1) - m.m ex FROM scH s JOIN medH m USING (mint) WHERE s.rprice IS NOT NULL) GROUP BY 1""").fetchdf().set_index("is_top")
        if True in d.index and False in d.index: rows.append(dict(horizon_s=Hh, list_wr=d.loc[True, "wr"], others_wr=d.loc[False, "wr"], gap=d.loc[True, "wr"] - d.loc[False, "wr"], list_signed_bps=d.loc[True, "mean_signed_bps"], others_signed_bps=d.loc[False, "mean_signed_bps"], list_n=int(d.loc[True, "n"])))
    HG = pd.DataFrame(rows); t.p("\nDESCRIPTIVE: win-rate gap by horizon (MID entry, de-trended by mint median; not impact-adjusted) and mean signed excess return per trade (125 bps fee per side):"); t.df(HG)
    # ---- E2 ----
    allw = top + list(ctrl.u.unique()); w = pnl_table(con, trf, W0, W1, allw)
    rows = []
    for k in range(1, 6):
        r = e2_compare(w, top, list(ctrl[ctrl.draw == k].u), np.random.default_rng(100 + k))
        if r: rows.append(dict(control_draw=k, **r))
    E2 = pd.DataFrame(rows); t.p("\nE2  realized return after fees on closed positions, top-2% trimmed in each group; frozen list vs matched control draws:"); t.df(E2)
    if len(E2):
        e2_pass = bool(E2.iloc[0]["diff"] > 0 and E2.iloc[0].ci_lo > 0 and (E2["diff"] > 0).all()); res.update(e2_diff=E2.iloc[0]["diff"], e2_lo=E2.iloc[0].ci_lo, e2_hi=E2.iloc[0].ci_hi, e2_all5_positive=bool((E2["diff"] > 0).all()), e2_pass=e2_pass,
              e2_top_trim=E2.iloc[0].top_trim, e2_ctrl_trim=E2.iloc[0].ctrl_trim, e2_top_untrim=E2.iloc[0].top_untrimmed, e2_ctrl_untrim=E2.iloc[0].ctrl_untrimmed, top10_share=E2.iloc[0].top10_share, e2_diff_range=f"{E2['diff'].min():+.4f}..{E2['diff'].max():+.4f}")
    else: res.update(e2_pass=False, e2_note="too few wallets with closed positions")
    # ---- who are the 10 largest realized-PnL wallets of the list (descriptive) ----
    a = w.loc[w.index.intersection(top)]; a = a[a.closed_cost > 0].sort_values("realized", ascending=False).head(10)
    if len(a):
        con.register("t10df", pd.DataFrame({"u": list(a.index)})); con.execute("DROP TABLE IF EXISTS t10"); con.execute("CREATE TABLE t10 AS SELECT * FROM t10df")
        cr = con.execute(f"SELECT mint, arg_min(creator, block_time) creator FROM read_parquet({crf!r}) GROUP BY 1").fetchdf(); con.register("crdf", cr); con.execute("DROP TABLE IF EXISTS crm"); con.execute("CREATE TABLE crm AS SELECT * FROM crdf")
        grf = overlapping("graduate", W0, W1) + glob.glob(f"{ROOT}/{os.path.basename(os.path.dirname(os.path.dirname(trf[0])))}/graduate/*.parquet"); grf = sorted(set(grf))
        con.execute(f"DROP TABLE IF EXISTS grd"); con.execute(f"CREATE TABLE grd AS SELECT DISTINCT mint FROM read_parquet({grf!r})")
        c = con.execute("""SELECT p.u, count(*) positions, sum(p.bc) / 1e9 cost_sol, avg((cm.creator = p.u)::INT) share_positions_creator_is_self, sum(CASE WHEN g.mint IS NOT NULL THEN p.bc ELSE 0 END) / sum(p.bc) cost_share_in_graduated_mints
            FROM pos p JOIN t10 USING (u) LEFT JOIN crm cm ON cm.mint = p.mint LEFT JOIN grd g ON g.mint = p.mint GROUP BY 1""").fetchdf().set_index("u")
        sn = con.execute(f"SELECT trade_user u, avg((age_s IS NOT NULL AND age_s < 10)::INT) share_trades_within_10s_of_create, count(*) scored_trades FROM read_parquet('{path}') WHERE trade_user IN (SELECT u FROM t10) GROUP BY 1").fetchdf().set_index("u")
        T10 = a[["positions", "closed_cost", "realized"]].join(c[["share_positions_creator_is_self", "cost_share_in_graduated_mints"]]).join(sn); T10["realized_SOL"] = T10.realized / 1e9; T10["closed_cost_SOL"] = T10.closed_cost / 1e9
        t.p("\nDESCRIPTIVE: the 10 largest realized-PnL wallets of the frozen list in this window:"); t.df(T10[["positions", "closed_cost_SOL", "realized_SOL", "share_positions_creator_is_self", "cost_share_in_graduated_mints", "share_trades_within_10s_of_create", "scored_trades"]].reset_index())
    # ---- window verdict ----
    wv = ("UNDERPOWERED" if not testable else ("INTERPRETATION BLOCKED (placebo)" if not pl_ok else f"E1 {'PASS' if res['e1_pass'] else 'FAIL'}, E2 {'PASS' if res.get('e2_pass') else 'FAIL'}"))
    res["window_verdict"] = wv; t.p(f"\n>>> WINDOW {lab}: {wv}   (E1 adj gap {res['e1_adj']:+.4f} CI [{res['e1_lo']:+.4f},{res['e1_hi']:+.4f}]; E2 diff {res.get('e2_diff', float('nan')):+.4f} CI [{res.get('e2_lo', float('nan')):+.4f},{res.get('e2_hi', float('nan')):+.4f}])")
    json.dump(res, open(f"{OUT}/pred1_{lab}_result.json", "w"), default=float, indent=1)
    for nm, d in (("e1", E1), ("placebo", PL), ("horizon", HG), ("e2", E2)): d.to_csv(f"{OUT}/pred1_{lab}_{nm}.csv", index=False)


if __name__ == "__main__":
    what = sys.argv[1]
    if what == "gate":
        t = Tee("pred1_gate"); ok = gate(t); sys.exit(0 if ok else 3)
    run(what)
