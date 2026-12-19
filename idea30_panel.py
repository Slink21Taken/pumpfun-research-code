#!/usr/bin/env python3
"""
idea30_panel.py -- Idea #30 session 1: build the launch-level panel and operator table (creator wallets, 60 days, all local date_dirs).

DESIGN DECISIONS (all fixed before any model is fitted; see plan_ideas_28_30.md and out/idea30/PREREG.md)
  * unit = creator wallet ('operator'); create rows deduped by mint (5.7% duplicate rows).
  * per-launch outcomes in a FIXED 6 h window after create (no end-of-corpus censoring drift, comparable across launches):
      O1 grad6  = graduated within 6 h | O2 fee6 = creator fees (SOL) earned on curve trades in the 6 h | O3 reach10 = >= 10 curve BUYS in the 6 h.
  * collection gaps: hourly masks from out/regime_scan_full/masks.parquet. A launch is VALID for an outcome only if its hour is not create-masked and the 6 h window does not touch
    a mask of the table that outcome needs (graduate for O1; trade for O2/O3), and the window ends before the end of table coverage.
  * IMMORTAL-TIME BIAS FIX (not in the first plan draft): selecting operators on their TOTAL launch count (n>=20) conditions on surviving; instead each operator ENTERS the risk set at its 20th
    launch (delayed entry) and is analysed only from launch 21 on.
  * LEFT TRUNCATION: operators with any launch before BURN_END (corpus start + 14 d) are excluded from the entrant analysis (they may pre-date the corpus).
  * stop definition (survival): after an operator's last active day, no launches for G days AND the end of the corpus is >= G days later; otherwise right-censored. G = 3 / 7 / 14.
Outputs: out/idea30/launch_panel.parquet (one row per deduped mint), out/idea30/operators.parquet, out/idea30/panel_run_output.txt
Usage: python idea30_panel.py --self-test | --root <snapshot p01_... dir>
"""
import argparse, glob, os, sys, time
import numpy as np, pandas as pd, duckdb

OUT = "out/idea30"
WIN_H = 6
ENTRY_K = 20
BURN_DAYS = 14


def window_flags(t_hours, mask_cum, win=WIN_H):
    """t_hours: integer hour index of each launch on the mask grid; mask_cum: cumulative sum of the hourly mask with a leading 0 (len = n_hours+1).
    Returns True where NO masked hour lies in [h, h+win] (inclusive) and the whole window is inside the grid."""
    n = len(mask_cum) - 1
    h = np.asarray(t_hours)
    ok = (h >= 0) & (h + win < n)
    hc = np.clip(h, 0, n - 1 - win)
    s = mask_cum[hc + win + 1] - mask_cum[hc]
    return ok & (s == 0)


def self_test():
    ok = []
    t = lambda n, c: ok.append((n, bool(c)))
    mask = np.zeros(48, bool); mask[20] = True
    mc = np.concatenate([[0], np.cumsum(mask)])
    f = window_flags(np.array([0, 13, 14, 20, 21, 41, 42, -1]), mc)
    # h=13 -> window hours 13..19 clean; h=14 -> 14..20 touches mask; h=20 masked; h=21 -> 21..27 clean; h=41 -> 41..47 clean (inside grid); h=42 -> 42..48 outside grid; -1 outside
    t("window_flags: clean / touches mask / masked / after / edge / outside", f.tolist() == [True, True, False, False, True, True, False, False])
    # k index + entry logic on a toy table
    df = pd.DataFrame({"creator": ["a"] * 25 + ["b"] * 5, "t": pd.date_range("2026-09-01", periods=30, freq="h")})
    df = df.sort_values(["creator", "t"]); df["k"] = df.groupby("creator").cumcount() + 1
    t("launch index k", df[df.creator == "a"].k.max() == 25 and df[df.creator == "b"].k.max() == 5)
    ent = df[df.k == ENTRY_K]
    t("entry only for operators reaching launch 20", list(ent.creator) == ["a"])
    # stop definition helper
    def stop_flag(last_day, end_day, G):
        return (end_day - last_day) >= G
    t("stop vs censor (G=7): last active 10 days before end -> stop; 3 days before -> censored", stop_flag(0, 10, 7) and not stop_flag(7, 10, 7))
    n = sum(1 for _, k in ok if k)
    print(f"SELF-TEST: {n}/{len(ok)} passed")
    for name, k in ok:
        print(f"  [{'PASS' if k else 'FAIL'}] {name}")
    sys.exit(0 if n == len(ok) else 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--root")
    a = ap.parse_args()
    if a.self_test:
        self_test()
    os.makedirs(OUT, exist_ok=True)
    R = a.root
    lines = []
    def out(s=""):
        print(s, flush=True); lines.append(str(s))
    t0 = time.time()
    con = duckdb.connect()
    con.execute("set TimeZone='UTC'; set threads=4; set memory_limit='9GB'; set preserve_insertion_order=false; set temp_directory='duckdb_tmp'")
    con.execute(f"""create table cr as select mint, min_by(creator, block_time) creator, min(block_time) t, min(slot) slot, min_by(is_mayhem_mode, block_time) mayhem
                    from read_parquet('{R}/*/create/*.parquet') group by mint""")
    n_mint = con.execute("select count(*) from cr").fetchall()[0][0]
    out(f"[1] deduped launches: {n_mint:,}  ({time.time()-t0:.0f}s)")
    con.execute(f"create table gr as select mint, min(block_time) gt from read_parquet('{R}/*/graduate/*.parquet') group by mint")
    tmin_t, tmax_t = con.execute(f"select min(block_time), max(block_time) from read_parquet('{R}/*/trade/*.parquet')").fetchall()[0]
    gmax = con.execute("select max(gt) from gr").fetchall()[0][0]
    out(f"    coverage: trade {tmin_t} .. {tmax_t}; last graduate event {gmax}")
    # --- 6 h window aggregates from the trade table (one pass over ~218M rows)
    con.execute(f"""create table ta as
        select c.mint, count(*) filter (where t.is_buy) n_buys6, count(*) n_trades6,
               sum(t.creator_fee) / 1e9 fee6_sol, sum(t.sol_amount) filter (where t.is_buy) / 1e9 buy_vol6_sol
        from read_parquet('{R}/*/trade/*.parquet') t join cr c on t.mint = c.mint
        where t.block_time >= c.t - interval 1 minute and t.block_time <= c.t + interval {WIN_H} hour
        group by c.mint""")
    out(f"[2] trade 6 h aggregates built for {con.execute('select count(*) from ta').fetchall()[0][0]:,} mints  ({time.time()-t0:.0f}s)")
    df = con.execute(f"""select cr.mint, cr.creator, cr.t, cr.slot, cr.mayhem, gr.gt as grad_time,
                           coalesce(ta.n_buys6, 0) n_buys6, coalesce(ta.n_trades6, 0) n_trades6, coalesce(ta.fee6_sol, 0) fee6_sol, coalesce(ta.buy_vol6_sol, 0) buy_vol6_sol
                         from cr left join gr using(mint) left join ta using(mint)""").df()
    df["grad6"] = (df["grad_time"].notna() & (df["grad_time"] <= df["t"] + pd.Timedelta(hours=WIN_H))).astype(int)
    df["reach10"] = (df.n_buys6 >= 10).astype(int)
    df = df.sort_values(["creator", "t", "mint"]).reset_index(drop=True)
    df["k"] = df.groupby("creator").cumcount() + 1
    # --- masks
    mk = pd.read_parquet("out/regime_scan_full/masks.parquet"); mk.index = pd.DatetimeIndex(mk.index).tz_convert("UTC")
    grid0 = mk.index[0]
    out(f"[3] mask grid {mk.index[0]} .. {mk.index[-1]} ({len(mk)} h); masked hours: " + ", ".join(f"{c} {int(mk[c].sum())}" for c in ['create', 'graduate', 'trade']))
    h = np.floor((df.t - grid0).dt.total_seconds().values / 3600).astype(int)
    cum = {c: np.concatenate([[0], np.cumsum(mk[c].values.astype(int))]) for c in ['create', 'graduate', 'trade']}
    ok_c = window_flags(h, cum['create'], 0)
    df["valid_launch"] = ok_c
    df["valid_o1"] = ok_c & window_flags(h, cum['graduate'], WIN_H) & (df.t + pd.Timedelta(hours=WIN_H) <= gmax)
    df["valid_o23"] = ok_c & window_flags(h, cum['trade'], WIN_H) & (df.t + pd.Timedelta(hours=WIN_H) <= tmax_t)
    out(f"    valid launches: any {int(df.valid_launch.sum()):,} | O1 {int(df.valid_o1.sum()):,} | O2/O3 {int(df.valid_o23.sum()):,} of {len(df):,}")
    # --- operator table (non-anticipating pieces only for entry; stop info separate)
    corpus_start = df.t.min(); corpus_end = df.t.max()
    burn_end = corpus_start + pd.Timedelta(days=BURN_DAYS)
    g = df.groupby("creator")
    op = g.agg(n_total=("mint", "size"), t_first=("t", "min"), t_last=("t", "max")).reset_index()
    ent = df[df.k == ENTRY_K][["creator", "t", "mint"]].rename(columns={"t": "t_entry", "mint": "mint_entry"})
    op = op.merge(ent, on="creator", how="left")
    first20 = df[df.k <= ENTRY_K].groupby("creator").agg(mayhem_share_first20=("mayhem", "mean"), n_first20=("mint", "size"))
    op = op.merge(first20, on="creator", how="left")
    op["entrant"] = op.t_first >= burn_end                     # first observed launch after burn-in => treated as a genuine entrant
    op["enters_risk_set"] = op.t_entry.notna() & op.entrant
    op["mayhem_class"] = np.where(op.mayhem_share_first20 >= 0.5, "mayhem_dominant", "normal_dominant")
    out(f"[4] operators {len(op):,}; reaching launch {ENTRY_K}: {int(op.t_entry.notna().sum()):,}; entrants after burn-in ({burn_end}): {int(op.entrant.sum()):,}; "
        f"entrants that reach launch {ENTRY_K} (the analysis set): {int(op.enters_risk_set.sum()):,}")
    out("    analysis set by entry week (entry = 20th launch):")
    es = op[op.enters_risk_set].copy(); es["wk"] = es.t_entry.dt.tz_convert(None).dt.to_period("W").astype(str)
    for wk, n in es.groupby("wk").size().items():
        out(f"      {wk}: {n:,}")
    out(f"    mayhem class among analysis set: {es.mayhem_class.value_counts().to_dict()}")
    df = df.merge(op[["creator", "t_first", "t_entry", "entrant", "enters_risk_set", "mayhem_class"]], on="creator", how="left")
    df["post_entry"] = df.k > ENTRY_K
    df.to_parquet(f"{OUT}/launch_panel.parquet"); op.to_parquet(f"{OUT}/operators.parquet")
    a_set = df[df.enters_risk_set & df.post_entry]
    out(f"[5] analysis launches (analysis-set operators, launch index > {ENTRY_K}): {len(a_set):,}; by mayhem flag: {a_set.mayhem.value_counts().to_dict()}")
    for nm, col, v in [("O1 grad6", "grad6", "valid_o1"), ("O3 reach10", "reach10", "valid_o23"), ("O2 fee6 (SOL)", "fee6_sol", "valid_o23")]:
        for mh in (False, True):
            s_ = a_set[(a_set.mayhem == mh) & a_set[v]][col]
            out(f"    {nm:14s} mayhem={str(mh):5s} n={len(s_):>9,} mean={s_.mean():.5f} median={s_.median():.5f} share>0={(s_>0).mean():.4f}")
    out(f"    corpus launches {corpus_start} .. {corpus_end}; DONE in {time.time()-t0:.0f}s")
    open(f"{OUT}/panel_run_output.txt", "w").write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
