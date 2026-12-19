#!/usr/bin/env python3
"""
regime_scan_full.py -- gap-aware regime-break scan over ALL local date_dirs (create / graduate / trade; 2026-08 .. 2026-10-12).

Differences from regime_scan.py (13-day version):
  * collection gaps are MASKED (NaN), not filled: an hour is masked for a table when its row count is 0 or < MASK_FRAC (20%) of the centred 7-day rolling median of that table's hourly counts
    (reference must be >= MIN_REF rows); masks are widened by 1 h. Series built from a table use that table's mask.
  * missing-aware single mean-shift test (needs >= MIN_VALID valid hours on each side), day-block permutation on whole days (masks travel with their day), BH across ALL tests,
    recursive binary segmentation (depth <= 2) so several breaks can be found; recursion tests are flagged exploratory.
  * deterministic checks over the whole period: first/last time each (fee_basis_points, creator_fee_basis_points) combination appears, and daily trigger-wallet shares.
Not scanned (tables not downloaded for these date_dirs): priority fees / tips (txmeta), swaps, program events.
Usage: python regime_scan_full.py --self-test | --root <snapshot .../p01_2026-08_to_2026-11>
"""
import argparse, os, sys
import numpy as np
import pandas as pd
import duckdb

OUT = "out/regime_scan_full"
MASK_FRAC, MIN_REF, MIN_VALID, NPERM, SEED = 0.20, 20, 48, 2000, 20261207


def mask_hours(counts, window=24 * 7):
    """counts: pd.Series hourly (NaN or 0 for absent hours). Returns boolean mask True = unreliable hour."""
    c = counts.astype(float).fillna(0.0)
    ref = c.rolling(window, center=True, min_periods=24).median()
    bad = (c == 0) | ((ref >= MIN_REF) & (c < MASK_FRAC * ref))
    bad = bad | bad.shift(1, fill_value=False) | bad.shift(-1, fill_value=False)
    return bad


def hod_detrend(y, per_day=24):
    r = y.copy()
    hod = np.arange(len(y)) % per_day
    for h in range(per_day):
        m = (hod == h) & ~np.isnan(y)
        if m.any():
            r[hod == h] = y[hod == h] - np.mean(y[m])
    return r


def best_split(r, min_valid=MIN_VALID):
    """NaN-aware max standardized mean shift. returns (stat, k) with k an index into r (split before k)."""
    v = ~np.isnan(r)
    if v.sum() < 2 * min_valid:
        return 0.0, None
    x = np.where(v, r, 0.0)
    n = np.cumsum(v); s = np.cumsum(x)
    N, S = n[-1], s[-1]
    var = np.var(r[v])
    if var == 0:
        return 0.0, None
    n1 = n[:-1].astype(float); n2 = N - n1
    ok = (n1 >= min_valid) & (n2 >= min_valid)
    if not ok.any():
        return 0.0, None
    m1 = np.where(ok, s[:-1] / np.maximum(n1, 1), 0); m2 = np.where(ok, (S - s[:-1]) / np.maximum(n2, 1), 0)
    st = np.where(ok, (n1 * n2 / N) * (m1 - m2) ** 2 / var, -1)
    k = int(np.argmax(st))
    return float(st[k]), k + 1


def perm_test(y, nperm=NPERM, rng=None, min_valid=MIN_VALID):
    """y: hourly series (len multiple of 24, NaN allowed). Day-block permutation."""
    rng = rng or np.random.default_rng(SEED)
    r = hod_detrend(y)
    obs, k = best_split(r, min_valid)
    if k is None:
        return 0.0, None, 1.0
    days = r.reshape(-1, 24)
    ge = 0
    for _ in range(nperm):
        s, _ = best_split(days[rng.permutation(len(days))].reshape(-1), min_valid)
        ge += s >= obs
    return obs, k, (ge + 1) / (nperm + 1)


def bh(p):
    p = np.asarray(p, float); n = len(p)
    order = np.argsort(p); q = np.empty(n); prev = 1.0
    for rank, i in enumerate(order[::-1]):
        prev = min(prev, p[i] * n / (n - rank)); q[i] = prev
    return q


def segment(y, a, b, depth, rng, out, name, alpha=0.01):
    """recursive binary segmentation on hours [a, b) (aligned to whole days)."""
    a2 = ((a + 23) // 24) * 24; b2 = (b // 24) * 24
    if b2 - a2 < 24 * 6:
        return
    seg = y[a2:b2]
    obs, k, p = perm_test(seg, NPERM, rng)
    if k is None:
        return
    kk = a2 + k
    pre, post = np.nanmean(y[a2:kk]), np.nanmean(y[kk:b2])
    out.append(dict(signal=name, depth=depth, seg_start=a2, seg_end=b2, break_idx=kk, stat=obs, p_perm=p, mean_before=pre, mean_after=post,
                    rel_change=(post - pre) / pre if pre not in (0, np.nan) and pre != 0 else np.nan))
    if p < alpha and depth < 2:
        segment(y, a2, kk, depth + 1, rng, out, name)
        segment(y, kk, b2, depth + 1, rng, out, name)


def self_test():
    ok = []
    t = lambda n, c: ok.append((n, bool(c)))
    rng = np.random.default_rng(7)
    T = 24 * 60
    hod = 5 * np.sin(np.arange(T) * 2 * np.pi / 24)
    y = 100 + hod + rng.normal(0, 1.5, T)
    y[24 * 20:] += 6           # step 1 at day 20
    y[24 * 41:] -= 9           # step 2 at day 41
    y[24 * 28 + 5: 24 * 31] = np.nan   # a masked gap (3 days) that must NOT create a break
    out = []
    segment(y, 0, T, 0, np.random.default_rng(1), out, "synthetic")
    top = [o for o in out if o["depth"] == 0][0]
    found = sorted(o["break_idx"] for o in out if o["p_perm"] < 0.01)
    t("depth-0 split lands on one of the planted steps (+-6 h)", min(abs(top["break_idx"] - 24 * 20), abs(top["break_idx"] - 24 * 41)) <= 6)
    t("both planted steps are found by recursion (+-6 h each)", any(abs(k - 24 * 20) <= 6 for k in found) and any(abs(k - 24 * 41) <= 6 for k in found))
    t("no significant split inside the masked gap (day 28-31)", not any(24 * 28 + 5 <= k <= 24 * 31 for k in found))
    # null series with a masked gap
    z = 100 + hod + np.random.default_rng(8).normal(0, 1.5, T); z[24 * 10:24 * 14] = np.nan
    outz = []
    segment(z, 0, T, 0, np.random.default_rng(2), outz, "null")
    t("null series with a gap: no significant split (p>=0.01)", all(o["p_perm"] >= 0.01 for o in outz))
    # masking logic
    c = pd.Series(np.r_[np.full(300, 1000.0), np.full(10, 20.0), np.full(300, 1000.0)])
    m = mask_hours(c)
    t("mask flags a 10 h collapse to 2% of normal (+-1 h) and nothing else", m[300:310].all() and m[299] and m[310] and m[:298].sum() == 0 and m[312:].sum() == 0)
    t("mask flags zero-count hours", mask_hours(pd.Series(np.r_[np.full(200, 500.0), [0.0], np.full(200, 500.0)]))[200])
    # sparse tables below MIN_REF are never masked by the rule (only zeros)
    t("tiny-count table: low-but-nonzero hours are not masked", not mask_hours(pd.Series(np.full(400, 3.0))).any())
    q = bh([0.001, 0.01, 0.03, 0.5])
    t("BH sanity", abs(q[0] - 0.004) < 1e-9 and abs(q[3] - 0.5) < 1e-12)
    n = sum(1 for _, k in ok if k)
    print(f"SELF-TEST: {n}/{len(ok)} passed")
    for name, k in ok:
        print(f"  [{'PASS' if k else 'FAIL'}] {name}")
    sys.exit(0 if n == len(ok) else 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--root")
    ap.add_argument("--reuse-trade", action="store_true", help="reuse out/regime_scan_full/trade_hourly_fee_combos.parquet")
    a = ap.parse_args()
    if a.self_test:
        self_test()
    os.makedirs(OUT, exist_ok=True)
    R = a.root
    con = duckdb.connect()
    con.execute("set threads=4; set memory_limit='9GB'; set preserve_insertion_order=false; set temp_directory='duckdb_tmp'; set TimeZone='UTC'")
    lines = []
    def out(s=""):
        print(s, flush=True); lines.append(s)

    G = lambda t: f"read_parquet('{R}/*/{t}/*.parquet')"
    # ---- file-level coverage per table
    out("=== local coverage ===")
    for t in ("create", "graduate", "trade"):
        r = con.execute(f"select count(*), min(block_time), max(block_time) from {G(t)}").fetchall()[0]
        out(f"{t}: {r[0]:,} rows {r[1]} .. {r[2]}")
    tmin = con.execute(f"select min(block_time) from {G('create')}").fetchall()[0][0]
    tmax = con.execute(f"select max(block_time) from {G('create')}").fetchall()[0][0]
    t0 = pd.Timestamp(tmin).tz_convert("UTC").ceil("D"); t1 = pd.Timestamp(tmax).tz_convert("UTC").floor("D")
    hours = pd.date_range(t0, t1 - pd.Timedelta(hours=1), freq="h", tz="UTC")
    T = len(hours); out(f"hourly UTC grid: {hours[0]} .. {hours[-1]} ({T} h = {T//24} full days)")
    lo, hi = str(hours[0]), str(hours[-1] + pd.Timedelta(hours=1))

    def hourly(sql, name):
        df = con.execute(sql).df()
        df["h"] = pd.to_datetime(df["h"], utc=True)
        return df.set_index("h")["v"].reindex(hours)

    S, MASK = {}, {}
    # ---- create (dedup by mint)
    con.execute(f"create table cr as select mint, any_value(is_mayhem_mode) mayhem, min(block_time) ct from {G('create')} group by mint")
    con.execute(f"create table gr as select mint, min(block_time) gt, any_value(triggered_by) trig from {G('graduate')} group by mint")
    cbw = f"ct>=timestamptz '{lo}' and ct<timestamptz '{hi}'"
    S["n_creates"] = hourly(f"select date_trunc('hour', ct) h, count(*) v from cr where {cbw} group by 1", "n_creates")
    MASK["create"] = mask_hours(S["n_creates"])
    S["n_creates"] = S["n_creates"].fillna(0)
    S["n_creates_mayhem"] = hourly(f"select date_trunc('hour', ct) h, count(*) v from cr where mayhem and {cbw} group by 1", "x").fillna(0)
    S["n_creates_nonmayhem"] = hourly(f"select date_trunc('hour', ct) h, count(*) v from cr where mayhem=false and {cbw} group by 1", "x").fillna(0)
    S["mayhem_share_creates"] = hourly(f"select date_trunc('hour', ct) h, avg(mayhem::int) v from cr where mayhem is not null and {cbw} group by 1", "x")
    # ---- graduations
    gbw = f"gt>=timestamptz '{lo}' and gt<timestamptz '{hi}'"
    con.execute("create table gj as select g.mint, g.gt, g.trig, c.mayhem, epoch(g.gt)-epoch(c.ct) secs from gr g left join cr c using(mint)")
    S["n_grads"] = hourly(f"select date_trunc('hour', gt) h, count(*) v from gj where {gbw} group by 1", "x")
    MASK["graduate"] = mask_hours(S["n_grads"])
    S["n_grads"] = S["n_grads"].fillna(0)
    MASK["create+graduate"] = MASK["create"] | MASK["graduate"]   # signals that join graduates to create rows
    S["n_grads_mayhem"] = hourly(f"select date_trunc('hour', gt) h, count(*) v from gj where mayhem and {gbw} group by 1", "x").fillna(0)
    S["n_grads_nonmayhem"] = hourly(f"select date_trunc('hour', gt) h, count(*) v from gj where mayhem=false and {gbw} group by 1", "x").fillna(0)
    S["mayhem_share_grads"] = hourly(f"select date_trunc('hour', gt) h, avg(mayhem::int) v from gj where mayhem is not null and {gbw} group by 1", "x")
    S["nonmayhem_instant_share"] = hourly(f"select date_trunc('hour', gt) h, avg((secs<=1)::int) v from gj where mayhem=false and secs is not null and {gbw} group by 1", "x")
    S["mayhem_median_secs_to_grad"] = hourly(f"select date_trunc('hour', gt) h, median(secs) v from gj where mayhem and secs is not null and {gbw} group by 1", "x")
    # ---- trades (one pass; also fee combos)
    out("scanning trade table (hourly aggregates + fee combos)...")
    cache = f"{OUT}/trade_hourly_fee_combos.parquet"
    if a.reuse_trade and os.path.exists(cache):
        tr = pd.read_parquet(cache); out("(reusing cached trade aggregates)")
    else:
        tr = con.execute(f"""select date_trunc('hour', block_time) h, fee_basis_points fb, creator_fee_basis_points cfb, count(*) n, sum(sol_amount)/1e9 sol,
          approx_quantile(virtual_sol_reserves/1e9, 0.99) vsol_p99, max(virtual_sol_reserves)/1e9 vsol_max
          from {G('trade')} where block_time>=timestamptz '{lo}' and block_time<timestamptz '{hi}' group by 1,2,3""").df()
        tr["h"] = pd.to_datetime(tr["h"], utc=True)
        tr.to_parquet(cache)
    g = tr.groupby("h")
    S["n_trades"] = g.n.sum().reindex(hours)
    MASK["trade"] = mask_hours(S["n_trades"]); S["n_trades"] = S["n_trades"].fillna(0)
    S["trade_sol_volume"] = g.sol.sum().reindex(hours).fillna(0)
    S["trade_vsol_p99_SOL"] = g.vsol_p99.max().reindex(hours)
    S["trade_vsol_max_SOL"] = g.vsol_max.max().reindex(hours)
    S["share_custom_cfb"] = (tr[~tr.cfb.isin([0, 30])].groupby("h").n.sum() / g.n.sum()).reindex(hours).fillna(0)
    src = {"n_creates": "create", "n_creates_mayhem": "create", "n_creates_nonmayhem": "create", "mayhem_share_creates": "create",
           "n_grads": "graduate", "n_grads_mayhem": "create+graduate", "n_grads_nonmayhem": "create+graduate", "mayhem_share_grads": "create+graduate",
           "nonmayhem_instant_share": "create+graduate", "mayhem_median_secs_to_grad": "create+graduate",
           "n_trades": "trade", "trade_sol_volume": "trade", "trade_vsol_p99_SOL": "trade", "trade_vsol_max_SOL": "trade", "share_custom_cfb": "trade"}
    df = pd.DataFrame(S)
    for k in MASK:
        out(f"masked hours [{k}]: {int(MASK[k].sum())} of {T} ({100*MASK[k].mean():.1f}%)")
    pd.DataFrame({k: v.values for k, v in MASK.items()}, index=hours).to_parquet(f"{OUT}/masks.parquet")
    # contiguous masked windows per table (>=3 h)
    out("\n=== masked windows (>= 3 consecutive hours) ===")
    for k, m in MASK.items():
        runs, start = [], None
        for i, b in enumerate(m.values):
            if b and start is None: start = i
            if (not b) and start is not None:
                if i - start >= 3: runs.append((start, i))
                start = None
        if start is not None and len(m) - start >= 3: runs.append((start, len(m)))
        out(f"{k}: " + "; ".join(f"{hours[a_].strftime('%m-%d %H:%M')} -> {hours[b_-1].strftime('%m-%d %H:%M')} ({b_-a_} h)" for a_, b_ in runs[:40]) + ("" if len(runs) <= 40 else f" ... (+{len(runs)-40} more)"))
    df.to_parquet(f"{OUT}/hourly_signals.parquet")

    # ---- scan
    rng = np.random.default_rng(SEED); rows = []
    for name in df.columns:
        y = df[name].to_numpy(float).copy()
        y[MASK[src[name]].values] = np.nan
        o = []
        segment(y, 0, T, 0, rng, o, name)
        rows += o
    res = pd.DataFrame(rows)
    res["break_time_utc"] = res["break_idx"].map(lambda i: str(hours[min(int(i), T - 1)]))
    res["q_bh"] = bh(res["p_perm"].to_numpy())
    res["significant"] = res["q_bh"] < 0.05
    res.to_csv(f"{OUT}/changepoints.csv", index=False)
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30); pd.set_option("display.max_rows", 200)
    out("\n=== change points (depth 0 = whole window; depth 1-2 = exploratory recursion inside segments); BH q across all tests ===")
    cols = ["signal", "depth", "break_time_utc", "mean_before", "mean_after", "rel_change", "p_perm", "q_bh", "significant"]
    out(res[cols].sort_values(["signal", "depth", "break_time_utc"]).to_string(index=False, float_format=lambda x: f"{x:.4g}"))

    # ---- deterministic checks
    out("\n=== fee parameter combinations: first / last seen and total trades (whole period) ===")
    fc = tr.groupby(["fb", "cfb"]).agg(first_seen=("h", "min"), last_seen=("h", "max"), n=("n", "sum")).reset_index().sort_values("first_seen")
    fc["first_seen"] = fc.first_seen.dt.strftime("%Y-%m-%d %H:%M"); fc["last_seen"] = fc.last_seen.dt.strftime("%Y-%m-%d %H:%M")
    out(fc.to_string(index=False)); fc.to_csv(f"{OUT}/fee_combos_first_seen.csv", index=False)
    out("\n=== graduate trigger wallets: top 6 by total, share per ISO week ===")
    tg = con.execute("select date_trunc('week', gt)::date wk, trig, count(*) n from gj group by 1,2").df()
    top = tg.groupby("trig").n.sum().sort_values(ascending=False).head(6).index
    pv = tg[tg.trig.isin(top)].pivot_table(index="wk", columns="trig", values="n", fill_value=0)
    tot = tg.groupby("wk").n.sum()
    out((pv.div(tot, axis=0).round(3)).rename(columns=lambda c: c[:8]).to_string())
    tg.to_csv(f"{OUT}/trigger_by_week.csv", index=False)
    out("\n=== mayhem share of creates and graduates by ISO week (hours masked per table) ===")
    w = pd.DataFrame({"mayhem_share_creates": df["mayhem_share_creates"].where(~MASK["create"]), "n_creates": df["n_creates"].where(~MASK["create"]),
                      "mayhem_share_grads": df["mayhem_share_grads"].where(~MASK["graduate"])})
    wk = w.groupby(w.index.tz_localize(None).to_period("W").start_time).agg(mayhem_share_creates=("mayhem_share_creates", "mean"), mayhem_share_grads=("mayhem_share_grads", "mean"))
    out(wk.round(3).to_string())
    open(f"{OUT}/regime_scan_full_run_output.txt", "w").write("\n".join(lines) + "\n")
    out("\nFINISHED")


if __name__ == "__main__":
    main()
