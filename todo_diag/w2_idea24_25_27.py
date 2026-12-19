#!/usr/bin/env python3
"""
idea24_25_27.py -- Category D existence checks on the `program` table (Meteora DBC + Raydium Launchpad events).

DATA FACTS (checked 2026-12-06): local `program` covers only ~2026-09-08 15:11 .. 09-12 (slots 445.33M-446.46M), 5.8M rows,
5 topics only: meteora_dynamic_bonding_curve.{initialize_virtual_pool_with_spl_token, swap, swap2},
raydium_launchpad.{buy_exact_in, sell_exact_in}. NO Raydium pool-init topic, signature is NULL. So every pump.fun-side
quantity is restricted to the same window.

#24 creator overlap: pump.fun creators (dedup by mint!) vs Meteora DBC pool-init traders and vs Raydium Launchpad traders,
    against a base rate (all pump.fun traders in the window) and a hypergeometric p-value.
#27 clone launches: normalized (name, symbol) of pump.fun creates vs Meteora DBC inits (only platform with name/symbol),
    within +-24h, vs a time-shuffled null (Meteora times shifted by 2 days).
#25 migration destination: pump graduates go to PumpSwap, so the premise (Raydium/Meteora destination) is tested directly:
    do graduate.pool / graduate.mint appear in program events? plus the zombie variant (graduates with >=1h runway and zero
    wSOL swaps on the pool).

Usage: python idea24_25_27.py --self-test | --data-root <date_dir>
"""
import argparse, json, math, os, re, sys
import duckdb

W = "So11111111111111111111111111111111111111112"
OUT = "out/todo/w2_runs/idea24_25_27"   # w2 copy: output dir changed so the original out/idea24_25_27/ is not overwritten


def norm(s):
    return re.sub(r"[^a-z0-9]", "", s.lower()) if isinstance(s, str) else ""


def hypergeom_sf(k, N, K, n):
    """P(X >= k), X~Hypergeom(N population, K successes, n draws); exact via log-gamma sum (fine for our sizes)."""
    def lc(a, b):
        return math.lgamma(a + 1) - math.lgamma(b + 1) - math.lgamma(a - b + 1)
    tot = 0.0
    for x in range(k, min(K, n) + 1):
        tot += math.exp(lc(K, x) + lc(N - K, n - x) - lc(N, n))
    return min(1.0, tot)


def self_test():
    ok = []
    t = lambda n, c: ok.append((n, bool(c)))
    t("norm strips case/punct", norm("Get-Money! $GM") == "getmoneygm")
    t("norm None safe", norm(None) == "")
    t("norm NaN safe (pandas null)", norm(float("nan")) == "")
    # P(X>=1) with N=10,K=3,n=2 = 1 - C(7,2)/C(10,2) = 1 - 21/45
    t("hypergeom known value", abs(hypergeom_sf(1, 10, 3, 2) - (1 - 21 / 45)) < 1e-12)
    t("hypergeom k=0 is 1", abs(hypergeom_sf(0, 10, 3, 2) - 1.0) < 1e-12)
    t("hypergeom impossible is 0", hypergeom_sf(3, 10, 2, 5) == 0.0)
    c = duckdb.connect()
    c.execute("create table a as select * from (values ('x','m1'),('y','m1'),('z','m2')) t(creator,mint)")
    # dedupe-by-mint keeps creator-mint pairs distinct: 3 rows, 2 mints
    t("dedupe by (creator,mint) count", c.execute("select count(*) from (select creator,mint from a group by 1,2)").fetchall()[0][0] == 3)
    n = sum(1 for _, k in ok if k)
    print(f"SELF-TEST: {n}/{len(ok)} passed")
    for name, k in ok:
        print(f"  [{'PASS' if k else 'FAIL'}] {name}")
    sys.exit(0 if n == len(ok) else 1)


def main():
    global OUT
    ap = argparse.ArgumentParser()
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--data-root")
    ap.add_argument("--tag", default="")
    a = ap.parse_args()
    if a.self_test:
        self_test()
    OUT = OUT + a.tag
    os.makedirs(OUT, exist_ok=True)
    R = a.data_root
    con = duckdb.connect()
    con.execute("set threads=4; set memory_limit='5GB'; set preserve_insertion_order=false; set temp_directory='duckdb_tmp'")
    P = f"read_parquet('{R}/program/*.parquet')"
    lines = []
    def out(s=""):
        print(s, flush=True); lines.append(s)

    t0, t1 = con.execute(f"select min(block_time), max(block_time) from {P}").fetchall()[0]
    out(f"program window: {t0} .. {t1}")
    # ---- extract program events (json fields)
    con.execute(f"""create table prog as select block_time, slot, topic, mint,
        json_extract_string(payload,'$.trader') trader, json_extract_string(payload,'$.pool') pool,
        json_extract_string(payload,'$.args.params.name') pname, json_extract_string(payload,'$.args.params.symbol') psym
        from {P}""")
    for r in con.execute("select topic, count(*), count(trader), count(distinct trader), count(pname) from prog group by 1 order by 2 desc").fetchall():
        out(f"  {r[0]}: rows={r[1]:,} with_trader={r[2]:,} distinct_traders={r[3]:,} with_name={r[4]:,}")
    # ---- pump side restricted to the window
    con.execute(f"""create table pc as select mint, any_value(creator) creator, any_value(token_name) nm, any_value(symbol) sy, min(block_time) bt
        from read_parquet('{R}/create/*.parquet') group by mint having min(block_time) between timestamptz '{t0}' and timestamptz '{t1}'""")
    con.execute(f"""create table pt as select distinct trade_user u from read_parquet('{R}/trade/*.parquet')
        where block_time between timestamptz '{t0}' and timestamptz '{t1}'""")
    npc = con.execute("select count(*), count(distinct creator) from pc").fetchall()[0]
    npt = con.execute("select count(*) from pt").fetchall()[0][0]
    out(f"\npump.fun in window: mints={npc[0]:,} distinct creators={npc[1]:,} distinct trade_users={npt:,}")

    # ================= #24
    out("\n=== #24 cross-launchpad creator overlap ===")
    con.execute("create table mi as select distinct trader from prog where topic like '%initialize_virtual_pool%' and trader is not null")
    con.execute("create table rt as select distinct trader from prog where topic like 'solana.raydium_launchpad%' and trader is not null")
    con.execute("create table mt as select distinct trader from prog where topic like '%meteora_dynamic_bonding_curve.swap%' and trader is not null")
    con.execute("create table pcr as select distinct creator from pc where creator is not null")
    N = npt  # population proxy: pump traders in window (creators are traders of their own coins mostly)
    for label, tab in [("Meteora DBC pool creators (init trader)", "mi"), ("Raydium Launchpad traders", "rt"), ("Meteora DBC swap traders", "mt")]:
        nt = con.execute(f"select count(*) from {tab}").fetchall()[0][0]
        ov_cr = con.execute(f"select count(*) from pcr p join {tab} x on x.trader=p.creator").fetchall()[0][0]
        ov_tr = con.execute(f"select count(*) from pt p join {tab} x on x.trader=p.u").fetchall()[0][0]
        ncr = npc[1]
        rate_cr, rate_tr = ov_cr / max(ncr, 1), ov_tr / max(npt, 1)
        # p-value: are pump creators over-represented among the platform's wallets vs pump traders overall?
        pval = hypergeom_sf(ov_cr, npt, ov_tr, ncr) if ov_tr else float("nan")
        out(f"  {label}: platform wallets={nt:,}; pump creators in it={ov_cr:,}/{ncr:,} ({100*rate_cr:.2f}%); "
            f"all pump traders in it={ov_tr:,}/{npt:,} ({100*rate_tr:.2f}%); enrichment={rate_cr/rate_tr if rate_tr else float('nan'):.2f}x; hypergeom p={pval:.3g}")
    # industrial creators
    con.execute("create table ind as select creator from pc where creator is not null group by 1 having count(*)>=20")
    ni = con.execute("select count(*) from ind").fetchall()[0][0]
    for label, tab in [("Meteora init", "mi"), ("Raydium LP traders", "rt")]:
        ov = con.execute(f"select count(*) from ind i join {tab} x on x.trader=i.creator").fetchall()[0][0]
        out(f"  industrial creators (>=20 mints in window): {ni:,}; also in {label}: {ov:,}")
    con.execute("copy (select p.creator, count(*) pump_mints from pc p join mi x on x.trader=p.creator group by 1 order by 2 desc) to '%s/idea24_creators_on_both.csv' (header)" % OUT)

    # ================= #27
    out("\n=== #27 clone launches (Meteora DBC init name+symbol vs pump create) ===")
    import pandas as pd
    pdf = con.execute("select mint, nm, sy, bt from pc").df()
    mdf = con.execute("select mint, pname, psym, block_time bt, trader from prog where topic like '%initialize_virtual_pool%'").df()
    pdf["k"] = pdf.nm.map(norm) + "|" + pdf.sy.map(norm)
    mdf["k"] = mdf.pname.map(norm) + "|" + mdf.psym.map(norm)
    pdf = pdf[pdf.k.str.len() > 3]; mdf = mdf[mdf.k.str.len() > 3]
    m = pdf.merge(mdf, on="k", suffixes=("_p", "_m"))
    m["dt_h"] = (m.bt_m - m.bt_p).dt.total_seconds() / 3600
    n24 = int((m.dt_h.abs() <= 24).sum())
    # null: shift Meteora times by +48h and re-count the +-24h hits
    n_null = int(((m.dt_h - 48).abs() <= 24).sum())
    nn = int(((m.dt_h + 48).abs() <= 24).sum())
    out(f"  pump creates (usable keys)={len(pdf):,}; meteora inits={len(mdf):,}; same (name,symbol) pairs any time in window={len(m):,}")
    out(f"  within +-24h: {n24:,}; time-shifted null (+48h): {n_null:,}; (-48h): {nn:,}")
    m24 = m[m.dt_h.abs() <= 24]
    out(f"  distinct pump mints in +-24h pairs: {m24.mint_p.nunique():,}; distinct meteora mints: {m24.mint_m.nunique():,}")
    cmap = con.execute("select mint, creator from pc").df().set_index("mint").creator
    out(f"  same creator wallet on both sides in those pairs: {int((m24.trader.values == m24.mint_p.map(cmap).values).sum()):,}")
    top = m24.k.value_counts().head(10)
    out("  most frequent matched keys (name|symbol): " + "; ".join(f"{k}={v}" for k, v in top.items()))
    m24.to_csv(f"{OUT}/idea27_matches_24h.csv", index=False)

    # ================= #25
    out("\n=== #25 migration destination ===")
    con.execute(f"""create table g as select mint, any_value(pool) pool, min(block_time) gt from read_parquet('{R}/graduate/*.parquet')
        group by mint having min(block_time) between timestamptz '{t0}' and timestamptz '{t1}'""")
    ng = con.execute("select count(*) from g").fetchall()[0][0]
    by_mint = con.execute("select count(*) from g join (select distinct mint from prog where mint is not null) p using(mint)").fetchall()[0][0]
    by_pool = con.execute("select count(*) from g join (select distinct pool from prog where pool is not null) p using(pool)").fetchall()[0][0]
    out(f"  graduates in window={ng:,}; graduate.mint appears in program events={by_mint:,}; graduate.pool appears in program events={by_pool:,}")
    import glob as _glob
    if not _glob.glob(f"{R}/swap/*.parquet"):
        out("  [w2 copy] no swap files staged for this window -> the zombie variant (needs swap runway) is NOT TESTABLE here; the premise check above is unaffected.")
        open(f"{OUT}/idea24_25_27_run_output.txt", "w").write("\n".join(lines) + "\n")
        return
    con.execute(f"""create table sw as select pool, min(block_time) ft from read_parquet('{R}/swap/*.parquet')
        where input_mint='{W}' or output_mint='{W}' group by pool""")
    tmax = con.execute(f"select max(block_time) from read_parquet('{R}/swap/*.parquet')").fetchall()[0][0]
    z = con.execute(f"""select count(*) total, sum((s.pool is null)::int) no_swap
        from g left join sw s using(pool) where g.gt <= timestamptz '{tmax}' - interval 1 hour""").fetchall()[0]
    out(f"  graduates with >=1h runway to corpus end: {z[0]:,}; with zero wSOL swaps on the pool ('zombie'): {z[1]:,} ({100*z[1]/max(z[0],1):.2f}%)")
    out("  NOTE: graduate.pool is the PumpSwap pool (== swap.pool); no Raydium/Meteora destination exists in this corpus, so the")
    out("        original premise of #25 is refuted by the schema; only the zombie variant is meaningful.")
    open(f"{OUT}/idea24_25_27_run_output.txt", "w").write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
