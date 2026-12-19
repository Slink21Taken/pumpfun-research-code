#!/usr/bin/env python3
"""
idea #15 follow-up: SELL-SIDE of the post-graduation 'megabuy' wallets, extended from the
2.2 h window to the END OF THE CORPUS.

Megabuy = a single wSOL buy leg >= 1000 SOL within 5 slots of graduation, on a normal-seed
(sol_amount 50-120 SOL) graduate, pumpswap pool. For each (mint, wallet) megabuy pair we
follow every later swap by the SAME wallet on the SAME pool until the last swap file ends.

Caveats (printed in the output, not hidden):
 - CENSORING: mints graduating late in the corpus have less runway. Results are split by runway
   (hours between the megabuy and the last swap in the corpus).
 - A wallet may exit through a DIFFERENT wallet (token transfer first) or off-pool; the 'tokens
   still unsold' share is therefore an upper bound on what the wallet still holds.
 - Realized SOL = wSOL leg of that wallet's swaps (gross of fees as seen in swap_events; the fee
   treatment of input/output amounts is not re-derived here).
Usage: python idea15b_sellside.py --data-root <date_dir> --out-dir out/idea15
       python idea15b_sellside.py --self-test
"""
import argparse, os, sys
import duckdb
import pandas as pd

WSOL = "So11111111111111111111111111111111111111112"


def get_con(tmp, mem):
    con = duckdb.connect()
    con.execute(f"SET temp_directory='{tmp}'; SET memory_limit='{mem}GB'; SET threads=4; SET preserve_insertion_order=false")
    return con


def analyse(con):
    """Expects table swp(mint,pool,trader,slot,tx_index,block_time,input_mint,output_mint,
    input_amount,output_amount) restricted to megabuy pools, and mb(mint,trader,mb_slot,mb_time)."""
    con.execute(f"""
        CREATE OR REPLACE TABLE leg AS
        SELECT s.mint, s.trader, s.slot, s.block_time,
               (s.input_mint = '{WSOL}') AS buy,
               CASE WHEN s.input_mint = '{WSOL}' THEN s.input_amount/1e9 ELSE s.output_amount/1e9 END AS sol,
               CASE WHEN s.input_mint = '{WSOL}' THEN s.output_amount/1e6 ELSE s.input_amount/1e6 END AS tok
        FROM swp s JOIN mb USING (mint, trader)
        WHERE (s.input_mint = '{WSOL}' OR s.output_mint = '{WSOL}')""")
    con.execute("""
        CREATE OR REPLACE TABLE pair AS
        SELECT mb.mint, mb.trader, mb.mb_time, mb.mb_slot,
               sum(sol) FILTER (WHERE buy) AS buy_sol, sum(tok) FILTER (WHERE buy) AS buy_tok,
               coalesce(sum(sol) FILTER (WHERE NOT buy), 0) AS sell_sol,
               coalesce(sum(tok) FILTER (WHERE NOT buy), 0) AS sell_tok,
               min(slot) FILTER (WHERE NOT buy AND slot > mb.mb_slot + 5) AS first_sell_slot,
               count(*) FILTER (WHERE NOT buy) AS n_sells,
               max(block_time) AS last_time
        FROM mb LEFT JOIN leg USING (mint, trader) GROUP BY mb.mint, mb.trader, mb.mb_time, mb.mb_slot""")
    con.execute("""
        CREATE OR REPLACE TABLE pair2 AS
        SELECT *, sell_tok/NULLIF(buy_tok,0) AS frac_tok_sold, sell_sol/NULLIF(buy_sol,0) AS sol_back_ratio,
               sell_sol - buy_sol AS realized_pnl_sol,
               epoch((SELECT max(block_time) FROM swp)) - epoch(mb_time) AS runway_s
        FROM pair""")
    res = {}
    res["overall"] = con.execute("""
        SELECT count(*) AS n_pairs, count(DISTINCT trader) AS wallets,
               round(sum(buy_sol)/1e3,1) AS buy_ksol, round(sum(sell_sol)/1e3,1) AS sell_ksol,
               round(100.0*avg((n_sells=0)::int),1) AS pct_never_sold,
               round(100.0*avg((frac_tok_sold>=0.9)::int),1) AS pct_sold_ge90,
               round(median(frac_tok_sold),3) AS median_frac_sold,
               round(median(sol_back_ratio),3) AS median_sol_back_ratio
        FROM pair2""").df()
    res["by_runway"] = con.execute("""
        SELECT CASE WHEN runway_s < 86400 THEN 'a: <1 day' WHEN runway_s < 3*86400 THEN 'b: 1-3 days'
                    WHEN runway_s < 7*86400 THEN 'c: 3-7 days' ELSE 'd: >=7 days' END AS runway,
               count(*) AS n_pairs, round(100.0*avg((n_sells=0)::int),1) AS pct_never_sold,
               round(100.0*avg((frac_tok_sold>=0.9)::int),1) AS pct_sold_ge90,
               round(median(frac_tok_sold),3) AS median_frac_sold,
               round(median(sol_back_ratio),3) AS median_sol_back_ratio
        FROM pair2 GROUP BY 1 ORDER BY 1""").df()
    res["exited"] = con.execute("""
        SELECT count(*) AS n_exited_ge90, round(sum(buy_sol)/1e3,1) AS buy_ksol, round(sum(sell_sol)/1e3,1) AS sell_ksol,
               round(sum(realized_pnl_sol),0) AS total_realized_pnl_sol,
               round(median(realized_pnl_sol),1) AS median_pnl_sol,
               round(median(realized_pnl_sol/buy_sol*100),2) AS median_pnl_pct_of_cost,
               round(quantile_cont(realized_pnl_sol/buy_sol*100,0.1),2) AS p10_pct, round(quantile_cont(realized_pnl_sol/buy_sol*100,0.9),2) AS p90_pct,
               round(median((first_sell_slot - mb_slot)*0.4/3600),2) AS median_hours_to_first_sell,
               round(100.0*avg((realized_pnl_sol>0)::int),1) AS pct_profitable_before_creator_fee
        FROM pair2 WHERE frac_tok_sold >= 0.9""").df()
    res["first_sell_hours"] = con.execute("""
        SELECT round(quantile_cont((first_sell_slot - mb_slot)*0.4/3600, 0.1),2) AS q10,
               round(quantile_cont((first_sell_slot - mb_slot)*0.4/3600, 0.25),2) AS q25,
               round(quantile_cont((first_sell_slot - mb_slot)*0.4/3600, 0.5),2) AS q50,
               round(quantile_cont((first_sell_slot - mb_slot)*0.4/3600, 0.75),2) AS q75,
               round(quantile_cont((first_sell_slot - mb_slot)*0.4/3600, 0.9),2) AS q90,
               count(*) AS n_with_a_sell FROM pair2 WHERE first_sell_slot IS NOT NULL""").df()
    res["top_wallets"] = con.execute("""
        SELECT trader, count(*) AS n_megabuys, round(sum(buy_sol),0) AS buy_sol, round(sum(sell_sol),0) AS sell_sol,
               round(sum(sell_sol)-sum(buy_sol),0) AS net_sol,
               round(100.0*avg((n_sells=0)::int),0) AS pct_never_sold
        FROM pair2 GROUP BY 1 ORDER BY n_megabuys DESC, buy_sol DESC LIMIT 12""").df()
    return res


def self_test():
    con = duckdb.connect()
    con.execute("CREATE TABLE mb (mint VARCHAR, trader VARCHAR, mb_slot BIGINT, mb_time TIMESTAMP)")
    con.execute("""CREATE TABLE swp (mint VARCHAR, pool VARCHAR, trader VARCHAR, slot BIGINT, tx_index INT, block_time TIMESTAMP,
                   input_mint VARCHAR, output_mint VARCHAR, input_amount BIGINT, output_amount BIGINT)""")
    t0 = "2026-09-01 00:00:00"
    for m, w in (("M1", "W1"), ("M2", "W2"), ("M3", "W3")):
        con.execute("INSERT INTO mb VALUES (?,?,?,?)", [m, w, 1000, t0])
        # megabuy 1000 SOL for 200M tokens
        con.execute("INSERT INTO swp VALUES (?,?,?,?,?,?,?,?,?,?)", [m, "P" + m, w, 1000, 1, t0, WSOL, "T" + m, int(1000e9), int(200e12)])
    # M1: sells everything 2 hours later (7200 s = 18000 slots) for 1010 SOL -> +10 SOL, profitable
    con.execute("INSERT INTO swp VALUES ('M1','PM1','W1',19000,1,'2026-09-01 02:00:00','TM1',?,?,?)", [WSOL, int(200e12), int(1010e9)])
    # M2: sells 50% for 400 SOL
    con.execute("INSERT INTO swp VALUES ('M2','PM2','W2',30000,1,'2026-09-01 03:00:00','TM2',?,?,?)", [WSOL, int(100e12), int(400e9)])
    # M3: never sells; but another wallet trades (must not count)
    con.execute("INSERT INTO swp VALUES ('M3','PM3','OTHER',2000,1,'2026-09-02 00:00:00','TM3',?,?,?)", [WSOL, int(5e12), int(50e9)])
    res = analyse(con)
    p = con.execute("SELECT * FROM pair2").df().set_index("mint")
    checks = []
    def chk(n, c): checks.append((n, bool(c)))
    chk("3 pairs", len(p) == 3)
    chk("M1 frac sold == 1.0", abs(p.loc["M1", "frac_tok_sold"] - 1.0) < 1e-9)
    chk("M1 realized pnl == +10 SOL", abs(p.loc["M1", "realized_pnl_sol"] - 10) < 1e-6)
    chk("M2 frac sold == 0.5, sol_back 0.4", abs(p.loc["M2", "frac_tok_sold"] - 0.5) < 1e-9 and abs(p.loc["M2", "sol_back_ratio"] - 0.4) < 1e-9)
    chk("M3 never sold (other wallet's trade ignored)", p.loc["M3", "n_sells"] == 0 and p.loc["M3", "sell_tok"] == 0)
    chk("exited>=90% group has exactly 1 pair (M1)", res["exited"].iloc[0]["n_exited_ge90"] == 1)
    chk("M1 first sell 18000 slots -> 2.0 h", abs((p.loc["M1", "first_sell_slot"] - 1000) * 0.4 / 3600 - 2.0) < 1e-9)
    chk("overall pct_never_sold == 33.3", abs(res["overall"].iloc[0]["pct_never_sold"] - 33.3) < 0.05)
    n = sum(1 for _, ok in checks if ok)
    print(f"SELF-TEST: {n}/{len(checks)} passed")
    for name, ok in checks:
        print(f"  [{'PASS' if ok else 'FAIL'}] {name}")
    if n != len(checks):
        sys.exit(1)


def real_run(a):
    os.makedirs(a.out_dir, exist_ok=True)
    con = get_con(a.temp_directory, a.memory_limit_gb)
    G = f"read_parquet('{a.data_root}/graduate/*.parquet')"
    S = f"read_parquet('{a.data_root}/swap/*.parquet')"
    con.execute(f"""CREATE TABLE grad AS SELECT mint, arg_min(pool, block_time) AS pool, min(slot) AS gslot,
                    arg_min(sol_amount, block_time) AS gsol FROM {G} GROUP BY mint""")
    con.execute(f"""CREATE TABLE mb AS
        SELECT s.mint, s.trader, min(s.slot) AS mb_slot, min(s.block_time) AS mb_time
        FROM read_parquet('{a.out_dir}/post_grad_swaps.parquet') s JOIN grad g ON s.mint = g.mint
        WHERE s.input_mint = '{WSOL}' AND s.input_amount >= 1000e9 AND s.slot - s.gslot <= 5
          AND g.gsol BETWEEN 50e9 AND 120e9 GROUP BY 1, 2""")
    print("megabuy pairs:", con.execute("SELECT count(*), count(DISTINCT mint), count(DISTINCT trader) FROM mb").fetchall()[0])
    cache = os.path.join(a.out_dir, "megabuy_pool_swaps_full.parquet")
    if a.reuse_extract and os.path.exists(cache):
        print("reusing", cache)
    else:
        print("extracting ALL swaps (whole corpus) on the megabuy pools ...")
        con.execute(f"""COPY (SELECT g.mint, s.pool, s.trader, s.slot, s.tx_index, s.block_time, s.input_mint, s.output_mint,
                         s.input_amount, s.output_amount
                         FROM {S} s JOIN grad g ON s.pool = g.pool
                         WHERE g.mint IN (SELECT mint FROM mb) AND s.dex = 'pumpswap') TO '{cache}' (FORMAT PARQUET)""")
    con.execute(f"CREATE TABLE swp AS SELECT * FROM read_parquet('{cache}')")
    print("swap rows on megabuy pools:", con.execute("SELECT count(*), min(block_time), max(block_time) FROM swp").fetchall()[0])
    res = analyse(con)
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)
    for k in ("overall", "by_runway", "exited", "first_sell_hours", "top_wallets"):
        print(f"\n=== {k} ===")
        print(res[k].to_string(index=False))
    con.execute(f"COPY pair2 TO '{os.path.join(a.out_dir, 'idea15b_megabuy_pairs.parquet')}' (FORMAT PARQUET)")
    res["top_wallets"].to_csv(os.path.join(a.out_dir, "idea15b_top_megabuy_wallets.csv"), index=False)
    print("\noutputs in", a.out_dir)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--data-root"); ap.add_argument("--out-dir", default="out/idea15")
    ap.add_argument("--temp-directory", default="duckdb_tmp"); ap.add_argument("--memory-limit-gb", type=float, default=9.0)
    ap.add_argument("--reuse-extract", action="store_true")
    a = ap.parse_args()
    if a.self_test:
        self_test()
    elif not a.data_root:
        ap.error("--data-root required")
    else:
        real_run(a)
