#!/usr/bin/env python3
"""
reconcile_megabuy_share.py -- reconcile the logged '~38%' / '~40%' / '36%' / '42%' figures with the 20.2% megabuy share.

For every graduate in the local swap-covered date_dir (2026-09_d01-12), from swap rows in the window 0..5 slots after the graduate slot (same pool):
    max_mult5   = max(price / seed_price)   price = wSOL per token, seed = graduate.sol_amount/1e9 / (graduate.mint_amount/1e6)
    max_mult0   = same but only the graduation slot (slot == gslot)
    max_buy_sol = largest single wSOL-input leg (SOL)
    n_swaps5    = swaps in the window
flags: normal_seed = sol_amount in [50e9,120e9] (idea15 definition, quote-agnostic); ge20x_0/ge20x_5; mega = max_buy_sol >= 1,000.
Output: counts/shares over several denominators, plus the 2x2 of (>=20x) x (megabuy) and a daily table.
Usage: python reconcile_megabuy_share.py --self-test | --root <snapshot root>
"""
import argparse, os, sys
import numpy as np, pandas as pd
import duckdb

WSOL = "So11111111111111111111111111111111111111112"
OUT = "out/reconcile_megabuy"


def per_mint(con):
    """con must contain grad(mint,pool,gslot,gt,gsol,gtok) and swp(pool,slot,input_mint,output_mint,input_amount,output_amount)."""
    return con.execute(f"""
        WITH g AS (SELECT mint, pool, gslot, gt, gsol, gtok, (gsol/1e9)/(gtok/1e6) AS seed_price, (gsol BETWEEN 50e9 AND 120e9) AS normal_seed FROM grad WHERE gtok > 0),
        s AS (SELECT g.mint, s.slot - g.gslot AS off, g.seed_price,
                     CASE WHEN s.input_mint = '{WSOL}' THEN s.input_amount/1e9 / NULLIF(s.output_amount/1e6, 0)
                          WHEN s.output_mint = '{WSOL}' THEN s.output_amount/1e9 / NULLIF(s.input_amount/1e6, 0) END AS price,
                     CASE WHEN s.input_mint = '{WSOL}' THEN s.input_amount/1e9 END AS buy_sol
              FROM swp s JOIN g ON s.pool = g.pool WHERE s.slot BETWEEN g.gslot AND g.gslot + 5)
        SELECT g.mint, g.gt, g.gsol, g.normal_seed,
               count(s.off) AS n_swaps5,
               max(s.price / s.seed_price) FILTER (WHERE s.off = 0) AS max_mult0,
               max(s.price / s.seed_price) AS max_mult5,
               max(s.buy_sol) AS max_buy_sol
        FROM g LEFT JOIN s USING (mint) GROUP BY g.mint, g.gt, g.gsol, g.normal_seed""").df()


def summarize(df, out):
    n = df[df.normal_seed]
    withsw = n[n.n_swaps5 > 0]
    n_all = len(n); n_sw = len(withsw)
    f20_0 = (n.max_mult0 >= 20); f20_5 = (n.max_mult5 >= 20); f5_5 = (n.max_mult5 >= 5); f2_5 = (n.max_mult5 >= 2); mega = (n.max_buy_sol >= 1000)
    out(f"graduates {len(df):,}; normal-seed band (50-120 SOL seed) {n_all:,}; of which with >=1 swap in slots 0..5: {n_sw:,} ({n_sw/n_all:.1%})")
    for nm, f in (("price >= 2x seed within 5 slots", f2_5), ("price >= 5x within 5 slots", f5_5), ("price >= 20x within 5 slots", f20_5), ("price >= 20x IN the graduation slot", f20_0), ("single wSOL buy >= 1,000 SOL within 5 slots (MEGABUY)", mega)):
        out(f"  {nm:62s} / all normal-seed {f.sum():5d}/{n_all} = {f.mean():.3f};  / with swaps {f[n.n_swaps5 > 0].sum()}/{n_sw} = {f[n.n_swaps5 > 0].mean():.3f}")
    ct = pd.crosstab(f20_5.rename(">=20x(5)"), mega.rename("megabuy>=1000"))
    out("2x2 (rows >=20x within 5 slots, cols megabuy):"); out(ct.to_string())
    big = n[f20_5 & ~mega]
    out(f"  >=20x but NO single leg >= 1,000 SOL: {len(big)} mints; median max single buy {big.max_buy_sol.median():.0f} SOL (p10 {big.max_buy_sol.quantile(.1):.0f}, p90 {big.max_buy_sol.quantile(.9):.0f})")
    for thr in (100, 250, 500, 1000):
        out(f"  share of normal-seed with a single wSOL leg >= {thr} SOL within 5 slots: {(n.max_buy_sol >= thr).mean():.3f}")


def self_test():
    ok = []
    t = lambda n, c: ok.append((n, bool(c)))
    con = duckdb.connect()
    con.execute("create table grad(mint varchar, pool varchar, gslot bigint, gt timestamp, gsol bigint, gtok bigint)")
    con.execute("create table swp(pool varchar, slot bigint, input_mint varchar, output_mint varchar, input_amount bigint, output_amount bigint)")
    seed_sol, seed_tok = 85e9, 206.9e12                      # seed price 85/206.9 SOL per token
    for m in ("A", "B", "C", "D"):
        con.execute("insert into grad values (?,?,?,?,?,?)", [m, "P" + m, 100, "2026-09-10", int(seed_sol), int(seed_tok)])
    sp = (seed_sol / 1e9) / (seed_tok / 1e6)
    def buy(pool, slot, sol, mult):                          # buy `sol` SOL at price mult*seed
        tok = sol / (sp * mult)
        con.execute("insert into swp values (?,?,?,?,?,?)", [pool, slot, WSOL, "T", int(sol * 1e9), int(tok * 1e6)])
    buy("PA", 101, 1500, 25)                                 # A: megabuy at 25x
    buy("PB", 100, 10, 30)                                   # B: >=20x in the grad slot, small leg
    buy("PC", 103, 1000, 3)                                  # C: exactly 1,000 SOL, 3x
    buy("PD", 110, 5000, 50)                                 # D: outside 5-slot window -> ignored
    df = per_mint(con).set_index("mint")
    t("A: megabuy and >=20x", df.loc["A", "max_buy_sol"] >= 1000 and df.loc["A", "max_mult5"] >= 20)
    t("B: >=20x in the graduation slot but not megabuy", df.loc["B", "max_mult0"] >= 20 and df.loc["B", "max_buy_sol"] < 1000)
    t("C: exactly 1,000 SOL counts as megabuy, 3x", df.loc["C", "max_buy_sol"] >= 1000 and 2.9 < df.loc["C", "max_mult5"] < 3.1)
    t("D: swap at +10 slots is outside the window", df.loc["D", "n_swaps5"] == 0 and pd.isna(df.loc["D", "max_buy_sol"]))
    n = sum(1 for _, k in ok if k)
    print(f"SELF-TEST: {n}/{len(ok)} passed")
    for nm, k in ok: print(f"  [{'PASS' if k else 'FAIL'}] {nm}")
    sys.exit(0 if n == len(ok) else 1)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--self-test", action="store_true"); ap.add_argument("--root")
    a = ap.parse_args()
    if a.self_test:
        self_test()
    os.makedirs(OUT, exist_ok=True)
    R = a.root
    con = duckdb.connect(); con.execute("set threads=4; set memory_limit='9GB'; set preserve_insertion_order=false; set temp_directory='duckdb_tmp'; set TimeZone='UTC'")
    lines = []
    def out(s=""):
        print(s, flush=True); lines.append(str(s))
    con.execute(f"""create table grad as select mint, arg_min(pool, block_time) pool, min(slot) gslot, min(block_time) gt, any_value(sol_amount) gsol, any_value(mint_amount) gtok
                    from read_parquet('{R}/2026-09_d01-12/graduate/*.parquet') group by mint""")
    con.execute(f"""create view swp as select pool, slot, input_mint, output_mint, input_amount, output_amount from read_parquet('{R}/2026-09_d01-12/swap/*.parquet')
                    where pool in (select pool from grad)""")
    out("scanning local swap table for slots 0..5 after each graduation ...")
    df = per_mint(con)
    df["gt"] = pd.to_datetime(df["gt"], utc=True)
    df.to_parquet(f"{OUT}/per_mint_first5.parquet")
    out("=== ALL graduates in local d01-12 (08-31 .. 09-12 15:14; includes collection gaps) ===")
    summarize(df, out)
    lo, hi = pd.Timestamp("2026-09-07 16:30", tz="UTC"), pd.Timestamp("2026-09-12 15:14", tz="UTC")
    out("\n=== CLEAN window 09-07 16:30 .. 09-12 15:14 ===")
    summarize(df[df["gt"].between(lo, hi)], out)
    # megabuy numerator vs idea15b pairs
    mp = pd.read_parquet("out/idea15/idea15b_megabuy_pairs.parquet")
    n = df[df.normal_seed]
    out(f"\nidea15b pairs: {len(mp)} mints {mp.mint.nunique()}; mints flagged megabuy here (all normal-seed band): {int((n.max_buy_sol >= 1000).sum())}; pair mints in band here: {int(n.mint.isin(set(mp.mint)).sum())}; pair mints in any graduate row: {int(df.mint.isin(set(mp.mint)).sum())}")
    d = n.assign(day=n["gt"].dt.floor("D"), mega=n.max_buy_sol >= 1000, ge20=n.max_mult5 >= 20, sw=n.n_swaps5 > 0).groupby("day").agg(n=("mint", "size"), with_swaps=("sw", "sum"), mega=("mega", "sum"), ge20=("ge20", "sum"))
    d["mega_rate"] = (d.mega / d.n).round(3); d["ge20_rate"] = (d.ge20 / d.n).round(3); d["mega_rate_if_swaps"] = (d.mega / d.with_swaps.replace(0, np.nan)).round(3)
    out("\nper graduation day (normal-seed band):"); out(d.to_string())
    open(f"{OUT}/run_output.txt", "w").write("\n".join(lines) + "\n")
    out("FINISHED")


if __name__ == "__main__":
    main()
