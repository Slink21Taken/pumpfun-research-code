#!/usr/bin/env python3
"""
quote_mint_classifier.py -- tag every graduate pool with its QUOTE mint (the swap leg that is not the graduated token).

Why: graduate.sol_amount is the raw quote amount, in the quote's own units. ~7% of graduate pools quote USDC / xStocks / PUMP (found in idea25b),
so seed-size binning must use the quote. Output = a reusable table other scripts can join on `mint`.

Rules (nothing guessed):
  * quote_mint = the swap leg on the pool that is not the graduate mint; computed per pool from ALL swaps.
  * quote_status: SINGLE (exactly one distinct non-graduate leg), MULTI (>1 distinct), NO_SWAPS (pool never traded), NEITHER (swaps exist but the graduate mint is
    on neither leg -> pool/mint mismatch, flagged not used).
  * decimals are known only for wSOL (9) and USDC (6); every other quote gets seed_quote=NULL (not guessed) and is listed in the report for manual decimals.
  * seed_quote = graduate.sol_amount / 10^decimals; seed_class applies only to wSOL-quoted pools using the idea25b cutoffs
    (TINY <1, MID 1-80, NORMAL 80-90, HIGH >90 SOL). USDC pools get seed_usdc and class 'USDC'; other quotes get 'OTHERQUOTE'; no swaps 'NO_SWAPS'.
Output: out/quote_mint/graduate_quote_mint.parquet + csv summaries + run output.

Usage: python quote_mint_classifier.py --self-test | --data-root <date_dir>
"""
import argparse, os, sys
import duckdb

W = "So11111111111111111111111111111111111111112"
U = "EPjFWdd5AufqSSqeM2qN1xzybapC8G4wEGGkZwyTDt1v"
OUT = "out/quote_mint"
DEC = {W: 9, U: 6}


def classify(status, quote, seed_raw):
    """Pure function mirroring the SQL: returns (seed_class, seed_quote)."""
    if status == "NO_SWAPS":
        return "NO_SWAPS", None
    if status in ("MULTI", "NEITHER"):
        return status, None
    if quote == W:
        s = seed_raw / 1e9
        return ("TINY" if s < 1 else "MID" if s < 80 else "NORMAL" if s <= 90 else "HIGH"), s
    if quote == U:
        return "USDC", seed_raw / 1e6
    return "OTHERQUOTE", None


def self_test():
    ok = []
    t = lambda n, c: ok.append((n, bool(c)))
    t("wSOL 85 -> NORMAL", classify("SINGLE", W, 85e9) == ("NORMAL", 85.0))
    t("wSOL 0.1 -> TINY", classify("SINGLE", W, 1e8)[0] == "TINY")
    t("wSOL 1 -> MID, 80 -> NORMAL, 90 -> NORMAL, 91 -> HIGH",
      classify("SINGLE", W, 1e9)[0] == "MID" and classify("SINGLE", W, 80e9)[0] == "NORMAL"
      and classify("SINGLE", W, 90e9)[0] == "NORMAL" and classify("SINGLE", W, 91e9)[0] == "HIGH")
    t("USDC raw 291e6 -> 291 USDC, class USDC (never a SOL class)", classify("SINGLE", U, 291e6) == ("USDC", 291.0))
    t("unknown quote -> OTHERQUOTE with NULL seed (no guessed decimals)", classify("SINGLE", "Xs123", 5e8) == ("OTHERQUOTE", None))
    t("no swaps / multi / neither pass through", classify("NO_SWAPS", None, 1)[0] == "NO_SWAPS" and classify("MULTI", None, 1)[0] == "MULTI" and classify("NEITHER", None, 1)[0] == "NEITHER")
    # SQL known-answer on a toy table
    c = duckdb.connect()
    c.execute("create table g as select * from (values ('m1','p1'),('m2','p2'),('m3','p3'),('m4','p4'),('m5','p5')) t(mint,pool)")
    c.execute(f"""create table s as select * from (values
        ('p1','m1','{W}'),('p1','{W}','m1'),          -- wSOL pool
        ('p2','m2','{U}'),                            -- USDC pool
        ('p3','m3','{W}'),('p3','m3','{U}'),          -- MULTI
        ('p5','Z','Y')                                -- NEITHER
        ) t(pool,input_mint,output_mint)""")
    r = c.execute(f"""with legs as (
        select g.pool, g.mint, case when s.input_mint=g.mint then s.output_mint when s.output_mint=g.mint then s.input_mint end q
        from g join s on s.pool=g.pool)
        select g.pool, count(distinct l.q) nq, count(l.pool) nrows, (select count(*) from s where s.pool=g.pool) nsw from g left join legs l on l.pool=g.pool group by g.pool, g.mint order by 1""").fetchall()
    d = {x[0]: x for x in r}
    t("toy: p1 single quote", d["p1"][1] == 1)
    t("toy: p3 multi quote", d["p3"][1] == 2)
    t("toy: p4 no swaps (nsw=0)", d["p4"][3] == 0)
    t("toy: p5 neither (swaps exist, no leg usable)", d["p5"][3] == 1 and d["p5"][1] == 0)
    n = sum(1 for _, k in ok if k)
    print(f"SELF-TEST: {n}/{len(ok)} passed")
    for name, k in ok:
        print(f"  [{'PASS' if k else 'FAIL'}] {name}")
    sys.exit(0 if n == len(ok) else 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--data-root")
    a = ap.parse_args()
    if a.self_test:
        self_test()
    os.makedirs(OUT, exist_ok=True)
    R = a.data_root
    con = duckdb.connect()
    con.execute("set threads=4; set memory_limit='9GB'; set preserve_insertion_order=false; set temp_directory='duckdb_tmp'")
    lines = []
    def out(s=""):
        print(s, flush=True); lines.append(s)

    con.execute(f"""create table g as select mint, any_value(pool) pool, any_value(sol_amount) seed_raw, any_value(mint_amount) tok_raw, min(block_time) gt
        from read_parquet('{R}/graduate/*.parquet') group by mint""")
    out(f"graduate mints: {con.execute('select count(*) from g').fetchall()[0][0]:,}")
    # per-pool legs (quote = leg that is not the graduate mint), counted per distinct quote
    con.execute(f"""create table q as select g.pool, s.q, count(*) n from g join (
          select pool, input_mint, output_mint from read_parquet('{R}/swap/*.parquet')) sw on sw.pool=g.pool
        cross join lateral (select case when sw.input_mint=g.mint then sw.output_mint when sw.output_mint=g.mint then sw.input_mint end q) s
        where s.q is not null group by g.pool, s.q""")
    con.execute(f"""create table nsw as select g.pool, count(*) n_swaps from g join read_parquet('{R}/swap/*.parquet') sw on sw.pool=g.pool group by g.pool""")
    con.execute(f"""create table t as select g.mint, g.pool, g.seed_raw, g.tok_raw, g.gt, coalesce(nsw.n_swaps,0) n_swaps,
        (select count(*) from q where q.pool=g.pool) n_quotes,
        (select arg_max(q.q, q.n) from q where q.pool=g.pool) quote_mint
        from g left join nsw using(pool)""")
    con.execute(f"""create table out_t as select mint, pool, quote_mint, n_swaps, seed_raw, tok_raw, gt,
        case when n_swaps=0 then 'NO_SWAPS' when n_quotes=0 then 'NEITHER' when n_quotes>1 then 'MULTI' else 'SINGLE' end quote_status,
        case when n_swaps=0 or n_quotes<>1 then NULL when quote_mint='{W}' then seed_raw/1e9 when quote_mint='{U}' then seed_raw/1e6 end seed_quote
        from t""")
    con.execute(f"""alter table out_t add column seed_class varchar""")
    con.execute(f"""update out_t set seed_class = case
        when quote_status<>'SINGLE' then quote_status
        when quote_mint='{W}' then case when seed_quote<1 then 'TINY' when seed_quote<80 then 'MID' when seed_quote<=90 then 'NORMAL' else 'HIGH' end
        when quote_mint='{U}' then 'USDC' else 'OTHERQUOTE' end""")
    con.execute(f"copy out_t to '{OUT}/graduate_quote_mint.parquet' (format parquet)")

    out("\n=== quote_status ===")
    out(con.execute("select quote_status, count(*) n from out_t group by 1 order by 2 desc").df().to_string(index=False))
    out("\n=== seed_class (wSOL pools classed by SOL seed; USDC and other quotes separated) ===")
    df = con.execute("select seed_class, count(*) n, round(100.0*count(*)/(select count(*) from out_t),2) pct, round(quantile_cont(n_swaps,0.5),0) med_swaps from out_t group by 1 order by 2 desc").df()
    out(df.to_string(index=False)); df.to_csv(f"{OUT}/seed_class_counts.csv", index=False)
    out("\n=== quote mints (top 15) ===")
    df2 = con.execute(f"""select quote_mint, count(*) pools, round(quantile_cont(seed_raw,0.5),0) median_seed_raw,
        round(quantile_cont(tok_raw/1e12,0.5),1) median_tok_M from out_t where quote_status='SINGLE' group by 1 order by 2 desc limit 15""").df()
    out(df2.to_string(index=False)); df2.to_csv(f"{OUT}/quote_mints_top.csv", index=False)
    out("\n=== MULTI-quote pools (a pool with >1 non-graduate leg: should be ~0) ===")
    out(str(con.execute("select count(*) from out_t where quote_status='MULTI'").fetchall()[0][0]))
    out("\n=== corrected share of 'tiny seed' among wSOL-quoted graduates ===")
    r = con.execute(f"""select count(*) filter (where seed_class='TINY'), count(*) filter (where quote_mint='{W}' and quote_status='SINGLE'), count(*) from out_t""").fetchall()[0]
    out(f"TINY={r[0]:,} of wSOL-quoted={r[1]:,} ({100*r[0]/r[1]:.2f}%); of ALL graduates {100*r[0]/r[2]:.2f}% (earlier uncorrected figure: 38.6% for <80 SOL)")
    open(f"{OUT}/quote_mint_run_output.txt", "w").write("\n".join(lines) + "\n")
    out("\nFINISHED")


if __name__ == "__main__":
    main()
