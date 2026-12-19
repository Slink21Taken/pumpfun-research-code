#!/usr/bin/env python3
"""
idea31v_s0.py -- #31 variant (custom-fee vs default-fee), STEP S0: build the per-mint fee table and CHARACTERIZE adoption. Counts / composition only (no outcome comparisons),
so that the pre-registration (idea31v PREREG.md) is written before any outcome is compared.
Per-mint creation-time fee = creator_fee_basis_points of the mint's EARLIEST trade (create events carry no fee fields). Mints with no trade have an unobserved fee (reported).
Outputs: out/idea31v/mint_fee.parquet, out/idea31v/s0_run_output.txt
Usage: python idea31v_s0.py --self-test | --root <snapshot p01_... dir>
"""
import argparse, os, sys, time
import numpy as np, pandas as pd, duckdb

OUT = "out/idea31v"
ONSET = "2026-09-09 19:40:00+00"
BUCKETS = [("0", 0, 0), ("30 (default)", 30, 30), ("1-29", 1, 29), ("31-100", 31, 100), ("101-300", 101, 300)]


def bucket(v):
    if pd.isna(v): return "unobserved"
    v = int(v)
    for n, lo, hi in BUCKETS:
        if lo <= v <= hi: return n
    return ">300/other"


def self_test():
    ok = []; t = lambda n, c: ok.append((n, bool(c)))
    t("bucket edges", [bucket(x) for x in [0, 30, 1, 29, 31, 100, 101, 300, 301]] == ["0", "30 (default)", "1-29", "1-29", "31-100", "31-100", "101-300", "101-300", ">300/other"])
    t("bucket missing (None, nan, pd.NA)", bucket(None) == "unobserved" and bucket(float("nan")) == "unobserved" and bucket(pd.NA) == "unobserved")
    con = duckdb.connect()
    con.execute("create table tr as select * from (values ('m1', timestamp '2026-09-10 00:00:02', 30), ('m1', timestamp '2026-09-10 00:00:01', 100), ('m2', timestamp '2026-09-10 00:00:05', 30)) t(mint, block_time, cfb)")
    r = con.execute("select mint, min_by(cfb, block_time) f, count(distinct cfb) nd from tr group by mint order by mint").fetchall()
    t("earliest-trade fee and distinct count", r == [("m1", 100, 2), ("m2", 30, 1)])
    n = sum(1 for _, k in ok if k); print(f"SELF-TEST idea31v_s0: {n}/{len(ok)} passed")
    for nm, k in ok: print(f"  [{'PASS' if k else 'FAIL'}] {nm}")
    sys.exit(0 if n == len(ok) else 1)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--self-test", action="store_true"); ap.add_argument("--root"); a = ap.parse_args()
    if a.self_test: self_test()
    os.makedirs(OUT, exist_ok=True); lines = []
    def out(s=""):
        print(s, flush=True); lines.append(str(s))
    R = a.root; t0 = time.time()
    con = duckdb.connect(); con.execute("set TimeZone='UTC'; set threads=4; set memory_limit='9GB'; set preserve_insertion_order=false; set temp_directory='duckdb_tmp'")
    con.execute(f"""create table cr as select mint, min_by(creator, block_time) creator, min(block_time) t_create, min_by(is_mayhem_mode, block_time) mayhem, min_by(token_program, block_time) token_program,
                    min_by(virtual_sol_reserves, block_time) v_sol0, min_by(virtual_token_reserves, block_time) v_tok0, min_by(token_total_supply, block_time) supply0
                    from read_parquet('{R}/*/create/*.parquet') group by mint""")
    con.execute(f"""create table fee as select mint, min(block_time) t_first_trade, min_by(creator_fee_basis_points, block_time) cfb, min_by(fee_basis_points, block_time) fb,
                    count(distinct creator_fee_basis_points) n_cfb, max(creator_fee_basis_points) cfb_max, count(*) n_trades
                    from read_parquet('{R}/*/trade/*.parquet') group by mint""")
    con.execute("create table gr as select mint, min(block_time) grad_time, min_by(sol_amount, block_time) grad_sol from read_parquet('" + R + "/*/graduate/*.parquet') group by mint")
    M = con.execute("select cr.*, fee.t_first_trade, fee.cfb, fee.fb, fee.n_cfb, fee.cfb_max, fee.n_trades, gr.grad_time, gr.grad_sol from cr left join fee using(mint) left join gr using(mint)").df()
    M["post"] = M.t_create >= pd.Timestamp(ONSET)
    M["bucket"] = [bucket(v) for v in M.cfb]
    M.to_parquet(f"{OUT}/mint_fee.parquet")
    out(f"[S0] mints (deduped creates) {len(M):,}; built in {time.time()-t0:.0f}s. Onset = {ONSET} UTC (custom fee values first seen ~19:46:57).")
    out(f"     with >=1 trade: {M.cfb.notna().sum():,} ({M.cfb.notna().mean():.3f}); created before onset {int((~M.post).sum()):,}, after {int(M.post.sum()):,}")
    for lab, s in [("PRE-onset creates", M[~M.post]), ("POST-onset creates", M[M.post])]:
        out(f"\n== {lab}: creation-time cfb bucket (earliest trade) by mayhem ==")
        tab = pd.crosstab(s.bucket, s.mayhem.map({False: "normal", True: "mayhem"}), margins=True)
        out(tab.to_string())
        out("   share with a trade (fee observed): " + ", ".join(f"{k}: {v:.3f}" for k, v in s.groupby(s.mayhem.map({False: 'normal', True: 'mayhem'})).cfb.apply(lambda x: x.notna().mean()).items()))
    P = M[M.post & M.cfb.notna()].copy()
    out(f"\n== POST-onset constancy of cfb within a mint: n_cfb distinct values ==")
    out(P.groupby("bucket").n_cfb.value_counts().unstack(fill_value=0).to_string())
    out("   (n_cfb>1: the fee changed during the mint's life; e.g. 0->30 reported earlier)")
    out(f"\n== POST-onset creates per day by bucket (normal-seed only), UTC ==")
    P["day"] = P.t_create.dt.tz_convert("UTC").dt.strftime("%m-%d")
    pn = P[~P.mayhem]
    out(pd.crosstab(pn.day, pn.bucket).to_string())
    out("\n== composition by bucket, POST-onset, normal only ==")
    g = pn.groupby("bucket").agg(n=("mint", "size"), token_program_2022_share=("token_program", lambda s: (s != s.mode().iloc[0]).mean()), v_sol0_median=("v_sol0", "median"), v_tok0_median=("v_tok0", "median"),
                                supply_median=("supply0", "median"), n_trades_median=("n_trades", "median"), grad_share=("grad_time", lambda s: s.notna().mean()), grad_sol_median=("grad_sol", lambda s: s.median()))
    out(g.to_string(float_format=lambda v: f"{v:,.4g}"))
    out("   token_program values: " + str(M.token_program.value_counts().head(5).to_dict()))
    out("\n== ADOPTERS (creators of POST-onset normal mints with a custom value, i.e. cfb not in {0,30}) ==")
    pn = pn.assign(custom=~pn.cfb.isin([0, 30]))
    cc = pn.groupby("creator").agg(n=("mint", "size"), n_custom=("custom", "sum"))
    adopters = cc[cc.n_custom > 0]
    out(f"   creators with >=1 post-onset normal mint: {len(cc):,}; adopters (>=1 custom): {len(adopters):,} ({len(adopters)/len(cc):.4f}); custom mints {int(adopters.n_custom.sum()):,} of {len(pn):,} ({pn.custom.mean():.4f})")
    top = adopters.sort_values("n_custom", ascending=False)
    out(f"   top-10 adopter creators hold {top.n_custom.head(10).sum()/adopters.n_custom.sum():.3f} of custom mints; top-100 {top.n_custom.head(100).sum()/adopters.n_custom.sum():.3f}; median custom mints per adopter {adopters.n_custom.median():.0f}")
    out(f"   adopters' share of their own post-onset mints that are custom: median {(adopters.n_custom/adopters.n).median():.3f}; share of adopters with 100% custom: {(adopters.n_custom==adopters.n).mean():.3f}")
    out(f"   adopters who ALSO have default-fee (cfb 0/30) post-onset mints (usable for within-creator contrasts): {int(((adopters.n-adopters.n_custom)>0).sum()):,}")
    out(f"   custom-mint values by distinct value per creator: " + str(pn[pn.custom].groupby('creator').cfb.nunique().value_counts().sort_index().head(8).to_dict()))
    out(f"   top custom cfb values: " + str(pn[pn.custom].cfb.value_counts().head(12).to_dict()))
    # pre-onset activity of adopters (need history for matching)
    pre = M[(~M.post) & (~M.mayhem)].groupby("creator").agg(n_pre=("mint", "size"))
    ad = adopters.join(pre, how="left").fillna({"n_pre": 0})
    out(f"   adopters with >=1 PRE-onset normal launch: {int((ad.n_pre>0).sum()):,} ({(ad.n_pre>0).mean():.3f}); non-adopters among post-onset creators with pre history: {int((cc.index.isin(pre.index) & ~cc.index.isin(adopters.index)).sum()):,}")
    out(f"\nDONE {time.time()-t0:.0f}s")
    open(f"{OUT}/s0_run_output.txt", "w").write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
