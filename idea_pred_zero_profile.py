#!/usr/bin/env python3
"""
idea_pred_zero_profile.py -- profile of the zero-reserve trade rows (virtual_sol_reserves = 0 and sol_amount = 0) inside the first t0 = 60 s of every launch of out/idea_pred/features_t0_60.parquet.
Questions: (1) are zero rows all-or-nothing within a launch? (2) can a zero row come AFTER a valid-reserve row? (3) which launches contain them (mayhem / token-2022 / instruction)?  Outcome-free (no label is used) except block Z4 which uses TRAIN+VALIDATION labels only.
Usage: python idea_pred_zero_profile.py --self-test | --run
"""
import argparse, glob, os, sys, time
import numpy as np, pandas as pd, duckdb
OUT = "out/idea_pred"


def classify(df):
    """df per launch: n_zero, n_valid, first_valid_ord, last_zero_ord -> class: none / all_zero / mixed_zero_first / mixed_interleaved / no_trades; a zero row AFTER a valid one means interleaved."""
    df = df.assign(**{k: df[k].astype(float) for k in ("n_zero", "n_valid", "first_valid_ord", "last_zero_ord")})          # nullable Int64 / NA from DuckDB + pandas 3 -> plain floats
    cls = np.where((df.n_zero + df.n_valid) == 0, "no_trades", np.where(df.n_zero == 0, "valid_only", np.where(df.n_valid == 0, "all_zero", np.where(df.last_zero_ord < df.first_valid_ord, "mixed_zero_then_valid", "mixed_interleaved"))))
    return pd.Series(cls, index=df.index)


def self_test():
    ok = []; t = lambda nm, c: ok.append((nm, bool(c)))
    d = pd.DataFrame(dict(n_zero=[0, 0, 3, 2, 2, 1], n_valid=[0, 4, 0, 5, 5, 3], first_valid_ord=[np.nan, 1, np.nan, 10, 10, 5], last_zero_ord=[np.nan, np.nan, 7, 4, 12, 6]))
    t("classify(): no trades / valid only / all zero / zero rows then valid rows / zero row AFTER a valid row (interleaved)", classify(d).tolist() == ["no_trades", "valid_only", "all_zero", "mixed_zero_then_valid", "mixed_interleaved", "mixed_interleaved"])
    d2 = pd.DataFrame(dict(n_zero=pd.array([0, 2], dtype="Int64"), n_valid=pd.array([3, pd.NA], dtype="Int64"), first_valid_ord=pd.array([5, pd.NA], dtype="Int64"), last_zero_ord=pd.array([pd.NA, 9], dtype="Int64")))
    t("classify() accepts nullable Int64 / NA columns as returned by DuckDB under pandas 3", classify(d2.assign(n_valid=d2.n_valid.fillna(0))).tolist() == ["valid_only", "all_zero"])
    nn = sum(1 for _, k in ok if k); print(f"SELF-TEST idea_pred_zero_profile: {nn}/{len(ok)} passed")
    for nm, k in ok: print(f"  [{'PASS' if k else 'FAIL'}] {nm}")
    sys.exit(0 if nn == len(ok) else 1)


def run():
    t00 = time.time(); lines = []
    def out(s=""): print(s, flush=True); lines.append(str(s))
    R = glob.glob("hf_cache/datasets--Slinky21--Pumpfun_v2_dataset/snapshots/*/p01_2026-08_to_2026-11")[0]; con = duckdb.connect(); con.execute("set TimeZone='UTC'; set threads=4; set memory_limit='8GB'")
    F = pd.read_parquet(f"{OUT}/features_t0_60.parquet", columns=["mint", "t", "mayhem", "token22", "grad_by_t0", "y_grad", "n_tr"]); con.register("F", F)
    out("ZERO-RESERVE ROW PROFILE inside the first 60 s of each launch (features_t0_60 population; rows with virtual_sol_reserves = 0)")
    df = con.execute(f"""with e as (select f.mint, t.ix_name, (t.virtual_sol_reserves = 0 or t.virtual_token_reserves = 0) z, t.slot * 1000000 + coalesce(t.tx_index, 0) ord
                          from read_parquet('{R}/*/trade/*.parquet') t join F f on t.mint = f.mint and t.block_time >= f.t and t.block_time <= f.t + interval 60 second)
                        select mint, count(*) filter (where z) n_zero, count(*) filter (where not z) n_valid, min(ord) filter (where not z) first_valid_ord, max(ord) filter (where z) last_zero_ord,
                               count(*) filter (where z and ix_name = 'buy') zb, count(*) filter (where z and ix_name = 'buy_exact_quote_in') zq, count(*) filter (where z and ix_name = 'sell') zs from e group by mint""").df()
    d = F.merge(df, on="mint", how="left"); d["n_zero"] = d.n_zero.astype(float).fillna(0); d["n_valid"] = d.n_valid.astype(float).fillna(0); d["cls"] = classify(d); out(f"  launches {len(d):,}; launches with a trade in the first 60 s {int(((d.n_zero + d.n_valid) > 0).sum()):,}   ({time.time() - t00:.0f}s)")
    elig = d[~d.grad_by_t0]
    out("  Z1 launch classes among eligible launches (not graduated by t0), by mayhem:"); out(elig.groupby(["mayhem", "cls"]).size().unstack(fill_value=0).to_string())
    z = elig[elig.n_zero > 0]; out(f"  Z2 launches with >= 1 zero row: {len(z):,}; of them all-zero {float((z.cls == 'all_zero').mean()):.4f}, zero-then-valid {float((z.cls == 'mixed_zero_then_valid').mean()):.4f}, interleaved (zero row AFTER a valid row) {float((z.cls == 'mixed_interleaved').mean()):.4f}")
    out(f"       zero rows per launch among them: mean {z.n_zero.mean():.2f}, median {z.n_zero.median():.0f}; instruction mix of the zero rows: buy {int(z.zb.sum()):,}, buy_exact_quote_in {int(z.zq.sum()):,}, sell {int(z.zs.sum()):,}")
    out("  Z3 share of eligible launches that are ALL-ZERO, by month-day period of creation:"); e2 = elig.assign(per=pd.cut(elig.t, pd.to_datetime(["2026-08-01", "2026-09-08", "2026-09-12", "2026-09-17", "2026-09-27", "2026-10-09"], utc=True), labels=["<09-08", "09-08..09-11", "09-12..09-16", "09-17..09-26 (val)", "test"], right=False)); out(e2.groupby("per", observed=True).apply(lambda g: pd.Series(dict(n=len(g), all_zero=float((g.cls == "all_zero").mean()), mixed=float(g.cls.str.startswith("mixed").mean()))), include_groups=False).round(4).to_string())
    tv = elig[elig.t < pd.Timestamp("2026-09-27", tz="UTC")]; out("  Z4 (TRAIN+VALIDATION labels only) graduation rate by class, non-mayhem: " + str(tv[~tv.mayhem].groupby("cls").y_grad.agg(["size", "mean"]).round(5).to_dict("index")))
    out(f"[done] {time.time() - t00:.0f}s"); open(f"{OUT}/zero_profile_output.txt", "w").write("\n".join(lines) + "\n")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--self-test", action="store_true"); ap.add_argument("--run", action="store_true"); a = ap.parse_args()
    if a.self_test: self_test()
    if a.run: run()
