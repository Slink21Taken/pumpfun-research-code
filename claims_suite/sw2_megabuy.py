#!/usr/bin/env python3
"""sw2_megabuy.py -- SW2 (extended_validation.txt 19.1): megabuy share, sell-side and pool closure per 5-day block.
Uses the ORIGINAL functions reconcile_megabuy_share.per_mint and idea15b_sellside.analyse, and t3a_conservation's definitions (pumpswap rows, payload_hash dedup, ratio = wSOL out / wSOL in).
 --gate : original population (graduates and swaps of 2026-09_d01-12 only) and original follow-up (to the end of that table; pools with >= 48 h reported) -> G2
 default: SEP + B01..B12, every pool followed for exactly 48 h; pools whose 48 h pass the table end or touch a swap file hole > 30 min are excluded and counted."""
import sys, os, argparse; PROJ = "."; sys.path[:0] = [f"{PROJ}/claims_suite", PROJ]
import swap_lib as L, pandas as pd, numpy as np, reconcile_megabuy_share as RM, idea15b_sellside as SS
ap = argparse.ArgumentParser(); ap.add_argument("--gate", action="store_true"); ap.add_argument("--blocks", default="all"); a = ap.parse_args(); WS = L.WS; H48 = pd.Timedelta(hours=48)
def run(lab, g0, g1, only, hz):
    """hz None = follow to the table end (original); else a fixed follow-up."""
    con = L.connect(); gr = L.files("graduate", "2026-08-01", "2026-12-01", only)
    con.execute(f"""CREATE TABLE grad AS SELECT * FROM (SELECT mint, arg_min(pool, block_time) pool, min(slot) gslot, min(block_time) gt, arg_min(sol_amount, block_time) gsol, arg_min(mint_amount, block_time) gtok FROM read_parquet({gr!r}) GROUP BY mint)
        WHERE gt BETWEEN TIMESTAMPTZ '{g0}' AND TIMESTAMPTZ '{g1}'""")
    t1x = pd.Timestamp(g1) + (hz or pd.Timedelta(0)); sw = L.files("swap", g0, t1x if hz is not None else "2026-12-01", only); swg = L.files("swap", g0, pd.Timestamp(g1) + pd.Timedelta(minutes=5), only)
    con.execute(f"""CREATE TABLE swp5 AS SELECT s.pool, s.slot, s.input_mint, s.output_mint, s.input_amount, s.output_amount, s.trader, s.block_time, s.dex, g.mint, g.gsol FROM read_parquet({swg!r}) s JOIN grad g ON g.pool = s.pool WHERE s.slot BETWEEN g.gslot AND g.gslot + 5""")
    con.execute("CREATE VIEW swp AS SELECT * FROM swp5"); df = RM.per_mint(con); con.execute("DROP VIEW swp"); df["gt"] = pd.to_datetime(df["gt"], utc=True)
    con.execute(f"CREATE TABLE mb AS SELECT mint, trader, min(slot) mb_slot, min(block_time) mb_time FROM swp5 WHERE dex = 'pumpswap' AND input_mint = '{WS}' AND input_amount >= 1000e9 AND gsol BETWEEN 50e9 AND 120e9 GROUP BY 1, 2")
    cut = f"AND s.block_time <= g.gt + INTERVAL {int(hz.total_seconds())} SECOND" if hz is not None else ""
    con.execute(f"""CREATE TABLE swp AS SELECT DISTINCT ON (s.payload_hash) g.mint, g.gt, s.pool, s.trader, s.slot, s.tx_index, s.block_time, s.input_mint, s.output_mint, s.input_amount, s.output_amount
        FROM read_parquet({sw!r}) s JOIN (SELECT * FROM grad WHERE mint IN (SELECT mint FROM mb)) g ON g.pool = s.pool WHERE s.dex = 'pumpswap' {cut}""")
    A = con.execute(f"""SELECT mint, any_value(gt) gt, sum(CASE WHEN input_mint = '{WS}' THEN input_amount / 1e9 ELSE 0 END) s_in, sum(CASE WHEN output_mint = '{WS}' THEN output_amount / 1e9 ELSE 0 END) s_out, count(*) n FROM swp GROUP BY 1""").df()
    ts = con.execute(f"""SELECT mint, max(t) / nullif(sum(t), 0) top_seller FROM (SELECT mint, trader, sum(CASE WHEN output_mint = '{WS}' THEN output_amount / 1e9 ELSE 0 END) t FROM swp GROUP BY 1, 2) GROUP BY 1""").df()
    tend = pd.Timestamp(con.execute("SELECT max(block_time) FROM swp").fetchall()[0][0]) if hz is None else max(b for _, b in L._R["swap"].values())
    A = A.merge(ts, on="mint"); A["gt"] = pd.to_datetime(A["gt"], utc=True); A["ratio"] = A.s_out / A.s_in; A["runway_h"] = (tend - A["gt"]).dt.total_seconds() / 3600
    SS.analyse(con); pr = con.execute("SELECT mint, trader, n_sells, frac_tok_sold, buy_sol, sell_sol FROM pair2").df(); con.close(); return df, A, pr
def keep48(gt):
    tend = max(b for _, b in L.ranges("swap").values()) if "swap" not in L._R else max(b for _, b in L._R["swap"].values()); ok = gt + H48 <= tend
    for h0, h1 in L.holes("swap"): ok &= ~((gt < h1) & (gt + H48 > h0))
    return ok
if a.gate:
    P = L.Log(f"{L.OUT}/sw2_gate.txt"); D = "2026-09_d01-12"; df, A, pr = run("GATE", "2026-08-01 00:00:00+00", "2026-12-01 00:00:00+00", D, None)
    n = df[df.normal_seed]; m = n.max_buy_sol >= 1000; c = n["gt"].between(pd.Timestamp("2026-09-07 16:30", tz="UTC"), pd.Timestamp("2026-09-12 15:14", tz="UTC")); r = A[A.runway_h >= 48]
    chk = {"megabuy mints": (pr.mint.nunique(), 1140), "megabuy / normal-seed (whole d01-12)": (f"{m.sum()}/{len(n)}", "1140/6891"), "megabuy / normal-seed (clean window)": (f"{(m & c).sum()}/{c.sum()}", "640/3237"),
           "pools >= 48 h runway": (len(r), 879), "share within +-5% (>= 48 h)": (round(((r.ratio - 1).abs() <= .05).mean(), 3), .785), "median out/in (>= 48 h)": (round(r.ratio.median(), 3), 1.020), "share out/in < 0.5": (round((r.ratio < .5).mean(), 3), .114),
           "top single seller share median": (round(r.top_seller.median(), 3), .444), "pairs never sold (%)": (round(100 * (pr.n_sells == 0).mean(), 1), 47.5)}
    for k, (x, y) in chk.items(): P(f"  {k}: {x}   logged {y}   {'OK' if str(x) == str(y) else 'DIFFERENT'}")
    P("GATE G2 " + ("PASS" if all(str(x) == str(y) for x, y in chk.values()) else "FAIL")); sys.exit()
P = L.Log(f"{L.OUT}/sw2_megabuy.txt"); rows = []; L.files("swap", "2026-08-01", "2026-08-02"); P(f"swap file holes > 30 min: {[(str(x), str(y)) for x, y in L.holes('swap')]}")
for lab in ["SEP"] + (L.BLOCKS if a.blocks == "all" else a.blocks.split(",")):
    df, A, pr = run(lab, *L.WIN[lab], None, H48); n = df[df.normal_seed]; k = keep48(A["gt"]); B = A[k]; q = pr[pr.mint.isin(set(B.mint))]
    df.to_parquet(f"{L.OUT}/sw2_permint_{lab}.parquet"); A.assign(kept=k).to_parquet(f"{L.OUT}/sw2_pools_{lab}.parquet"); pr.to_parquet(f"{L.OUT}/sw2_pairs_{lab}.parquet")
    rows.append({"window": lab, "normal_seed": len(n), "megabuy": int((n.max_buy_sol >= 1000).sum()), "mega_share": (n.max_buy_sol >= 1000).mean(), "ge20_share": (n.max_mult5 >= 20).mean(), "pools": len(A), "pools_48h": len(B), "excluded": int((~k).sum()),
                 "never_sold": (q.n_sells == 0).mean() if len(q) else np.nan, "closed5": ((B.ratio - 1).abs() <= .05).mean() if len(B) else np.nan, "median_ratio": B.ratio.median(), "lt_half": (B.ratio < .5).mean() if len(B) else np.nan, "top_seller": B.top_seller.median(), "median_in_sol": B.s_in.median()})
    P(" ".join(f"{x}={(f'{y:.4f}' if isinstance(y, float) else y)}" for x, y in rows[-1].items())); pd.DataFrame(rows).to_csv(f"{L.OUT}/sw2_megabuy.csv", index=False)
P("FINISHED")
