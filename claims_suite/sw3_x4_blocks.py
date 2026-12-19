#!/usr/bin/env python3
"""sw3_x4_blocks.py -- SW3 (extended_validation.txt 19.1): runs the ORIGINAL improvements_diag/imp23_x4_pnl_pumpswap_exits.py with replaced constants, per window.
 --gate : original constants and file scope (trade files of 2026-09_d01-12, swap files local on 2026-12-08), no comparability fix -> G3
 default: SEP + blocks with the comparability fixes of 19.1 (follow-up cut, trade dedup by payload_hash, graduations up to the end of the follow-up, files limited to the window)."""
import sys, os, argparse, time; PROJ = "."; sys.path[:0] = [f"{PROJ}/claims_suite", f"{PROJ}/improvements_diag", PROJ]
import swap_lib as L, imp_common as C, pandas as pd, numpy as np
from scipy import stats
ap = argparse.ArgumentParser(); ap.add_argument("--gate", action="store_true"); ap.add_argument("--blocks", default="all"); a = ap.parse_args(); SRC = open(f"{PROJ}/improvements_diag/imp23_x4_pnl_pumpswap_exits.py").read(); C0_ = C.connect; CF = C.files
C.connect = lambda mem="4GB", threads=3: C0_("4GB", 3)
def sub(s, old, new, n=1):
    assert s.count(old) == n, (old[:60], s.count(old)); return s.replace(old, new)
def run(lab, c0, gate=False):
    s = SRC; C.OUT = f"{L.OUT}/x4/{'GATE' if gate else lab}"; os.makedirs(C.OUT, exist_ok=True)
    if gate:
        end = "2026-09-12 15:14:00+00"; C.files = lambda t, dd=None: [f for f in CF(t, dd) if t != "swap" or "/2026-09_d01-12/" in f or os.path.basename(f) in ("swap_20260816T140236.parquet", "swap_20260817T020245.parquet", "swap_20261001T152622.parquet")]
    else:
        t0 = pd.Timestamp(c0); c1 = (t0 + pd.Timedelta(hours=72)).strftime(L.F); end = (t0 + pd.Timedelta(hours=107, minutes=44)).strftime(L.F)
        s = sub(s, 'C0, C1, END = "2026-09-08 03:30:00+00", "2026-09-11 03:30:00+00", "2026-09-12 15:14:00+00"', f'C0, C1, END = "{c0}", "{c1}", "{end}"')
        s = sub(s, '("2026-09-08", "2026-09-09", "2026-09-10")', repr(tuple((t0 + pd.Timedelta(days=i)).strftime("%Y-%m-%d") for i in range(3))))
        s = sub(s, "FROM read_parquet({trf!r}) t WHERE", "FROM (SELECT DISTINCT ON (payload_hash) * FROM read_parquet({trf!r}) WHERE block_time >= TIMESTAMPTZ '{C0}' AND block_time <= TIMESTAMPTZ '{END}' AND mint IN (SELECT mint FROM cre)) t WHERE")
        s = sub(s, "WHERE dex = 'pumpswap' AND block_time >= TIMESTAMPTZ '{C0}' AND", "WHERE dex = 'pumpswap' AND block_time >= TIMESTAMPTZ '{C0}' AND block_time <= TIMESTAMPTZ '{END}' AND")
        s = sub(s, "WHERE mint IN (SELECT mint FROM cre) GROUP BY 1\")", "WHERE mint IN (SELECT mint FROM cre) GROUP BY 1 HAVING min(block_time) <= TIMESTAMPTZ '{END}'\")")
        C.files = lambda t, dd=None: L.files(t, c0, end) if t in ("trade", "swap") else CF(t, dd)
    t_ = time.time(); g = {"__name__": "__main__"}; exec(compile(s, "imp23.py", "exec"), g); T, r, W = g["T"], g["r"], g["W"]; n = T.iloc[0]; top = lambda c: set(W.nlargest(100, c).u); G = r[r.grad == True].iloc[0]
    return {"window": lab, "c0": c0, "end": end, "positions": int(n.positions), "open_in_grad": n.share_OPEN_curve_positions_in_graduated, "closed_on_ps": n.share_open_graduated_closed_on_pumpswap, "spearman": stats.spearmanr(W.pnl_c, W.pnl_f)[0],
            "top100_overlap": len(top("pnl_c") & top("pnl_f")) / 100, "sign_change": float(np.mean(np.sign(W.pnl_c) != np.sign(W.pnl_f))), "gt0_with_ps": G.share_gt0_with_pumpswap, "median_ret_ps": G.median_ret_with_pumpswap,
            "top100_gain": g["gall"].g.head(100).sum() / g["tot_g"], "wallets": len(W), "seconds": round(time.time() - t_)}
if a.gate:
    P = L.Log(f"{L.OUT}/sw3_gate.txt"); x = run("SEP", "2026-09-08 03:30:00+00", True)
    ref = {"positions": 1962910, "open_in_grad": .411901, "closed_on_ps": .666569, "spearman": .823, "top100_overlap": .82, "sign_change": .093, "gt0_with_ps": .623809, "median_ret_ps": .113481, "top100_gain": .502, "wallets": 63788}; ok = True
    for k, y in ref.items(): d = abs(x[k] - y) / y; ok &= d <= .01; P(f"  {k}: {x[k]:.6g}   logged {y}   rel diff {d:.4f}")
    P(f"GATE G3 {'PASS' if ok else 'FAIL'}"); sys.exit()
done = pd.read_csv(f"{L.OUT}/sw3_x4.csv").to_dict("records") if os.path.exists(f"{L.OUT}/sw3_x4.csv") else []   # 2026-12-12: resumable after the out-of-memory kill at B11 (D70); finished windows are kept, not recomputed
P = L.Log(f"{L.OUT}/sw3_x4_resume.txt" if done else f"{L.OUT}/sw3_x4.txt"); rows = done
for lab in ["SEP"] + (L.BLOCKS if a.blocks == "all" else a.blocks.split(",")):
    if lab in {r["window"] for r in rows}: continue
    c0 = "2026-09-08 03:30:00+00" if lab == "SEP" else L.WIN[lab][0]; rows.append(run(lab, c0)); P(" ".join(f"{x}={(f'{y:.4f}' if isinstance(y, float) else y)}" for x, y in rows[-1].items())); pd.DataFrame(rows).to_csv(f"{L.OUT}/sw3_x4.csv", index=False)
P("FINISHED")
