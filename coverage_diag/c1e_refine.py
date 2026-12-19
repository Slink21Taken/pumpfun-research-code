#!/usr/bin/env python3
"""c1e_refine.py -- Round 5, Part 1, step 1C-2 (POST HOC refinement; declared in extended_validation.txt section 12 BEFORE it was run, after the frozen-rule result of c1d_classify.py was read).
WHY: c1d's frozen rule calls an instruction NAME event-producing if it occurs in >= 1% of the controls.  CloseUserVolumeAccumulator and ClaimCashback pass that test only because they appear INSIDE
Buy/Sell transactions; as stand-alone transactions they produce no trade/create/graduate event (0 stand-alone controls).  The frozen rule therefore counts some non-event misses as event misses
(a conservative, LOWER bound on recall).  The refinement uses the instruction-name SET of each transaction: EVENT-FAMILY := the set contains a name starting with Buy, Sell or Create.
The check that this is the right family: every control (a transaction that IS in the corpus) must be in the family (reported below; if not, the refinement is rejected).
ESTIMATOR: each sampled miss i in window w carries weight N_w / s_w (N_w = missing successful transactions in the window, s_w = readable sampled misses of the window); hits H come from the census.
  recall = H / (H + sum_i w_i * e_i).  CI: two-stage bootstrap (resample the 28 windows with replacement, then the sampled misses inside each resampled window), 2,000 resamples, seed 20261208.
Strata: date_dir, hour-of-day stratum, slot-density tercile (transactions per block), and instruction family (Buy*, Sell*) via the controls' family shares.
READ-ONLY on the data; public RPC results come from the cache written by c1d_classify.py (no new RPC calls).  Output: out/coverage/census_refined.txt, census_refined_by_stratum.csv."""
import glob, json, re
import numpy as np, pandas as pd
PROJ = "."; OUT = f"{PROJ}/out/coverage"; SEED = 20261208
LOG = open(f"{OUT}/census_refined.txt", "w")
def P(*a):
    s = " ".join(str(x) for x in a); print(s, flush=True); LOG.write(s + "\n"); LOG.flush()
smp = pd.read_csv(f"{OUT}/census_class_sample.csv"); miss = pd.read_csv(f"{OUT}/census_missing.csv"); win = pd.read_csv(f"{OUT}/census_by_window.csv")
cache = json.load(open(f"{OUT}/c1d_cache.json"))
slots = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(f"{OUT}/census/slots_*.csv"))], ignore_index=True); slots = slots[slots.status == "ok"]
slots["tier"] = pd.qcut(slots.n_txs.rank(method="first"), 3, labels=["low", "mid", "high"])
tier_of = {(r.wid, r.slot): r.tier for r in slots.itertuples()}
FAM = re.compile(r"^(Buy|Sell|Create)")
def names_of(sig):
    c = cache.get(sig)
    if not c or c.get("status") != "ok": return None
    return [n for n in c.get("names", [])]
smp["names"] = smp.sig.map(names_of)
ctr = smp[smp.kind == "control"].copy(); ms = smp[smp.kind == "miss"].copy()
ctr_u = ctr[ctr.names.notna()]; ms_r = ms[ms.names.notna()].copy()
def in_family(names): return any(FAM.match(n) for part in names for n in part.split("+"))
ctr_u = ctr_u.assign(fam=ctr_u.names.map(in_family)); ms_r = ms_r.assign(fam=ms_r.names.map(in_family))
P(f"# c1e_refine: controls readable {len(ctr_u)} of {len(ctr)}; sampled misses readable {len(ms_r)} of {len(ms)} (unreadable are excluded and counted)")
P(f"CHECK (refinement accepted only if 100%): controls whose instruction set has a Buy*/Sell*/Create* name: {int(ctr_u.fam.sum())} of {len(ctr_u)} ({100*ctr_u.fam.mean():.2f}%)")
nf = ctr_u[~ctr_u.fam]
if len(nf): P("  controls outside the family:", nf.names.map(lambda x: "+".join(x)).value_counts().to_dict())
P(f"sampled misses in the family: {int(ms_r.fam.sum())} of {len(ms_r)} ({100*ms_r.fam.mean():.2f}%); the rest are non-event instructions / account-only (see census_classes.txt)")
# weights per window
Nw = miss.groupby("wid").size(); sw = ms_r.groupby("wid").size(); ms_r["w"] = ms_r.wid.map(lambda w: Nw[w] / sw[w])
ms_r["slot"] = ms_r.sig.map(dict(zip(miss.signature, miss.slot))); ms_r["tier"] = [tier_of.get((r.wid, r.slot)) for r in ms_r.itertuples()]
win = win.set_index("wid"); ms_r["dd"] = ms_r.wid.map(win.dd); ms_r["stratum"] = ms_r.wid.map(win.stratum)
tr = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(f"{OUT}/census/truth_*.csv"))], ignore_index=True); tr = tr[~tr.failed].drop_duplicates("signature")
missset = set(miss.signature); tr["hit"] = ~tr.signature.isin(missset); tr["tier"] = [tier_of.get((r.wid, r.slot)) for r in tr.itertuples()]
hits = tr[tr.hit]; hw = hits.groupby("wid").size()
def recall(sel_win, sel_ms, H):
    M = float((sel_ms.w * sel_ms.fam).sum()); return H / (H + M), M
def boot(wids, ms_sub, n=2000, key=None):
    rng = np.random.default_rng(SEED); out = []
    groups = {w: ms_sub[ms_sub.wid == w] for w in wids}
    for _ in range(n):
        ws = rng.choice(wids, size=len(wids), replace=True); H = 0.0; M = 0.0
        for w in ws:
            g = groups[w]; H += hw.get(w, 0)
            if len(g): idx = rng.integers(0, len(g), len(g)); gg = g.iloc[idx]; M += float((gg.w * gg.fam).sum())
        out.append(H / (H + M) if H + M > 0 else np.nan)
    return np.nanpercentile(out, [2.5, 97.5])
rows = []
def report(name, wids, ms_sub, H):
    r, M = recall(wids, ms_sub, H); lo, hi = boot(list(wids), ms_sub) if len(wids) > 1 else (np.nan, np.nan)
    rows.append({"stratum": name, "windows": len(wids), "hits": H, "est_family_misses": round(M, 1), "recall_family": r, "ci_lo": lo, "ci_hi": hi, "sampled_misses": len(ms_sub), "sampled_in_family": int(ms_sub.fam.sum())})
    P(f"  {name:22s} windows {len(wids):2d}  hits {H:6,}  est. family misses {M:8.1f}  recall {100*r:7.3f}%  [{100*lo:.3f}, {100*hi:.3f}]  (sampled misses {len(ms_sub)}, in family {int(ms_sub.fam.sum())})")
P("\nREFINED RECALL (event family = instruction set contains Buy*/Sell*/Create*; weights N_w / s_w; two-stage bootstrap, 2,000):")
allw = list(win.index); report("ALL", allw, ms_r, len(hits))
P("by date_dir:")
for dd, g in win.groupby("dd"): report(dd, list(g.index), ms_r[ms_r.wid.isin(g.index)], int(sum(hw.get(w, 0) for w in g.index)))
P("by hour-of-day stratum:")
for st, g in win.groupby("stratum"): report(st, list(g.index), ms_r[ms_r.wid.isin(g.index)], int(sum(hw.get(w, 0) for w in g.index)))
P("by slot density tercile (transactions in the block; weights restricted to the tercile's sampled misses, window weights unchanged):")
for t in ["low", "mid", "high"]:
    sub = ms_r[ms_r.tier == t]; H = int((hits.tier == t).sum()); wids = list(sub.wid.unique())
    # window weight N_w/s_w stays the window's; the tercile's missing count is estimated as sum of weights of its sampled misses
    r, M = recall(wids, sub, H); rows.append({"stratum": f"tercile_{t}", "windows": len(wids), "hits": H, "est_family_misses": round(M, 1), "recall_family": r, "ci_lo": np.nan, "ci_hi": np.nan, "sampled_misses": len(sub), "sampled_in_family": int(sub.fam.sum())})
    P(f"  tercile {t:4s}: hits {H:6,}  est. family misses {M:8.1f}  recall {100*r:7.3f}%  (sampled misses {len(sub)}, in family {int(sub.fam.sum())}; n_txs {int(slots[slots.tier==t].n_txs.min())}-{int(slots[slots.tier==t].n_txs.max())})")
P("by instruction family (hits split by the controls' family shares; misses by the sampled in-family names):")
def fam_of(names):
    s = {n for part in names for n in part.split("+")}; out = set()
    for n in s:
        if n.startswith("Buy"): out.add("Buy*")
        elif n.startswith("Sell"): out.add("Sell*")
        elif n.startswith("Create"): out.add("Create*")
    return "+".join(sorted(out)) if out else None
ctr_u = ctr_u.assign(f=ctr_u.names.map(fam_of)); ms_r["f"] = ms_r.names.map(fam_of)
H_all = len(hits)
for f in ["Buy*", "Sell*", "Create*", "Buy*+Create*", "Buy*+Sell*"]:
    q = float((ctr_u.f == f).mean()); Hf = q * H_all; Mf = float(ms_r[ms_r.f == f].w.sum())
    if Hf + Mf > 0: P(f"  {f:14s} controls {int((ctr_u.f == f).sum()):3d} ({100*q:5.1f}%)  est. hits {Hf:8.0f}  est. misses {Mf:7.1f}  recall {100*Hf/(Hf+Mf):7.3f}%   (sampled misses in class {int((ms_r.f == f).sum())})")
pd.DataFrame(rows).to_csv(f"{OUT}/census_refined_by_stratum.csv", index=False)
P("\nFROZEN-RULE comparison (name-based, >= 1% of controls): see census_classes.txt (96.390% [95.820, 96.893]).")
LOG.close()
