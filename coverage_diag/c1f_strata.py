#!/usr/bin/env python3
"""c1f_strata.py -- Round 5, Part 1, step 1C-3 (POST HOC, descriptive; declared in extended_validation.txt section 12 on 2026-12-09 BEFORE it was run).
WHY: the frozen step-1D rule (plan 5.4) judges POOLED and PER-STRATUM recall, but c1d_classify.py printed only the pooled frozen-rule number (96.390%).  c1e_refine.py (set rule) showed that
all 36 in-family sampled misses sit in ONE window (2026-09_d13-24_h00, 2026-09-18 05:22-05:52 UTC) where whole slots are missing.  This script prints, with the SAME estimator as c1e
(weights N_w / s_w, two-stage bootstrap over windows then sampled misses, 2,000 resamples, seed 20261208):
  (1) per-stratum recall under BOTH rules: FROZEN name rule (a miss is an event miss iff its pump instruction names contain a name that occurs in >= 1% of readable controls -- recomputed here
      from the controls exactly as c1d did) and the REFINED set rule (name starting with Buy / Sell / Create);  strata = date_dir, hour-of-day stratum, slot-density tercile;
  (2) a per-window table: truth, hits, misses, sampled, frozen-rule and set-rule event misses, recall under both rules, and WHOLE-SLOT LOSSES = slots with >= 3 successful truth transactions and 0 hits
      (under independent per-transaction loss at the measured rate such a slot is essentially impossible: it marks block-level dropout);
  (3) a sensitivity row (post hoc, NOT primary): pooled recall under both rules excluding windows with >= 1 whole-slot loss.
The FROZEN thresholds (>= 99% robust / 95-99% sensitivity / < 95% limited) are applied to the frozen-rule numbers in step 1D; this script only measures.  Read-only; no RPC (cache of c1d).
Outputs: out/coverage/c1f_strata.txt, c1f_by_stratum.csv, c1f_by_window.csv."""
import glob, json, re
import numpy as np, pandas as pd
PROJ = "."; OUT = f"{PROJ}/out/coverage"; SEED = 20261208; NBOOT = 2000
LOG = open(f"{OUT}/c1f_strata.txt", "w")
def P(*a):
    s = " ".join(str(x) for x in a); print(s, flush=True); LOG.write(s + "\n"); LOG.flush()
smp = pd.read_csv(f"{OUT}/census_class_sample.csv"); miss = pd.read_csv(f"{OUT}/census_missing.csv"); win = pd.read_csv(f"{OUT}/census_by_window.csv").set_index("wid")
cache = json.load(open(f"{OUT}/c1d_cache.json"))
slots = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(f"{OUT}/census/slots_*.csv"))], ignore_index=True); slots = slots[slots.status == "ok"].copy()
slots["tier"] = pd.qcut(slots.n_txs.rank(method="first"), 3, labels=["low", "mid", "high"]); tier_of = {(r.wid, r.slot): r.tier for r in slots.itertuples()}
def names(sig):
    c = cache.get(sig)
    return None if (not c or c.get("status") != "ok") else {n for part in c["names"] for n in part.split("+")}
smp["nm"] = smp.sig.map(names)
ctr = smp[(smp.kind == "control") & smp.nm.notna()]; ms = smp[(smp.kind == "miss") & smp.nm.notna()].copy()
# FROZEN rule, recomputed from the controls as c1d did: a name is event-producing iff it occurs in >= 1% of readable controls
cnt = pd.Series([n for s in ctr.nm for n in s]).value_counts(); EVENT = set(cnt[cnt >= 0.01 * len(ctr)].index)
P(f"# c1f_strata {pd.Timestamp.now(tz='UTC'):%Y-%m-%d %H:%M:%S} UTC: readable controls {len(ctr)}, readable sampled misses {len(ms)}")
P(f"FROZEN-rule event-producing names (>= 1% of controls, recomputed): {sorted(EVENT)}")
FAM = re.compile(r"^(Buy|Sell|Create)")
ms["e_frozen"] = ms.nm.map(lambda s: len(s & EVENT) > 0).astype(float); ms["e_set"] = ms.nm.map(lambda s: any(FAM.match(n) for n in s)).astype(float)
Nw = miss.groupby("wid").size(); sw = ms.groupby("wid").size(); ms["w"] = ms.wid.map(lambda w: Nw[w] / sw[w])
slot_of = dict(zip(miss.signature, miss.slot)); ms["slot"] = ms.sig.map(slot_of); ms["tier"] = [tier_of.get((r.wid, r.slot)) for r in ms.itertuples()]
tr = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(f"{OUT}/census/truth_*.csv"))], ignore_index=True); tr = tr[~tr.failed].drop_duplicates("signature")
tr["hit"] = ~tr.signature.isin(set(miss.signature)); tr["tier"] = [tier_of.get((r.wid, r.slot)) for r in tr.itertuples()]
hw = tr[tr.hit].groupby("wid").size()
# check of the c1d pooled frozen number (must reproduce 96.390%)
H = int(tr.hit.sum()); Mf = float((ms.w * ms.e_frozen).sum()); Ms = float((ms.w * ms.e_set).sum())
P(f"CHECK: hits {H:,} (census 16,284); pooled frozen-rule recall {100*H/(H+Mf):.3f}% (c1d printed 96.390% with a pooled-share estimator; window weights may differ slightly); set rule {100*H/(H+Ms):.3f}% (c1e 99.075%)")
groups = {w: ms[ms.wid == w] for w in win.index}
def boot(wids, col, sub=None):
    rng = np.random.default_rng(SEED); out = []; wids = list(wids)
    if len(wids) < 2: return (np.nan, np.nan)
    for _ in range(NBOOT):
        Hh = 0.0; M = 0.0
        for w in rng.choice(wids, size=len(wids), replace=True):
            g = groups[w] if sub is None else sub[sub.wid == w]; Hh += hw.get(w, 0) if sub is None else 0
            if len(g): idx = rng.integers(0, len(g), len(g)); M += float((g.w.values[idx] * g[col].values[idx]).sum())
        out.append(Hh / (Hh + M) if Hh + M > 0 else np.nan)
    return tuple(np.nanpercentile(out, [2.5, 97.5]))
rows = []
def report(kind, name, wids):
    wids = list(wids); sub = ms[ms.wid.isin(wids)]; Hs = int(sum(hw.get(w, 0) for w in wids)); rec = {"kind": kind, "stratum": name, "windows": len(wids), "hits": Hs, "sampled": len(sub)}
    for col, lab in (("e_frozen", "frozen"), ("e_set", "set")):
        M = float((sub.w * sub[col]).sum()); r = Hs / (Hs + M); lo, hi = boot(wids, col)
        rec.update({f"misses_{lab}": round(M, 1), f"recall_{lab}": r, f"lo_{lab}": lo, f"hi_{lab}": hi, f"n_{lab}": int(sub[col].sum())})
    rows.append(rec)
    P(f"  {name:22s} win {len(wids):2d} hits {Hs:6,}  FROZEN {100*rec['recall_frozen']:7.3f}% [{100*rec['lo_frozen']:.3f}, {100*rec['hi_frozen']:.3f}] (ev. misses {rec['n_frozen']:3d}/{len(sub)})"
      f"   SET {100*rec['recall_set']:7.3f}% [{100*rec['lo_set']:.3f}, {100*rec['hi_set']:.3f}] (ev. misses {rec['n_set']:3d}/{len(sub)})")
P("\n(1) RECALL OF EVENT-PRODUCING TRANSACTIONS BY STRATUM, both rules (95% CI: two-stage bootstrap over windows, 2,000):")
report("pooled", "ALL", win.index)
for dd, g in win.groupby("dd"): report("date_dir", dd, g.index)
for st, g in win.groupby("stratum"): report("hour", st, g.index)
P("  slot-density terciles (point estimates; window weights N_w/s_w restricted to the tercile's sampled misses; no CI):")
for t in ["low", "mid", "high"]:
    sub = ms[ms.tier == t]; Hs = int((tr.hit & (tr.tier == t)).sum()); rec = {"kind": "tercile", "stratum": t, "windows": sub.wid.nunique(), "hits": Hs, "sampled": len(sub)}
    for col, lab in (("e_frozen", "frozen"), ("e_set", "set")):
        M = float((sub.w * sub[col]).sum()); rec.update({f"misses_{lab}": round(M, 1), f"recall_{lab}": Hs / (Hs + M), f"lo_{lab}": np.nan, f"hi_{lab}": np.nan, f"n_{lab}": int(sub[col].sum())})
    rows.append(rec); P(f"  tercile {t:4s}  hits {Hs:6,}  FROZEN {100*rec['recall_frozen']:7.3f}%  SET {100*rec['recall_set']:7.3f}%  (sampled {len(sub)}; ev. misses frozen {rec['n_frozen']}, set {rec['n_set']})")
P("\n(2) PER WINDOW (whole-slot losses = slots with >= 3 successful truth transactions and 0 hits):")
tw = tr.groupby(["wid", "slot"]).agg(truth=("hit", "size"), hits=("hit", "sum")).reset_index()
wsl = tw[(tw.truth >= 3) & (tw.hits == 0)].groupby("wid").size(); slots3 = tw[tw.truth >= 3].groupby("wid").size()
wrows = []
for w, r in win.iterrows():
    sub = ms[ms.wid == w]; Hs = hw.get(w, 0); mf = float((sub.w * sub.e_frozen).sum()); mset = float((sub.w * sub.e_set).sum())
    wrows.append({"wid": w, "dd": r.dd, "stratum": r.stratum, "truth_ok": r.truth_ok, "hits": Hs, "missing": r.missing, "sampled": len(sub), "ev_frozen": int(sub.e_frozen.sum()), "ev_set": int(sub.e_set.sum()),
                  "recall_frozen": Hs / (Hs + mf), "recall_set": Hs / (Hs + mset), "slots_truth_ge3": int(slots3.get(w, 0)), "whole_slot_losses": int(wsl.get(w, 0))})
W = pd.DataFrame(wrows); W.to_csv(f"{OUT}/c1f_by_window.csv", index=False)
with pd.option_context("display.width", 250, "display.max_rows", 50): P(W.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
P(f"windows with >= 1 whole-slot loss: {int((W.whole_slot_losses > 0).sum())} of {len(W)}: {W[W.whole_slot_losses > 0][['wid', 'whole_slot_losses', 'slots_truth_ge3']].values.tolist()}")
P("\n(3) SENSITIVITY (post hoc, not primary): pooled recall EXCLUDING windows with >= 1 whole-slot loss:")
report("excl_whole_slot_loss", "ALL minus dropout windows", W[W.whole_slot_losses == 0].wid)
P("  and the date_dir / hour strata recomputed without those windows:")
keep = set(W[W.whole_slot_losses == 0].wid)
for dd, g in win.groupby("dd"): report("date_dir_excl", f"{dd} (excl)", [w for w in g.index if w in keep])
for st, g in win.groupby("stratum"): report("hour_excl", f"{st} (excl)", [w for w in g.index if w in keep])
pd.DataFrame(rows).to_csv(f"{OUT}/c1f_by_stratum.csv", index=False)
P("\nfiles: out/coverage/c1f_by_stratum.csv, c1f_by_window.csv"); LOG.close()
