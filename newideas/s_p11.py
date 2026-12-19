#!/usr/bin/env python3
"""s_p11.py <disc|conf> -- P11 creator reputation + F2 label description (rules: new_ideas_results.txt section 3)."""
from nlib import *
from sklearn.ensemble import HistGradientBoostingClassifier; from sklearn.linear_model import LogisticRegression; from sklearn.preprocessing import StandardScaler; from sklearn.pipeline import make_pipeline; from sklearn.metrics import roc_auc_score
LOCK = "2026-09-13"; mode = sys.argv[1]; BB = DISC if mode == "disc" else CONF; LN = len(sys.argv) > 2 and sys.argv[2] == "launcher"; TAG = "L" if LN else ""; P = Log(f"s_p11{TAG}_{mode}"); c = con("4GB"); use = [b for b in BL if b <= ("B07" if mode == "disc" else "B12") and os.path.exists(f"{BASE}/lab_{b}.parquet")]
D = c.execute(f"SELECT * FROM read_parquet({[f'{BASE}/lab_{b}.parquet' for b in use]!r}) ORDER BY ct, mid").df(); 
if LN:   # POST HOC identity correction: the launcher (signer of the creation transaction, b11_launcher.py) instead of the create row's 'creator' field
    ln = pd.read_parquet(f"{BASE}/ln.parquet").set_index("mid"); D["cwid"] = D.mid.map(ln.lw); x = D.mid.map(ln.pda) & (D.mid.map(ln.txsol) > 0); tx_ = D.mid.map(ln.txsol).where(x, 0); D["dev0"] += tx_; D["slot0"] = (D.slot0 - tx_).clip(lower=0); D["nslot0"] = (D.nslot0 - x.astype(int)).clip(lower=0); P("IDENTITY = LAUNCHER (post hoc correction)")
D["inst"] = (D["gt"] - D.ct <= 1000).fillna(False).astype(bool)
for x in ("ext", "dump", "insd", "pump5", "org"): D[x] = D[x].fillna(False).astype(bool)
D["N"] = ~D.may & ~D.zr & (D.n_curve > 0) & ~D.inst & (D.msk == 0) & D.full24; D["ext_creator"] = (D.pnl_c > .5) & (D.pnl_o < -.5); D["ext_broad"] = (D.pnl_l + D.pnl_s > .5) & (D.pnl_o < -.5); D["ext2"] = (D.pnl_l > 2) & (D.pnl_o < -2); D["ext_cash"] = (D.cash_l > .5) & (D.cash_o < -.5); D["ext10"] = D.ext & (D.no10 >= 10)
P("F2 LABELS by block and stratum (24-h horizon; SOL-quoted launches with trades, unmasked, full follow-up)")
for nm, m in (("normal, not an instant buyout (population N)", D.N), ("instant buyout (graduated <= 1 s)", ~D.may & ~D.zr & D.inst & (D.msk == 0) & D.full24), ("mayhem", D.may & ~D.zr & (D.n_curve > 0) & (D.msk == 0) & D.full24)):
    d = D[m & D.lb.isin(BB)]; g = d.groupby("lb"); P(f"\n{nm}:\n" + pd.DataFrame({"launches": g.size(), "extraction": g.ext.mean(), "by creator alone": g.ext_creator.mean(), "incl create slot": g.ext_broad.mean(), "thr 2 SOL": g.ext2.mean(), "no mark": g.ext_cash.mean(), "pump>=5x": g.pump5.mean(), "organic pump": d.assign(z=d.pump5 & d.org).groupby("lb").z.mean(), "dump": g.dump.mean(), "insider dump": d.assign(z=d.dump & d.insd).groupby("lb").z.mean(), "price-only dump": d.assign(z=d.tdump_price.notna()).groupby("lb").z.mean(), "outsider PnL SOL": g.pnl_o.sum(), "linked PnL": g.pnl_l.sum(), "create-slot PnL": g.pnl_s.sum(), "med s to dump": d.assign(z=(d.tdump - d.ct) / 1000).groupby("lb").z.median()}).round(4).to_string())
# history: only launches whose 24-h window had ended; every SOL-quoted launch with trades counts as history (any stratum)
H = D[~D.zr & (D.n_curve > 0) & D.cwid.notna()].sort_values(["ct", "mid"]); H["fin"] = H.ct + 86_400_000; H["k"] = 1
h = H.sort_values(["cwid", "fin", "mid"]); h["cn"] = h.groupby("cwid").k.cumsum(); h["ce"] = h.groupby("cwid").ext.cumsum(); h["cc"] = h.groupby("cwid").ext_creator.cumsum(); h = h.sort_values(["fin", "mid"])[["fin", "cwid", "cn", "ce", "cc"]]
A = D[D.cwid.notna()].sort_values(["ct", "mid"]).copy(); A = pd.merge_asof(A, h, left_on="ct", right_on="fin", by="cwid", allow_exact_matches=True); A[["cn", "ce", "cc"]] = A[["cn", "ce", "cc"]].fillna(0); A["nprev"] = A.groupby("cwid").cumcount(); A["gap"] = (A.ct - A.groupby("cwid").ct.shift()) / 1000; A["prev_ext"] = A.groupby("cwid").ext.shift(); A["share"] = A.ce / A.cn.clip(lower=1)
A["hour"] = A.ct // 3_600_000; A["ldev"] = np.log1p(A.dev0); A["lslot"] = np.log1p(A.slot0); A["y10"] = np.log1p(A.no10); top = A[A.lb.isin(DISC)].host.value_counts().head(15).index; A["hst"] = np.where(A.host.isin(top), A.host, "other"); A["hod"] = (A.ct // 3_600_000) % 24
W = A[A.N & A.lb.isin(BB)].copy(); R = W[W.cn >= 3].copy(); R["bin"] = pd.cut(R.share, [-.01, .1, .5, .9, 1.0], labels=["<=10%", "10-50%", "50-90%", ">90%"])
P("\nH1 PERSISTENCE: extraction on the next launch by past extraction share (>= 3 finished launches)\n" + R.groupby(["lb", "bin"], observed=True).agg(launches=("ext", "size"), creators=("cwid", "nunique"), extraction=("ext", "mean"), med_outsiders_10min=("no10", "median"), outsider_SOL=("pnl_o", "sum"), linked_SOL=("pnl_l", "sum")).round(3).to_string())
rng = np.random.default_rng(1); out = []
for b in BB:
    r = R[R.lb == b]; hi, lo = (r.share > .5).to_numpy(), (r.share <= .1).to_numpy(); y = r.ext.to_numpy(float); f = lambda w, y=y, hi=hi, lo=lo: (w * y * hi).sum() / (w * hi).sum() - (w * y * lo).sum() / (w * lo).sum(); rd = f(np.ones(len(r))); ci = cboot(r, "cwid", f, 500)
    one = r.groupby("cwid").last(); rd1 = one.ext[one.share > .5].mean() - one.ext[one.share <= .1].mean()
    # placebo 1: the history of another creator from the same past-n bin; placebo 2: same past-n bin AND same dev-buy bin (what launch observables explain)
    cr = r.groupby("cwid").agg(s=("share", "last"), n=("cn", "last"), dv=("ldev", "median")); cr["nb"] = pd.qcut(cr.n, 5, labels=False, duplicates="drop"); cr["db"] = cr.groupby("nb").dv.transform(lambda x: pd.qcut(x, 5, labels=False, duplicates="drop")); pl = []
    for keys in (["nb"], ["nb", "db"]):
        z = []
        for _ in range(50): m = cr.groupby(keys).s.transform(lambda x: x.to_numpy()[rng.permutation(len(x))]); s = r.cwid.map(m).to_numpy(); z.append(y[s > .5].mean() - y[s <= .1].mean())
        pl.append(np.mean(z))
    alt = {k: r[k][r.share > .5].mean() - r[k][r.share <= .1].mean() for k in ("ext_creator", "ext_broad", "ext2", "ext_cash", "ext10")}
    out.append(dict(block=b, n=len(r), creators=r.cwid.nunique(), rd=rd, lo=ci[0], hi=ci[1], rd_one_per_creator=rd1, placebo_n=pl[0], placebo_n_dev=pl[1], **{f"rd_{k}": v for k, v in alt.items()}))
P("\n   risk difference (share > 50% minus <= 10%), creator-cluster bootstrap; placebos; other label definitions\n" + pd.DataFrame(out).round(3).to_string(index=False)); pd.DataFrame(out).to_csv(f"{O}/s_p11{TAG}_h1_{mode}.csv", index=False)
P("\n   the same inside dev-buy strata (what the launch itself shows): extraction rate, past share <= 10% / 10-50% / > 50%\n" + R.assign(dev=pd.cut(R.dev0, [-1, .001, .5, 1, 2, 5, 1e4], labels=["none", "< 0.5", "0.5-1", "1-2", "2-5", "> 5 SOL"]), sb=pd.cut(R.share, [-.01, .1, .5, 1.0], labels=["<=10%", "10-50%", ">50%"])).pivot_table(index=["lb", "dev"], columns="sb", values="ext", aggfunc=["mean", "size"], observed=True).round(3).to_string())
# incremental prediction
B0 = ["ldev", "lslot", "nslot0", "t22", "hod"]; AC = ["lgap", "lnp"]; HS = ["sh", "lcn"]; A["lgap"] = np.log1p(A.gap.fillna(1e7)); A["lnp"] = np.log1p(A.nprev); A["sh"] = np.where(A.cn > 0, (A.ce + .25) / (A.cn + 1), np.nan); A["lcn"] = np.log1p(A.cn); Z = pd.concat([A, pd.get_dummies(A.hst, prefix="h", dtype=float)], axis=1); hc = [x for x in Z.columns if x.startswith("h_")]; Z["t22"] = Z.t22.astype(float)
trb = ["B02", "B03", "B04"] if mode == "disc" else DISC[1:]; teb = ["B05", "B07"] if mode == "disc" else CONF; tr = Z[Z.N & Z.lb.isin(trb)]; o = []; mods = {}
for nm, cols in (("launch observables", B0 + hc), ("+ activity", B0 + hc + AC), ("+ history", B0 + hc + AC + HS), ("history only", HS)): mods[nm] = (cols, HistGradientBoostingClassifier(max_iter=200, learning_rate=.06, max_leaf_nodes=31, min_samples_leaf=100, random_state=0).fit(tr[cols], tr.ext))
for b in teb:
    te = Z[Z.N & (Z.lb == b)]; row = dict(block=b, n=len(te), base=te.ext.mean()); pr = {k: m.predict_proba(te[cols])[:, 1] for k, (cols, m) in mods.items()}; y = te.ext.to_numpy()
    for k, p in pr.items(): row[k] = roc_auc_score(y, p)
    g, u = pd.factorize(te.cwid); d = []
    for s in range(100): w = np.bincount(np.random.default_rng(s).integers(0, len(u), len(u)), minlength=len(u))[g]; d.append(roc_auc_score(y, pr["+ history"], sample_weight=w) - roc_auc_score(y, pr["+ activity"], sample_weight=w))
    row["gain"] = row["+ history"] - row["+ activity"]; row["g_lo"], row["g_hi"] = np.percentile(d, [2.5, 97.5]); kn = (te.cn.to_numpy() >= 3) & (te.dev0.to_numpy() >= 1); yk = y[kn]; f2 = lambda nm, w=None: roc_auc_score(yk, pr[nm][kn], sample_weight=w); row.update(n_known_dev1=int(kn.sum()), K_obs=f2("launch observables"), K_act=f2("+ activity"), K_hist=f2("+ history")); g2, u2 = pd.factorize(te.cwid[kn]); d2 = []
    for s_ in range(200): w = np.bincount(np.random.default_rng(s_).integers(0, len(u2), len(u2)), minlength=len(u2))[g2]; d2.append(f2("+ history", w) - f2("+ activity", w))
    row["K_gain"] = row["K_hist"] - row["K_act"]; row["K_lo"], row["K_hi"] = np.percentile(d2, [2.5, 97.5]); o.append(row)
P(f"\n   out-of-time prediction of extraction at launch time (trained on {trb[0]}..{trb[-1]}), AUC; K_ = only launches with a dev buy >= 1 SOL by creators with >= 3 finished launches\n" + pd.DataFrame(o).round(4).to_string(index=False))
# H2 market response
def fe(y, X, fe_, cl):   # within-transformed OLS with cluster-robust SE
    Y = y - y.groupby(fe_).transform("mean"); XX = X - X.groupby(fe_).transform("mean"); a = XX.to_numpy(float); yv = Y.to_numpy(float); i = np.linalg.pinv(a.T @ a); be = i @ a.T @ yv; e = yv - a @ be; s = pd.DataFrame(a * e[:, None]).groupby(pd.factorize(cl)[0]).sum().to_numpy(); v = i @ s.T @ s @ i; return be, np.sqrt(np.diag(v))
o = []
for b in BB:
    r = A[A.N & (A.lb == b) & (A.cn >= 3)].copy(); r["lcn"] = np.log(r.cn); be, se = fe(r.y10, r[["share"]], r.hour, r.cwid); b2, s2 = fe(r.y10, r[["share", "ldev", "lslot", "nslot0", "lcn"]], r.hour, r.cwid)
    w = A[A.N & (A.lb == b) & A.prev_ext.notna()].copy(); w["pe"] = w.prev_ext.astype(float); k = w.groupby("cwid").pe.transform("nunique") > 1; w = w[k & (w.gap >= 60)]; w["lgap"] = np.log1p(w.gap); b3, s3 = fe(w.y10, w[["pe", "ldev", "lgap"]], w.cwid, w.cwid)
    o.append(dict(block=b, n=len(r), raw=be[0], raw_se=se[0], adjusted=b2[0], adj_se=s2[0], within_n=len(w), within_creators=w.cwid.nunique(), after_extraction=b3[0], we_se=s3[0]))
P("\nH2 DOES THE MARKET NOTICE?  log(1 + outside buyers in 10 min) on past extraction share (0 -> 1), hour fixed effects; 'after_extraction' = same creator, launch after an extraction vs after another outcome (creator fixed effects)\n" + pd.DataFrame(o).round(3).to_string(index=False))
# H3 rotation
P("\nH3 ROTATION (a): does a creator wallet stop after bad outcomes? P(no launch in the 4 days after its last launch of the first day of the block's window), by past share; creators with >= 3 finished launches")
o = []
last = c.execute(f"SELECT {'lw' if LN else 'cwid'} cwid, max(ct) m FROM '{BASE}/la.parquet' {'JOIN ' + chr(39) + BASE + '/ln.parquet' + chr(39) + ' USING (mid)' if LN else ''} WHERE cwid IS NOT NULL{'' if mode == 'conf' else f' AND ct < {ms(LOCK)}'} GROUP BY 1").df().set_index("cwid").m
for b in BB:
    e = bw(b)[1] + 4 * 86_400_000
    if e > (END_MS if mode == 'conf' else bw('B07')[1]): continue
    r = A[A.N & (A.lb == b) & (A.cn >= 3)].groupby("cwid").agg(s=("share", "last"), n=("cn", "last"), l=("ct", "max")); r["stop"] = (last.reindex(r.index) - r.l < 1) & True; r["nb"] = pd.qcut(r.n, 4, labels=False, duplicates="drop"); hi, lo = r[r.s > .5], r[r.s <= .1]; m = np.average([hi[hi.nb == q].stop.mean() - lo[lo.nb == q].stop.mean() for q in sorted(set(hi.nb) & set(lo.nb))], weights=[(hi.nb == q).sum() for q in sorted(set(hi.nb) & set(lo.nb))]); o.append(dict(block=b, bad=len(hi), stop_bad=hi.stop.mean(), good=len(lo), stop_good=lo.stop.mean(), diff_matched_on_n=m))
P(pd.DataFrame(o).round(3).to_string(index=False) if o else "   no block with enough follow-up")
# H3 (b): fresh creator wallets linked to an earlier creator through a dedicated companion in the create slot
LAX = f"(SELECT la.mid, la.ct, la.lb, la.may, ln.lw cwid FROM '{BASE}/la.parquet' la JOIN '{BASE}/ln.parquet' ln USING (mid))" if LN else f"'{BASE}/la.parquet'"
ub = [b for b in BL if os.path.exists(f"{BASE}/po_{b}.parquet") and b <= BB[-1]]; c.execute(f"CREATE TABLE s AS SELECT p.mid, p.wid, la.cwid, la.ct, la.lb FROM read_parquet({[f'{BASE}/po_{b}.parquet' for b in ub]!r}) p JOIN {LAX} la USING (mid) WHERE (p.cs OR p.itx) AND p.wid <> la.cwid AND NOT p.cre AND NOT p.ag AND la.cwid IS NOT NULL AND NOT la.may")
c.execute(f"CREATE TABLE f AS SELECT cwid, min(ct) f0 FROM {LAX} GROUP BY 1")
# running count per companion wallet instead of a self-join (which spilled > 46 GB on the confirmation blocks); same rule: among the companion's EARLIER create-slot buys, the most frequent other creator a has >= 3 and >= 50%
ev = c.execute(f"SELECT s.wid, s.ct, s.mid, s.cwid, (s.ct = f.f0 AND s.ct >= {ms('2026-08-14')} AND s.lb IN {tuple(BB)}) fr FROM s JOIN f USING (cwid) ORDER BY s.wid, s.ct, s.mid").fetchnumpy(); rows = []; W_, C_, A_, M_, F_ = [np.asarray(ev[k]).tolist() for k in ("wid", "ct", "cwid", "mid", "fr")]; i = 0; n = len(W_)
while i < n:
    w = W_[i]; cnt = {}; tot = 0; best = 0; arg = None
    while i < n and W_[i] == w:
        j = i; t = C_[i]
        while j < n and W_[j] == w and C_[j] == t: j += 1
        for q in range(i, j):
            if F_[q] and best >= 3 and best >= .5 * tot: rows.append((M_[q], arg, best, t))
        for q in range(i, j):
            a_ = A_[q]; k_ = cnt.get(a_, 0) + 1; cnt[a_] = k_; tot += 1
            if k_ > best or (k_ == best and a_ < arg): best, arg = k_, a_
        i = j
L1 = pd.DataFrame(rows, columns=["mid", "a", "na", "ct"]).sort_values(["mid", "na", "a"], ascending=[True, False, True]).drop_duplicates("mid")[["mid", "a", "ct"]].astype({"a": h.cwid.dtype}); h2 = h.rename(columns={"cwid": "a"}); L1 = pd.merge_asof(L1.sort_values(["ct", "mid"]), h2, left_on="ct", right_on="fin", by="a"); L1["ash"] = L1.ce / L1.cn
F = A[A.N & A.lb.isin(BB) & (A.nprev == 0) & (A.ct >= ms("2026-08-14"))].merge(L1[L1.cn >= 3][["mid", "a", "ash"]], on="mid", how="left"); F["grp"] = np.where(F.ash >= .5, "3 linked to a bad creator", np.where(F.ash <= .1, "2 linked to a clean creator", np.where(F.ash.notna(), "4 linked, 10-50%", np.where(F.nslot0 > 0, "1 not linked, has create-slot co-buyers", "0 not linked, no co-buyer"))))
P("\nH3 ROTATION (b): FIRST launch of creator wallets never seen before, by the history of the creator their dedicated create-slot companion worked for earlier\n" + F.groupby("grp").agg(launches=("ext", "size"), old_creators=("a", "nunique"), extraction=("ext", "mean"), med_outsiders_10min=("no10", "median"), med_dev_buy=("dev0", "median"), outsider_SOL=("pnl_o", "sum")).round(3).to_string())
F["db"] = pd.cut(F.dev0, [-1, .5, 1, 2, 3, 5, 1e4], labels=False); bad, cl = F[F.ash >= .5], F[F.ash <= .1]; un = F[F.ash.isna() & (F.nslot0 > 0)]; F["acl"] = F.a.fillna(-F.cwid)
def rdm(w, hi, lo): t = F.assign(w=w); v = t[hi | lo].groupby("db").apply(lambda g: pd.Series({"d": np.average(g.ext[hi], weights=g.w[hi]) - np.average(g.ext[lo], weights=g.w[lo]) if g.w[hi].sum() > 0 and g.w[lo].sum() > 0 else np.nan, "n": g.w[hi].sum()})).dropna(); return np.average(v.d, weights=v.n)
hi = F.ash >= .5
for nm, lo in (("clean-linked", F.ash <= .1), ("unlinked with co-buyers", F.ash.isna() & (F.nslot0 > 0))): ci = cboot(F, "acl", lambda w: rdm(w, hi, lo), 200); P(f"   bad-linked minus {nm}: raw {F.ext[hi].mean() - F.ext[lo].mean():+.3f}; matched on dev-buy size {rdm(np.ones(len(F)), hi, lo):+.3f} [{ci[0]:+.3f}, {ci[1]:+.3f}] (bootstrap over old creators)")
P("   by block, bad-linked launches / extraction:", F[hi].groupby("lb").ext.agg(["size", "mean"]).round(3).to_dict("index")); P(f"   share of all launches of population N made by bad-linked fresh wallets {hi.sum() / len(W):.4f}; of fresh wallets {hi.mean():.4f}")
# H4 / loss accounting
W["flag"] = (W.cn >= 3) & (W.share >= .5); o = []
for b in BB:
    w = W[W.lb == b]; l = w[w.pnl_o < 0]; o.append(dict(block=b, launches=len(w), flagged=w.flag.mean(), outsider_loss=-w.pnl_o.sum(), loss_share_flagged=w[w.flag].pnl_o.sum() / w.pnl_o.sum(), ext_caught=(w.flag & w.ext).sum() / w.ext.sum(), precision=w[w.flag].ext.mean(), loss_per_flagged=-w[w.flag].pnl_o.mean(), gain_linked_per_flagged=w[w.flag].pnl_l.mean(), med_buyers_flagged=w[w.flag].no10.median(), med_buyers_other=w[~w.flag].no10.median(), flagged_creators=w[w.flag].cwid.nunique()))
P("\nFLAG = >= 3 finished launches, >= 50% of them extraction (known at launch time)\n" + pd.DataFrame(o).round(3).to_string(index=False)); A[["mid", "cwid", "cn", "ce", "share"]].to_parquet(f"{O}/hist{TAG}_{mode}.parquet"); P.done()
