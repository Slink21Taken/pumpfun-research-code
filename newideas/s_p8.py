#!/usr/bin/env python3
"""s_p8.py <disc|conf> -- P8 trajectory types (rules: new_ideas_results.txt section 3). Launches of population N with >= 10 outside buyers in 10 min; log price at 5 s .. 6 h after the first outside buy, relative to the price right after it; k-means. disc chooses k and freezes the centres; conf assigns with the frozen centres and refits."""
from nlib import *; import pickle; from sklearn.cluster import KMeans; from sklearn.metrics import adjusted_rand_score
mode = sys.argv[1]; BB = DISC if mode == "disc" else CONF; P = Log(f"s_p8_{mode}"); c = con("5GB"); G = [5, 10, 20, 40, 60, 120, 300, 600, 1200, 2400, 3600, 10800, 21600]; D = []
for b in BB:
    c.execute(f"CREATE OR REPLACE TABLE n AS SELECT mid, ct, tref, pref, ext, pump5, org, dump, insd, tdump, pnl_o, pnl_l, pnl_s, no10, dev0, nslot0, (\"gt\" IS NOT NULL) grad, lb FROM '{BASE}/lab_{b}.parquet' WHERE NOT may AND NOT zr AND n_curve > 0 AND msk = 0 AND full24 AND NOT coalesce(\"gt\" - ct <= 1000, false) AND no10 >= 10 AND pref > 0")
    c.execute(f"CREATE OR REPLACE TABLE px AS SELECT mid, t, p FROM '{BASE}/px_{b}.parquet' JOIN n USING (mid)"); g = c.execute(f"WITH q AS (SELECT mid, tref, pref, unnest({G}) g FROM n) SELECT q.mid, q.g, ln(px.p / q.pref) l FROM q ASOF JOIN px ON px.mid = q.mid AND px.t <= q.tref + q.g * 1000").df().pivot(index="mid", columns="g", values="l"); D.append(c.execute("SELECT * FROM n ORDER BY mid").df().set_index("mid").join(g, how="inner"))
D = pd.concat(D); X_ = D[G].ffill(axis=1).fillna(0).clip(-6, 6).to_numpy(); P(f"launches {len(D):,} of blocks {BB}")
def rec(X, k, B=20, seed=0):
    rng = np.random.default_rng(seed); s = X[rng.choice(len(X), min(len(X), 40000), replace=False)]; L0 = KMeans(k, n_init=5, random_state=0).fit(s); r = np.zeros((B, k))
    for i in range(B):
        lb = KMeans(k, n_init=2, random_state=i + 1).fit(s[rng.integers(0, len(s), len(s))]).predict(s)
        for j in range(k): a = L0.labels_ == j; r[i, j] = max((a & (lb == m)).sum() / (a | (lb == m)).sum() for m in range(k))
    return L0, r.mean(0)
if mode == "disc":
    P("\nchoice of k on the discovery blocks: bootstrap recovery (Jaccard) of the weakest / median type, share of variance explained"); sel = {}
    for k in range(2, 10): m, r = rec(X_, k); sel[k] = (m, r); P(f"   k={k}: {r.min():.2f} / {np.median(r):.2f}; explained {1 - m.inertia_ / ((X_ - X_.mean(0)) ** 2).sum() * len(X_) / min(len(X_), 40000):.2f}")
    pickle.dump({k: sel[k][0].cluster_centers_[np.argsort(sel[k][0].cluster_centers_[:, 6])] for k in (3, 6)}, open(f"{O}/p8_model.pkl", "wb")); P("   fixed by hand before the confirmation run: k = 3 (primary, also the pilots' stable solution) and k = 6 (finer description); a 'largest stable k' rule jumped between 3, 6 and 8 from run to run")
MODEL = pickle.load(open(f"{O}/p8_model.pkl", "rb")); D0 = D.copy()
for K, C in MODEL.items():
    D = D0.copy(); P(f"\n{'=' * 30} k = {K} {'=' * 30}")
    lab = ((X_[:, None, :] - C[None]) ** 2).sum(2).argmin(1); D["type"] = lab
    if mode == "conf":
        M, r = rec(X_, K); lb = M.predict(X_); P(f"\nH1 OUT OF TIME: types fitted from scratch on the confirmation blocks against the frozen types: adjusted Rand {adjusted_rand_score(lab, lb):.3f}; Jaccard per frozen type", [round(max(((lab == j) & (lb == m)).sum() / ((lab == j) | (lb == m)).sum() for m in range(K)), 2) for j in range(K)], "; bootstrap recovery inside the confirmation blocks", r.round(2).tolist())
    P("\nmean path (price relative to the price after the first outside buy)\n" + pd.DataFrame(np.exp(np.array([X_[lab == j].mean(0) for j in range(K)])), columns=[f"{g}s" if g < 60 else f"{g // 60}m" if g < 3600 else f"{g // 3600}h" for g in G]).round(2).to_string())
    D["dt"] = (D.tdump - D.ct) / 1000; D["orgp"] = D.pump5 & D.org; D["dins"] = D.dump & D.insd
    P("\nTYPES\n" + D.groupby("type").agg(launches=("ext", "size"), graduated=("grad", "mean"), extraction=("ext", "mean"), pump5x=("pump5", "mean"), dump=("dump", "mean"), insider_dump=("dins", "mean"), med_s_to_dump=("dt", "median"), med_buyers=("no10", "median"), med_dev_buy=("dev0", "median"), med_co_buyers=("nslot0", "median"), outsiders_per_launch=("pnl_o", "mean"), outsiders_total=("pnl_o", "sum"), linked_total=("pnl_l", "sum"), slot_total=("pnl_s", "sum")).assign(share=lambda d: d.launches / len(D)).round(3).to_string())
    P("\nshare of each type by block\n" + D.groupby("lb").type.value_counts(normalize=True).unstack().round(3).to_string()); P("\nextraction rate by type and block\n" + D.pivot_table(index="lb", columns="type", values="ext").round(3).to_string()); D.reset_index()[["mid", "type"]].to_parquet(f"{O}/p8_types{K}_{mode}.parquet")
P.done()
