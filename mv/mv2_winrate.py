#!/usr/bin/env python3
"""mv2_winrate.py -- multiverse M4, M5 (anchors SEP, B04, B08) and M10 (P1 E1 on NEW1, B08P, OCT2); extended_validation.txt 21.1.  Definition of val02 / step3 p3_winrate: forward price = first trade of the mint >= t + H; win vs the mint's median."""
from mv_lib import *
import gc; mode = sys.argv[1]; c = L.connect(); c.execute("SET memory_limit='4GB'"); P = L.Log(f"{O}/mv2_{mode}.txt"); t00 = time.time()
c.execute(f"CREATE TABLE l AS SELECT mint, epoch_us(ct) ct, hash(creator) cr, may FROM '{O}/launch.parquet'")
def load(W0, W1, pay=False):
    fs = L.files("trade", W0, W1)
    A = c.execute(f"""SELECT hash(t.mint) m, epoch_us(t.block_time) t, t.slot s, coalesce(t.tx_index, 0)::INTEGER x, hash(t.payload_hash) h, (t.ix_name LIKE 'buy%') d, t.virtual_sol_reserves::DOUBLE / t.virtual_token_reserves p, hash(t.trade_user) u, (t.trade_user = '{AG}') ag,
        coalesce(l.may, false) may, coalesce(l.cr = hash(t.trade_user), false) own, coalesce((epoch_us(t.block_time) - l.ct) / 1e6, 'nan'::DOUBLE)::FLOAT age FROM read_parquet({fs!r}) t LEFT JOIN l USING (mint)
        WHERE t.block_time >= TIMESTAMPTZ '{W0}' AND t.virtual_sol_reserves > 0 AND t.virtual_token_reserves > 0 AND (t.ix_name LIKE 'buy%' OR t.ix_name = 'sell')""").fetchnumpy()
    A = {k: np.asarray(v) for k, v in A.items()}; A["m"] = np.unique(A["m"], return_inverse=True)[1].astype(np.int32); o = np.lexsort((A["h"], A["x"], A["s"], A["m"])); A = {k: v[o] for k, v in A.items()}
    _, f = np.unique(A["h"], return_index=True); k = np.zeros(len(A["h"]), bool); k[f] = True; gc.collect(); return A, k
def order(A): return np.lexsort((A["h"], A["x"], A["s"], A["t"], A["m"]))
def prep(A):
    m = A["m"]; A["pre"] = np.where(np.r_[False, m[1:] == m[:-1]], np.r_[np.nan, A["p"][:-1]], np.nan); o2 = order(A); tm = A["t"].min(); A["_o2"] = o2; A["_ks"] = (m.astype(np.int64) * (1 << 42) + (A["t"] - tm))[o2]; A["_key"] = m.astype(np.int64) * (1 << 42) + (A["t"] - tm); return A
def forward(A, H):
    n = len(A["m"]); j = np.searchsorted(A["_ks"], A["_key"] + H * 1_000_000, side="left"); ok = j < n; jj = A["_o2"][np.where(ok, j, 0)]; ok &= A["m"][jj] == A["m"]; return np.where(ok, A["p"][jj], np.nan)
def wins(A, fw, entry, sc):
    e = A["p"] if entry == "POST" else A["pre"] if entry == "PRE" else np.sqrt(A["p"] * A["pre"]); r = fw / e - 1; v = np.flatnonzero(sc & np.isfinite(r)); m = A["m"][v]; rr = r[v]
    o = np.lexsort((rr, m)); ms = m[o]; rs = rr[o]; b = np.flatnonzero(np.r_[True, ms[1:] != ms[:-1]]); ln = np.diff(np.r_[b, len(ms)]); med = (rs[b + (ln - 1) // 2] + rs[b + ln // 2]) / 2; mm = np.zeros(A["m"].max() + 1); mm[ms[b]] = med
    ex = rr - mm[m]; nt = ex != 0; return v[nt], np.where(A["d"][v[nt]], ex[nt] > 0, ex[nt] < 0)
if mode in ANCH:
    a = mode; W0 = ANCH[a]; W1 = W0 + length(a, "5d") - (pd.Timedelta(0) if a == "SEP" else pd.Timedelta(seconds=1)); A, kd = load(W0, W1); P(a, f"rows {len(kd):,}; duplicates {int((~kd).sum()):,}"); rows = []; U = lambda x: int(pd.Timestamp(x).value // 1000)
    for dd, mk, ag in itertools.product(("on", "off"), ("off", "on"), ("in", "out")):
        k = kd.copy() if dd == "on" else np.ones(len(kd), bool)
        if mk == "on": k &= ~np.isin(A["s"] // 150, MASK)
        if ag == "out": k &= ~A["ag"]
        X = prep({q: v[k] for q, v in A.items()}); gc.collect()
        for H in (60, 300, 900):
            fw = forward(X, H)
            for l in ("12h", "2.5d", "5d"):
                end = U(W1) if l == "5d" else U(W0 + length(a, l)); sc = (X["t"] >= U(W0)) & (X["t"] <= end)
                for en in ("PRE", "MID", "POST"):
                    v, w = wins(X, fw, en, sc); m = X["m"][v]; d = X["d"][v]; cnt = np.bincount(m); top = np.argsort(-cnt)[:max(1, int((cnt > 0).sum() * .01))]; tp = np.zeros(len(cnt), bool); tp[top] = True; my = X["may"][v]
                    for mp, t1 in itertools.product(("in", "out"), ("in", "out")):
                        q = np.ones(len(v), bool)
                        if mp == "out": q &= ~my
                        if t1 == "out": q &= ~tp[m]
                        mq, dq, wq = m[q], d[q], w[q]; B1 = np.bincount(mq, dq * 1.0, len(cnt)); BW = np.bincount(mq, (dq & wq) * 1.0, len(cnt)); S1 = np.bincount(mq, ~dq * 1.0, len(cnt)); SW = np.bincount(mq, (~dq & wq) * 1.0, len(cnt)); big = (B1 + S1 >= 20)
                        for wt in ("pooled", "per mint"):
                            s = BW.sum() / B1.sum() + SW.sum() / S1.sum() if wt == "pooled" else np.mean((BW / np.maximum(B1, 1))[big & (B1 > 0)]) + np.mean((SW / np.maximum(S1, 1))[big & (S1 > 0)])
                            rows.append(dict(anchor=a, length=l, horizon=f"{H}s", entry=en, agent=ag, mayhem=mp, top1pct=t1, weight=wt, mask=mk, dedup=dd, n=int(q.sum()), v=s))
            pd.DataFrame(rows).to_parquet(f"{O}/mv2_{a}.parquet"); P(a, "dedup", dd, "mask", mk, "agent", ag, H, f"{time.time() - t00:.0f}s")
    D = pd.DataFrame(rows); g = D[(D.length == "5d") & (D.horizon == "300s") & (D.agent == "in") & (D.mayhem == "in") & (D.top1pct == "in") & (D.weight == "pooled") & (D["mask"] == "off") & (D.dedup == "on")].set_index("entry").v.round(5).to_dict(); P("GATE", a, g, "(logged PRE: SEP 0.9972, B04 1.076, B08 0.993-1.001; POST: SEP 0.91696, B04 0.851)")
else:
    W = {"NEW1": ("2026-09-21 00:00:00", "2026-09-25 22:00:00"), "B08P": ("2026-09-13 00:00:00", "2026-09-17 22:00:00"), "OCT2": ("2026-10-06 03:28:06", "2026-10-08 03:30:05")}[mode]; W0, W1 = L.ts(W[0]), L.ts(W[1]); A, kd = load(W0, W1); A = {q: v[kd] for q, v in A.items()}; P(mode, f"rows {len(A['m']):,}")
    T = c.execute(f"SELECT hash(u) u, rank FROM '{L.PROJ}/out/todo/pred1_train_profiles.parquet' ORDER BY rank").df(); rk = dict(zip(T.u, T["rank"])); uu, ui = np.unique(A["u"], return_inverse=True); rank = np.array([rk.get(x, 10 ** 9) for x in uu]); A = prep(A)
    pk = ui.astype(np.int64) * (A["m"].max() + 1) + A["m"]; _, inv = np.unique(pk, return_inverse=True); fa = np.full(inv.max() + 1, np.inf); age = np.where(np.isnan(A["age"]), np.inf, A["age"]); np.minimum.at(fa, inv, age); early = fa[inv] <= 10; del pk, inv; gc.collect()
    imp = np.abs(np.log(A["p"] / A["pre"])); ab = np.digitize(A["age"], [2, 5, 10, 30, 60, 120, 300, 900, 3600, 21600]); ab[np.isnan(A["age"])] = 11; sc = (A["t"] >= int(W0.value // 1000)) & (A["t"] <= int(W1.value // 1000)); rows = []; rng = np.random.default_rng(7)
    for H in (60, 300, 900):
        fw = forward(A, H)
        for en in ("PRE", "MID", "POST"):
            v, w = wins(A, fw, en, sc); ok = ~A["ag"][v] & np.isfinite(imp[v]); v, w = v[ok], w[ok]
            for exn in ("none", "own", "early", "both"):
                q = np.ones(len(v), bool)
                if exn in ("own", "both"): q &= ~A["own"][v]
                if exn in ("early", "both"): q &= ~early[v]
                vv, ww = v[q], w[q]; iv = imp[vv]; iq = np.digitize(iv, np.quantile(iv, [.2, .4, .6, .8])); cell = ab[vv] * 5 + iq; nc = 60; N = np.bincount(cell, minlength=nc).astype(float); wr = np.bincount(cell, ww * 1.0, nc) / np.maximum(N, 1)
                for k in (50, 100, 250, 500, 1000):
                    g = rank[ui[vv]] <= k; gu = np.unique(ui[vv][g], return_inverse=True)[1]; nu = gu.max() + 1 if g.any() else 0
                    if nu < 10: rows.append(dict(window=mode, list=str(k), horizon=f"{H}s", entry=en, excluded=exn, wallets=nu, n=0, v=np.nan, lo=np.nan)); continue
                    n_ = np.bincount(gu, minlength=nu).astype(float); dv = np.bincount(gu, ww[g] - wr[cell[g]], nu); bs = []
                    for _ in range(500): i = rng.integers(0, nu, nu); bs.append(dv[i].sum() / n_[i].sum())
                    rows.append(dict(window=mode, list=str(k), horizon=f"{H}s", entry=en, excluded=exn, wallets=nu, n=int(g.sum()), v=dv.sum() / n_.sum(), lo=np.percentile(bs, 2.5)))
        P(mode, H, f"{time.time() - t00:.0f}s")
    D = pd.DataFrame(rows); D.to_parquet(f"{O}/mv2_{mode}.parquet"); P("GATE", mode, D[(D.list == "500") & (D.horizon == "300s") & (D.excluded == "none") & (D.entry == "MID")].to_string(index=False), "(logged NEW1 +0.0843 [+0.0613], B08 +0.1077 [+0.0804], OCT2 +0.0647 [+0.0399])"); P(D[(D.list == "500") & (D.horizon == "300s") & (D.entry == "MID")].round(4).to_string(index=False))
P(f"FINISHED {mode} {time.time() - t00:.0f}s")
