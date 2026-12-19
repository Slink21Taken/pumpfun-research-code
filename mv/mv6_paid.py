#!/usr/bin/env python3
"""mv6_paid.py -- M4 at the price actually paid: MID (= average execution price on the curve) with each row's own fees (21.13).  Functions copied from mv2_winrate.py -- multiverse M4, M5 (anchors SEP, B04, B08) and M10 (P1 E1 on NEW1, B08P, OCT2); extended_validation.txt 21.1.  Definition of val02 / step3 p3_winrate: forward price = first trade of the mint >= t + H; win vs the mint's median."""
from mv_lib import *
import gc; mode = sys.argv[1]; c = L.connect(); c.execute("SET memory_limit='4GB'"); P = L.Log(f"{O}/mv6_{mode}.txt"); t00 = time.time()
c.execute(f"CREATE TABLE l AS SELECT mint, epoch_us(ct) ct, hash(creator) cr, may FROM '{O}/launch.parquet'")
def load(W0, W1, pay=False):
    fs = L.files("trade", W0, W1)
    A = c.execute(f"""SELECT hash(t.mint) m, epoch_us(t.block_time) t, t.slot s, coalesce(t.tx_index, 0)::INTEGER x, hash(t.payload_hash) h, (t.ix_name LIKE 'buy%') d, t.virtual_sol_reserves::DOUBLE / t.virtual_token_reserves p, hash(t.trade_user) u, (t.trade_user = '{AG}') ag, ((coalesce(t.fee_basis_points, 0) + coalesce(t.creator_fee_basis_points, 0)) / 1e4)::DOUBLE fe,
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
    e = A["p"] if entry == "POST" else A["pre"] if entry == "PRE" else np.sqrt(A["p"] * A["pre"]) * (np.where(A["d"], 1 + A["fe"], 1 - A["fe"]) if entry == "PAID" else 1.0); r = fw / e - 1; v = np.flatnonzero(sc & np.isfinite(r)); m = A["m"][v]; rr = r[v]
    o = np.lexsort((rr, m)); ms = m[o]; rs = rr[o]; b = np.flatnonzero(np.r_[True, ms[1:] != ms[:-1]]); ln = np.diff(np.r_[b, len(ms)]); med = (rs[b + (ln - 1) // 2] + rs[b + ln // 2]) / 2; mm = np.zeros(A["m"].max() + 1); mm[ms[b]] = med
    ex = rr - mm[m]; nt = ex != 0; return v[nt], np.where(A["d"][v[nt]], ex[nt] > 0, ex[nt] < 0)
a = mode; W0 = ANCH[a]; W1 = W0 + length(a, "5d") - (pd.Timedelta(0) if a == "SEP" else pd.Timedelta(seconds=1)); A, kd = load(W0, W1); rows = []; U = lambda x: int(pd.Timestamp(x).value // 1000); P(a, "median fee", np.median(A["fe"]), "mean", A["fe"].mean())
for ag in ("in", "out"):
    X = prep({q: v[kd & (~A["ag"] if ag == "out" else True)] for q, v in A.items()}); gc.collect()
    for H in (60, 300, 900):
        fw = forward(X, H)
        for l in ("12h", "2.5d", "5d"):
            end = U(W1) if l == "5d" else U(W0 + length(a, l)); sc = (X["t"] >= U(W0)) & (X["t"] <= end)
            for en in ("MID", "PAID"):
                v, w = wins(X, fw, en, sc); m = X["m"][v]; d = X["d"][v]; my = X["may"][v]
                for mp in ("in", "out"):
                    q = np.ones(len(v), bool) if mp == "in" else ~my; n = m.max() + 1; B1 = np.bincount(m[q], d[q] * 1.0, n); BW = np.bincount(m[q], (d[q] & w[q]) * 1.0, n); S1 = np.bincount(m[q], ~d[q] * 1.0, n); SW = np.bincount(m[q], (~d[q] & w[q]) * 1.0, n); big = B1 + S1 >= 20
                    for wt in ("pooled", "per mint"):
                        s = BW.sum() / B1.sum() + SW.sum() / S1.sum() if wt == "pooled" else np.mean((BW / np.maximum(B1, 1))[big & (B1 > 0)]) + np.mean((SW / np.maximum(S1, 1))[big & (S1 > 0)]); rows.append(dict(anchor=a, length=l, horizon=f"{H}s", entry=en, agent=ag, mayhem=mp, weight=wt, n=int(q.sum()), v=s))
D = pd.DataFrame(rows); D.to_parquet(f"{O}/mv6_{a}.parquet"); P(a, "pooled, all:\n" + D[(D.length == "5d") & (D.agent == "in") & (D.mayhem == "in") & (D.weight == "pooled")].pivot(index="entry", columns="horizon", values="v").round(4).to_string(), f"\n{time.time() - t00:.0f}s")
