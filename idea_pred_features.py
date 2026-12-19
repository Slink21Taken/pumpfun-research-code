#!/usr/bin/env python3
"""
idea_pred_features.py -- Part 3 step 1: build the t0 = creation + 60 s feature panel (pre-registered in out/idea_pred/PREREG.md; NO model is fitted here).
Strict non-anticipation: every event-derived feature uses only events with block_time <= t0; outcomes use only events after t0; creator-history features use only earlier launches whose 6 h outcome window ended at or before t.
Outputs: out/idea_pred/features.parquet, out/idea_pred/features_run_output.txt.   Usage: python idea_pred_features.py --self-test | --run [--t0 60]
Pieces that are pure functions (hist_features, brute-force references) are tested in the self-test against independent brute-force implementations.
"""
import argparse, glob, os, sys, time
import numpy as np, pandas as pd, duckdb

OUT = "out/idea_pred"; PANEL = "out/idea30/launch_panel.parquet"; MASKS = "out/regime_scan_full/masks.parquet"; WIN_H = 6
SEC = 1_000_000_000  # not used for time; times are handled as integer seconds below


def hist_features(creator, t, valid_o1, grad6, valid_o23, reach10, mayhem, win_s=WIN_H * 3600):
    """Strictly prior same-creator launches.  creator: array of labels; t: int seconds; returns DataFrame aligned to the input order with raw counts:
    n_prev (all earlier launches), n_prev_24h, hrs_since_last (nan if none), nk1/sg (earlier launches with valid_o1 whose window ended <= t, and the sum of their grad6), nk2/sr (same for valid_o23 / reach10), sm (sum of mayhem over all earlier).
    'Earlier' = strictly earlier (t_j < t) OR equal time with smaller input index (a deterministic tie-break), 'known' additionally needs t_j + win_s <= t."""
    n = len(t); codes, _ = pd.factorize(pd.Series(creator)); t = np.asarray(t, dtype=np.int64); idx = np.arange(n)
    order = np.lexsort((idx, t, codes)); c_s, t_s = codes[order], t[order]; big = np.int64(1) << 40
    key = c_s.astype(np.int64) * big + t_s                                         # sorted composite key (creator, t) in time order, ties by input index
    pos = np.arange(n)
    first_pos = np.zeros(n, dtype=np.int64); starts = np.r_[0, np.flatnonzero(np.diff(c_s)) + 1]; first_pos[starts] = starts; first_pos = np.maximum.accumulate(first_pos)
    n_prev_s = pos - first_pos                                                      # earlier launches by rank within creator (includes equal-time ones with smaller index)
    # 24 h: earlier launches within (t - 24h, t] by rank: count of positions p' in [first, pos) with t_s[p'] > t - 24h
    lo24 = np.searchsorted(key, c_s.astype(np.int64) * big + (t_s - 24 * 3600), side="right"); lo24 = np.maximum(lo24, first_pos)
    n24_s = pos - lo24
    prev_t = np.where(n_prev_s > 0, np.r_[0, t_s[:-1]], 0); hrs_s = np.where(n_prev_s > 0, (t_s - prev_t) / 3600.0, np.nan)
    # known: launches j (same creator) with t_j + win <= t_i  (always strictly earlier since win > 0)
    kn_end = np.searchsorted(key + win_s, key, side="right")                       # number of launches (globally, in sorted order) with key_j + win <= key_i ...
    # key_j + win_s <= key_i holds across creators only if creator codes are ordered; restrict to the same creator: count = kn_end - first_pos, clipped at 0 and at n_prev_s
    n_known_s = np.clip(kn_end - first_pos, 0, n_prev_s)
    def cum(x):
        xs = np.asarray(x, dtype=np.float64)[order]; return np.r_[0.0, np.cumsum(xs)]
    # known launches form a PREFIX of each creator's time-sorted list ONLY if t_j + win is monotone in j (it is: same win) -> prefix [first_pos, first_pos + n_known)
    def pref(x_known, x_flag=None):
        cs = cum(x_known); return cs[first_pos + n_known_s] - cs[first_pos]
    f1 = np.asarray(valid_o1, dtype=float); f2 = np.asarray(valid_o23, dtype=float)
    res = pd.DataFrame({"n_prev": n_prev_s, "n_prev_24h": n24_s, "hrs_since_last": hrs_s, "nk1": pref(f1), "sg": pref(np.asarray(grad6) * f1), "nk2": pref(f2), "sr": pref(np.asarray(reach10) * f2),
                        "sm": (lambda cs: cs[pos] - cs[first_pos])(cum(np.asarray(mayhem, dtype=float)))}, index=order)
    return res.sort_index().reset_index(drop=True)


def hist_bruteforce(creator, t, valid_o1, grad6, valid_o23, reach10, mayhem, win_s=WIN_H * 3600):
    """Independent O(n^2) reference using the same tie rule (earlier = t_j < t_i, or t_j == t_i and j < i)."""
    n = len(t); rows = []
    for i in range(n):
        n_prev = n24 = nk1 = sg = nk2 = sr = sm = 0; last = None
        for j in range(n):
            if creator[j] != creator[i] or j == i: continue
            earlier = t[j] < t[i] or (t[j] == t[i] and j < i)
            if not earlier: continue
            n_prev += 1; sm += int(mayhem[j]); last = t[j] if last is None else max(last, t[j])
            if t[j] > t[i] - 24 * 3600: n24 += 1
            if t[j] + win_s <= t[i]:
                if valid_o1[j]: nk1 += 1; sg += int(grad6[j])
                if valid_o23[j]: nk2 += 1; sr += int(reach10[j])
        rows.append(dict(n_prev=n_prev, n_prev_24h=n24, hrs_since_last=(t[i] - last) / 3600.0 if last is not None else np.nan, nk1=nk1, sg=sg, nk2=nk2, sr=sr, sm=sm))
    return pd.DataFrame(rows)


TOKEN22 = "TokenzQdBNbLqP5VEhdkAS6EPFLC1PHnBqCXEpPxuEb"


ZERO_FILTER = " and tr.virtual_sol_reserves > 0 and tr.virtual_token_reserves > 0"
LRS_OLD = "max_by(rs, {'o': ord, 'h': ph}) last_real_sol"; LRS_V2 = "max_by(rs, {'o': ord, 'h': ph}) filter (where vs > 0 and vt > 0) last_real_sol"


def ef_sql(sql, variant):
    """Variants (declared post hoc in PREREG.md): v1 = pre-registered pipeline; v2 = e_real_sol from the last trade WITH valid reserves; v3 = v2 and zero-reserve rows removed from every event feature (see build_event_tables)."""
    assert variant in ("v1", "v2", "v3"), variant
    if variant == "v1": return sql
    assert LRS_OLD in sql; return sql.replace(LRS_OLD, LRS_V2)


def hourly_buys(con, tr, variant="v1"):
    """Hourly count of buys in the whole table (market feature m_buys); v3 ignores zero-reserve rows."""
    where = " where virtual_sol_reserves > 0 and virtual_token_reserves > 0" if variant == "v3" else ""
    return con.execute(f"select epoch(date_trunc('hour', block_time))::bigint hs, count(*) filter (where is_buy) nb from {tr}{where} group by 1").df().set_index("hs").nb


def build_event_tables(con, tr, gr, t0=60, variant="v1"):
    """Needs temp table L(mint, creator, t, vsol0, vtok0) and relations tr (trade-like: block_time, slot, tx_index, mint, trade_user, is_buy, sol_amount, virtual_sol_reserves, virtual_token_reserves, real_sol_reserves, creator_fee_basis_points)
    and gr (graduate-like: mint, block_time).  ORDER OF TRADES (Correction 2 of the pre-registration): key = (slot * 1e6 + coalesce(tx_index, 0), payload_hash): a trade without tx_index sorts FIRST inside its slot; exact ties are broken by the larger payload_hash.  Creates tables ef (features from events with t <= block_time <= t0), oc (outcomes from events AFTER t0), gt (first graduation per mint)."""
    con.execute(f"""create or replace table early as
        select c.mint, tr.block_time bt, tr.slot * 1000000 + coalesce(tr.tx_index, 0) ord, tr.payload_hash ph, tr.slot, tr.trade_user u, tr.is_buy is true is_buy, tr.sol_amount / 1e9 sol,
               tr.virtual_sol_reserves::double vs, tr.virtual_token_reserves::double vt, tr.real_sol_reserves / 1e9 rs, tr.creator_fee_basis_points cfb, tr.trade_user = c.creator is_dev
        from {tr} tr join L c on tr.mint = c.mint and tr.block_time >= c.t and tr.block_time <= c.t + interval {t0} second{ZERO_FILTER if variant == "v3" else ""}""")
    con.execute(ef_sql("""create or replace table ef as
        with b as (select mint, u, sum(sol) s from early where is_buy group by mint, u), top as (select mint, max(s) mx, sum(s) tot from b group by mint),
             ss as (select mint, max(c) mc from (select mint, slot, count(*) c from early where is_buy group by mint, slot) group by mint),
             agg as (select mint, count(*) n_tr, count(*) filter (where is_buy) n_buy, count(*) filter (where not is_buy) n_sell, count(distinct u) n_traders,
                            coalesce(sum(sol) filter (where is_buy), 0) buy_sol, coalesce(sum(sol) filter (where not is_buy), 0) sell_sol, coalesce(sum(sol) filter (where is_buy and is_dev), 0) dev_buy_sol,
                            count(distinct u) filter (where is_buy and not is_dev) n_nc_buyers, epoch(min(bt) filter (where not is_dev)) first_nc_epoch,
                            max_by(vs / vt, {'o': ord, 'h': ph}) filter (where vs > 0 and vt > 0) last_price, max_by(rs, {'o': ord, 'h': ph}) last_real_sol, min_by(cfb, {'o': ord, 'h': ph}) first_cfb
                     from early group by mint)
        select a.*, coalesce(top.mx / nullif(top.tot, 0), 0) top1_share, coalesce(ss.mc, 0) / nullif(a.n_buy, 0) same_slot_share
        from agg a left join top using(mint) left join ss using(mint)""", variant))
    con.execute(f"""create or replace table oc as
        select c.mint, count(*) filter (where tr.is_buy) n_buy_after,
               max_by(tr.virtual_sol_reserves::double / tr.virtual_token_reserves, {{'o': tr.slot * 1000000 + coalesce(tr.tx_index, 0), 'h': tr.payload_hash}}) filter (where tr.block_time <= c.t + interval {t0 + 3600} second and tr.virtual_sol_reserves > 0 and tr.virtual_token_reserves > 0) price_1h
        from {tr} tr join L c on tr.mint = c.mint and tr.block_time > c.t + interval {t0} second and tr.block_time <= c.t + interval {WIN_H} hour group by c.mint""")
    con.execute(f"create or replace table gt as select mint, min(block_time) gt from {gr} group by mint")


def assemble(con, t0=60):
    """Join L with ef, oc, gt -> one row per launch with features (defaults for launches without early trades) and outcomes; creator history is added by the caller."""
    return con.execute(f"""select c.mint, c.creator, c.t, c.slot, c.mayhem, c.token22, c.namelen, c.symlen, c.host, c.vsol0, c.vtok0,
               coalesce(e.n_tr, 0) n_tr, coalesce(e.n_buy, 0) n_buy, coalesce(e.n_sell, 0) n_sell, coalesce(e.n_traders, 0) n_traders, coalesce(e.buy_sol, 0) buy_sol, coalesce(e.sell_sol, 0) sell_sol, coalesce(e.dev_buy_sol, 0) dev_buy_sol,
               coalesce(e.n_nc_buyers, 0) n_nc_buyers, coalesce(e.top1_share, 0) top1_share, coalesce(e.same_slot_share, 0) same_slot_share,
               coalesce(ln(e.last_price / (c.vsol0::double / c.vtok0)), 0) price_ratio_ln, coalesce(e.last_real_sol, 0) real_sol,
               coalesce(e.first_nc_epoch - epoch(c.t), {t0}) first_delay, coalesce(e.first_cfb, 0) first_cfb, e.last_price last_price0,
               coalesce(o.n_buy_after, 0) n_buy_after, o.price_1h, g.gt grad_time, (g.gt <= c.t + interval {t0} second) grad_by_t0,
               (g.gt > c.t + interval {t0} second and g.gt <= c.t + interval {WIN_H} hour) y_grad
        from L c left join ef e using(mint) left join oc o using(mint) left join gt g using(mint)""").df()


def self_test():
    ok = []; t = lambda nm, c: ok.append((nm, bool(c)))
    rng = np.random.default_rng(5); n = 400
    cre = rng.choice([f"c{i}" for i in range(25)], size=n); tt = np.sort(rng.integers(0, 6 * 24 * 3600, size=n)); tt[::37] = tt[1::37][:len(tt[::37])]            # include equal-time ties
    perm = rng.permutation(n); cre, tt = cre[perm], tt[perm]                                                                                                  # input order NOT time sorted
    v1 = rng.random(n) < 0.8; g = (rng.random(n) < 0.1).astype(int); v2 = rng.random(n) < 0.8; r = (rng.random(n) < 0.4).astype(int); m = (rng.random(n) < 0.3).astype(int)
    a = hist_features(cre, tt, v1, g, v2, r, m); b = hist_bruteforce(cre, tt, v1, g, v2, r, m)
    cols = ["n_prev", "n_prev_24h", "nk1", "sg", "nk2", "sr", "sm"]
    t("hist_features == brute force on 400 shuffled launches with ties (counts and sums, all 7 columns)", all(np.allclose(a[c].values, b[c].values) for c in cols))
    t("hist_features hours-since-last == brute force (incl. NaN for first launches)", np.allclose(a.hrs_since_last.values, b.hrs_since_last.values, equal_nan=True))
    # the leakage property: changing any outcome of a launch that is NOT known at t_i must not change row i's history features
    i = int(np.argmax(a.n_prev.values)); g2 = g.copy(); r2 = r.copy(); same = np.flatnonzero((cre == cre[i]) & ~(tt + WIN_H * 3600 <= tt[i])); g2[same] = 1 - g2[same]; r2[same] = 1 - r2[same]
    a2 = hist_features(cre, tt, v1, g2, v2, r2, m); t("flipping the outcomes of same-creator launches whose window has NOT ended by t_i does not change row i's history features", np.allclose(a2.loc[i, ["sg", "sr", "nk1", "nk2"]].values.astype(float), a.loc[i, ["sg", "sr", "nk1", "nk2"]].values.astype(float)) and len(same) > 0)
    # planted leak detector: a (wrong) version using ALL earlier outcomes must differ from the correct one somewhere
    wrong = hist_features(cre, tt, v1, g, v2, r, m, win_s=1); t("a window of 1 s (planted leak: outcomes treated as known immediately) is detected as different from the 6 h version", not np.allclose(wrong.sg.values, a.sg.values))
    t("first launch of every creator has n_prev = 0 and NaN hours since last", bool((a.loc[a.n_prev == 0, "hrs_since_last"].isna()).all()) and bool((a.n_prev >= 0).all()))
    # ---- toy event tables: known answers by hand
    con = duckdb.connect(); con.execute("set TimeZone='UTC'"); T0 = pd.Timestamp("2026-09-10 12:00:00", tz="UTC")
    def ts(sec): return T0 + pd.Timedelta(seconds=sec)
    L = pd.DataFrame([dict(mint="D", creator="cD", t=T0, slot=1000, mayhem=False, token22=False, namelen=3, symlen=2, host="x", vsol0=30_000_000_000, vtok0=1_000_000_000_000_000),
                      dict(mint="E", creator="cE", t=T0, slot=1000, mayhem=False, token22=False, namelen=3, symlen=2, host="x", vsol0=30_000_000_000, vtok0=1_000_000_000_000_000),
                      dict(mint="A", creator="cA", t=T0, slot=1000, mayhem=False, token22=False, namelen=3, symlen=2, host="x", vsol0=30_000_000_000, vtok0=1_000_000_000_000_000),
                      dict(mint="B", creator="cB", t=T0, slot=1000, mayhem=False, token22=False, namelen=3, symlen=2, host="x", vsol0=30_000_000_000, vtok0=1_000_000_000_000_000),
                      dict(mint="C", creator="cC", t=T0, slot=1000, mayhem=False, token22=False, namelen=3, symlen=2, host="x", vsol0=30_000_000_000, vtok0=1_000_000_000_000_000)])
    con.register("L_df", L); con.execute("create or replace temp table L as select * from L_df")
    rows = []
    def tr(mint, sec, slot, user, buy, sol, vs, vt, rs, cfb=50, txi=1, ph=None): rows.append(dict(block_time=ts(sec), slot=slot, tx_index=txi, payload_hash=(len(rows) + 1).to_bytes(4, "big") if ph is None else ph, mint=mint, trade_user=user, is_buy=True if buy else None, sol_amount=int(sol * 1e9), virtual_sol_reserves=vs, virtual_token_reserves=vt, real_sol_reserves=int(rs * 1e9), creator_fee_basis_points=cfb))
    V0, K0 = 30_000_000_000, 1_000_000_000_000_000
    tr("A", 0, 1000, "cA", True, 1.0, V0 + 1_000_000_000, K0 - 10**13, 1.0, cfb=30)               # dev buy at creation
    tr("A", 10, 1010, "b1", True, 2.0, V0 + 3_000_000_000, K0 - 3 * 10**13, 3.0)                # two buyers in the same slot 1010
    tr("A", 10, 1010, "b2", True, 1.0, V0 + 4_000_000_000, K0 - 4 * 10**13, 4.0, txi=2)
    tr("A", 30, 1030, "b1", False, 0.5, V0 + 3_500_000_000, K0 - 3.5 * 10**13, 3.5)             # last trade <= t0 (a sell)
    tr("A", 61, 1061, "b3", True, 100.0, V0 + 50_000_000_000, K0 - 9 * 10**14, 50.0)            # AFTER t0: must not enter features, enters outcomes
    tr("A", 100, 1100, "b4", True, 1.0, V0 + 51_000_000_000, K0 - 9.1 * 10**14, 51.0)           # AFTER t0, within 1 h: price_1h
    tr("A", 3 * 3600, 99999, "b5", True, 1.0, V0 + 52_000_000_000, K0 - 9.2 * 10**14, 52.0)     # AFTER t0, beyond 1 h but within 6 h
    tr("A", 7 * 3600, 999999, "b6", True, 1.0, V0 + 53_000_000_000, K0 - 9.3 * 10**14, 53.0)    # beyond 6 h: excluded from the outcome
    tr("C", 5, 1005, "cC", True, 1.0, V0 + 1_000_000_000, K0 - 10**13, 1.0)                     # only a dev buy: no non-creator trade
    tr("D", 3, 2000, "d1", True, 1.0, V0 + 2_000_000_000, K0 - 2 * 10**13, 2.0, txi=5, ph=b"\x01")          # same slot 2000: tx_index 5 ...
    tr("D", 3, 2000, "d2", True, 1.0, V0 + 9_000_000_000, K0 - 9 * 10**13, 9.0, txi=None, ph=b"\xff")        # ... and a trade WITHOUT tx_index (sorts first in the slot, so it is NOT last)
    tr("E", 3, 2000, "e1", True, 1.0, V0 + 2_000_000_000, K0 - 2 * 10**13, 2.0, txi=0, ph=b"\x01")           # exact tie on the key (slot, 0) between tx_index 0 and a missing tx_index: the larger payload_hash wins
    tr("E", 3, 2000, "e2", True, 1.0, V0 + 7_000_000_000, K0 - 7 * 10**13, 7.0, txi=None, ph=b"\x02")
    mk = lambda rr: pd.DataFrame(rr).assign(tx_index=lambda x: x.tx_index.astype("Int64")); con.register("tr_df", mk(rows)); con.execute("create or replace temp table trt as select * from tr_df")
    con.register("gr_df", pd.DataFrame([dict(mint="A", block_time=ts(2 * 3600)), dict(mint="B", block_time=ts(30)), dict(mint="C", block_time=ts(8 * 3600))])); con.execute("create or replace temp table grt as select * from gr_df")
    build_event_tables(con, "trt", "grt", 60); df = assemble(con, 60).set_index("mint")
    a = df.loc["A"]; c = df.loc["C"]; b = df.loc["B"]
    t("toy A features: 4 trades <= t0 (the 61 s trade is excluded), 3 buys, 1 sell, traders {cA,b1,b2}=3, buy SOL 4, sell SOL 0.5, dev buy 1, 2 non-creator buyers",
      a.n_tr == 4 and a.n_buy == 3 and a.n_sell == 1 and a.n_traders == 3 and abs(a.buy_sol - 4.0) < 1e-9 and abs(a.sell_sol - 0.5) < 1e-9 and abs(a.dev_buy_sol - 1.0) < 1e-9 and a.n_nc_buyers == 2)
    t("toy A: top-1 buyer share 2/4 = 0.5; same-slot share 2/3; first non-creator trade at 10 s; first cfb 30 (dev trade); last real SOL 3.5 (the sell)", abs(a.top1_share - 0.5) < 1e-9 and abs(a.same_slot_share - 2 / 3) < 1e-9 and a.first_delay == 10 and a.first_cfb == 30 and abs(a.real_sol - 3.5) < 1e-9)
    p_last = (V0 + 3_500_000_000) / (K0 - 3.5 * 10**13); t("toy A: price ratio is the log of last-trade price over creation price", abs(a.price_ratio_ln - np.log(p_last / (V0 / K0))) < 1e-9)
    t("toy outcomes A: buys after t0 within 6 h = 3 (61 s, 100 s, 3 h; the 7 h buy excluded); price_1h = the 100 s trade's price; graduated at 2 h -> y_grad 1, not by t0", a.n_buy_after == 3 and abs(a.price_1h - (V0 + 51_000_000_000) / (K0 - 9.1 * 10**14)) < 1e-9 and a.y_grad == True and a.grad_by_t0 == False)
    t("toy B: no trades -> defaults (0 trades, first_delay = 60, price ratio 0), graduated at 30 s -> grad_by_t0 True and y_grad False", b.n_tr == 0 and b.first_delay == 60 and b.price_ratio_ln == 0 and b.grad_by_t0 == True and b.y_grad == False)
    t("toy C: only a creator trade -> first_delay stays 60 (no non-creator trade), n_nc_buyers 0; graduation at 8 h is outside the 6 h outcome", c.first_delay == 60 and c.n_nc_buyers == 0 and c.y_grad == False)
    dD = df.loc["D"]; dE = df.loc["E"]
    t("ordering rule: a trade WITHOUT tx_index sorts first inside its slot (D: last trade = tx_index 5, real SOL 2.0, not the null-index trade with 9.0); exact tie on the key -> larger payload_hash wins (E: 7.0)", abs(dD.real_sol - 2.0) < 1e-9 and abs(dE.real_sol - 7.0) < 1e-9 and dD.n_tr == 2)
    # planted leak: changing events AFTER t0 must not change any feature; changing a pre-t0 event must
    rows2 = [dict(r) for r in rows]
    for r in rows2:
        if r["mint"] == "A" and r["block_time"] > ts(60): r["sol_amount"] = int(777e9); r["real_sol_reserves"] = int(777e9)
    con.register("tr_df2", mk(rows2)); con.execute("create or replace temp table trt2 as select * from tr_df2"); build_event_tables(con, "trt2", "grt", 60); a2 = assemble(con, 60).set_index("mint").loc["A"]
    featcols = ["n_tr", "n_buy", "n_sell", "n_traders", "buy_sol", "sell_sol", "dev_buy_sol", "n_nc_buyers", "top1_share", "same_slot_share", "price_ratio_ln", "real_sol", "first_delay", "first_cfb"]
    t("planted leak test: rewriting every event after t0 leaves ALL features of A unchanged", all(abs(float(a[k]) - float(a2[k])) < 1e-12 for k in featcols))
    rows3 = [dict(r) for r in rows]; rows3[1]["sol_amount"] = int(50e9); con.register("tr_df3", mk(rows3)); con.execute("create or replace temp table trt3 as select * from tr_df3"); build_event_tables(con, "trt3", "grt", 60); a3 = assemble(con, 60).set_index("mint").loc["A"]
    t("sensitivity check: rewriting a pre-t0 event DOES change the features (the previous test is not vacuous)", abs(a3.buy_sol - a.buy_sol) > 1.0)
    # ---- variants v2 / v3 on a toy launch whose trades include zero-reserve rows (sol_amount 0, reserves 0), known answers by hand
    conF = duckdb.connect(); conF.execute("set TimeZone='UTC'"); LF = L[L.mint == "A"].assign(mint="F", creator="cF"); conF.register("LF", LF); conF.execute("create temp table L as select * from LF")
    def zr(sec, user, buy, sol, vs, vt, rs, ph): return dict(block_time=ts(sec), slot=2000 + sec, tx_index=1, payload_hash=ph.to_bytes(4, "big"), mint="F", trade_user=user, is_buy=True if buy else None, sol_amount=int(sol * 1e9), virtual_sol_reserves=vs, virtual_token_reserves=vt, real_sol_reserves=int(rs * 1e9), creator_fee_basis_points=50)
    rowsF = [zr(3, "u0", True, 0, 0, 0, 0, 1), zr(5, "u1", True, 1.0, V0 + 1_000_000_000, K0 - 10**13, 1.0, 2), zr(10, "u2", True, 2.0, V0 + 3_000_000_000, K0 - 3 * 10**13, 3.0, 3), zr(20, "u3", True, 0, 0, 0, 0, 4), zr(25, "u1", False, 0, 0, 0, 0, 5)]
    conF.register("trF_df", pd.DataFrame(rowsF)); conF.execute("create temp table trF as select * from trF_df"); conF.register("grF_df", pd.DataFrame({"mint": ["F"], "block_time": [ts(2 * 3600)]})); conF.execute("create temp table grF as select * from grF_df"); res = {}
    for v in ("v1", "v2", "v3"): build_event_tables(conF, "trF", "grF", 60, v); res[v] = assemble(conF, 60).set_index("mint").loc["F"]
    t("v1 (pre-registered, defective): last trade is a zero-reserve row so real_sol = 0; counts include the zero rows (5 trades, 4 buyers); first non-creator trade at 3 s", res["v1"].real_sol == 0 and res["v1"].n_tr == 5 and res["v1"].n_traders == 4 and abs(res["v1"].first_delay - 3) < 1e-9 and abs(res["v1"].buy_sol - 3.0) < 1e-9)
    t("v2: real_sol = 3.0 (last trade with valid reserves); every other feature identical to v1", abs(res["v2"].real_sol - 3.0) < 1e-9 and all(abs(float(res["v2"][k]) - float(res["v1"][k])) < 1e-12 for k in featcols if k != "real_sol"))
    t("v3: zero-reserve rows removed: 2 trades, 2 buys, 0 sells, 2 traders, buy_sol 3.0, real_sol 3.0, first non-creator trade at 5 s, price ratio unchanged", res["v3"].n_tr == 2 and res["v3"].n_buy == 2 and res["v3"].n_sell == 0 and res["v3"].n_traders == 2 and abs(res["v3"].buy_sol - 3.0) < 1e-9 and abs(res["v3"].real_sol - 3.0) < 1e-9 and abs(res["v3"].first_delay - 5) < 1e-9 and abs(res["v3"].price_ratio_ln - res["v1"].price_ratio_ln) < 1e-12)
    hb1, hb3 = hourly_buys(conF, "trF", "v1"), hourly_buys(conF, "trF", "v3"); t("hourly market buy count: v1 counts the 3 zero-reserve buys with the 2 valid ones (4 buys), v3 only the 2 valid buys", int(hb1.sum()) == 4 and int(hb3.sum()) == 2)
    try: ef_sql("select 1", "v9"); t("unknown variant is rejected", False)
    except AssertionError: t("unknown variant is rejected", True)
    nn = sum(1 for _, k in ok if k); print(f"SELF-TEST idea_pred_features: {nn}/{len(ok)} passed")
    for nm, k in ok: print(f"  [{'PASS' if k else 'FAIL'}] {nm}")
    sys.exit(0 if nn == len(ok) else 1)


def run(t0, variant="v1"):
    tag = "" if variant == "v1" else f"_{variant}"
    t00 = time.time(); lines = []
    def out(x=""): print(x, flush=True); lines.append(str(x))
    R = glob.glob("hf_cache/datasets--Slinky21--Pumpfun_v2_dataset/snapshots/*/p01_2026-08_to_2026-11")[0]; TR = f"read_parquet('{R}/*/trade/*.parquet')"; GR = f"read_parquet('{R}/*/graduate/*.parquet')"; CR = f"read_parquet('{R}/*/create/*.parquet')"
    con = duckdb.connect(); con.execute("set TimeZone='UTC'; set threads=4; set memory_limit='9GB'; set preserve_insertion_order=false; set temp_directory='duckdb_tmp'")
    P = pd.read_parquet(PANEL); burn_end = P.t.min() + pd.Timedelta(days=14)
    out(f"IDEA_PRED FEATURES  t0 = creation + {t0}s   VARIANT {variant}   panel {len(P):,} launches; burn-in end {burn_end}")
    P["t_s"] = (P.t.astype("int64") // 10**9) if str(P.t.dtype).endswith("[ns, UTC]") else (P.t.astype("datetime64[s, UTC]").astype("int64"))
    H = hist_features(P.creator.values, P.t_s.values, P.valid_o1.values, P.grad6.values, P.valid_o23.values, P.reach10.values, P.mayhem.astype(int).values); H["mint"] = P.mint.values
    out(f"[1] creator-history counts built for all {len(H):,} launches ({time.time() - t00:.0f}s); share with n_prev = 0: {float((H.n_prev == 0).mean()):.4f}")
    mk = pd.read_parquet(MASKS); mk.index = pd.DatetimeIndex(mk.index).tz_convert("UTC"); grid0 = mk.index[0]
    h = np.floor((P.t - grid0).dt.total_seconds().values / 3600).astype(int); prev_ok = np.zeros(len(P), bool); inside = (h >= 1) & (h < len(mk))
    anym = (mk["create"].values | mk["graduate"].values | mk["trade"].values); prev_ok[inside] = ~anym[h[inside] - 1]
    P["prev_hour_clean"] = prev_ok; P["hour_idx"] = h
    base = (P.t >= burn_end) & P.valid_launch & P.valid_o1 & P.valid_o23
    out(f"[2] after burn-in and validity flags: {int(base.sum()):,} launches; additionally dropped because the PREVIOUS clock hour is masked in any table: {int((base & ~P.prev_hour_clean).sum()):,}")
    elig = P[base & P.prev_hour_clean].copy()
    con.execute(f"""create temp table crs as select mint, min_by(token_program, ord) token_program, min_by(token_name, ord) nm, min_by(symbol, ord) sy, min_by(uri, ord) uri, min_by(virtual_sol_reserves, ord) vsol0, min_by(virtual_token_reserves, ord) vtok0
                    from (select *, epoch(block_time)::bigint * 1000000000 + slot ord from {CR}) group by mint""")
    con.register("el", elig[["mint", "creator", "t", "slot", "mayhem"]])
    con.execute(f"""create temp table L as select e.mint, e.creator, e.t, e.slot, e.mayhem, (c.token_program = '{TOKEN22}') token22, length(coalesce(c.nm, '')) namelen, length(coalesce(c.sy, '')) symlen,
                    coalesce(regexp_extract(c.uri, '^https?://([^/]+)', 1), '') host, c.vsol0, c.vtok0 from el e join crs c using(mint) where c.vsol0 > 0 and c.vtok0 > 0""")
    nL = con.execute("select count(*) from L").fetchall()[0][0]; out(f"[3] launches with static create fields and positive creation reserves: {nL:,} of {len(elig):,}  ({time.time() - t00:.0f}s)")
    build_event_tables(con, TR, GR, t0, variant); out(f"[4] event tables built: early trades {con.execute('select count(*) from early').fetchall()[0][0]:,}; features for {con.execute('select count(*) from ef').fetchall()[0][0]:,} launches; outcomes for {con.execute('select count(*) from oc').fetchall()[0][0]:,}  ({time.time() - t00:.0f}s)")
    hb = hourly_buys(con, TR, variant)
    hg = con.execute("select epoch(date_trunc('hour', gt))::bigint hs, count(*) ng from gt group by 1").df().set_index("hs").ng
    hl = P.assign(hs=(P.t_s // 3600) * 3600).groupby("hs").size()
    df = assemble(con, t0); df = df.merge(elig[["mint", "valid_o1", "valid_o23", "grad6", "reach10", "k"]], on="mint", how="left").merge(H, on="mint", how="left")
    ps = ((df.t.astype("datetime64[s, UTC]").astype("int64") // 3600) * 3600 - 3600)
    df["m_launches"] = hl.reindex(ps).fillna(0).values; df["m_buys"] = hb.reindex(ps).fillna(0).values; df["m_grads"] = hg.reindex(ps).fillna(0).values
    df["y_reach"] = (df.n_buy_after >= 10).astype(int); df["y_grad"] = df.y_grad.fillna(False).astype(int); df["grad_by_t0"] = df.grad_by_t0.fillna(False).astype(bool); df["y_placebo"] = (df.slot % 2).astype(int)
    df["token22"] = df.token22.astype(bool); df["mayhem"] = df.mayhem.astype(bool)
    df.to_parquet(f"{OUT}/features_t0_{t0}{tag}.parquet")
    out(f"[5] features table: {len(df):,} rows, {df.shape[1]} columns; unique mints {df.mint.nunique():,}; launches already graduated by t0 (to be excluded as ineligible): {int(df.grad_by_t0.sum()):,}; with >= 1 trade by t0: {float((df.n_tr > 0).mean()):.4f}; mayhem {float(df.mayhem.mean()):.4f}")
    nul = df.isna().sum(); out("    NaN counts per column (only columns with NaN): " + str({k: int(v) for k, v in nul[nul > 0].items()}))
    out("    feature marginals (all periods pooled; NO outcome statistic printed here by design):")
    for c in ["n_tr", "n_buy", "n_traders", "buy_sol", "dev_buy_sol", "n_nc_buyers", "top1_share", "same_slot_share", "price_ratio_ln", "real_sol", "first_delay", "first_cfb", "n_prev", "n_prev_24h", "hrs_since_last", "m_launches", "m_buys", "m_grads", "namelen", "symlen", "vsol0"]:
        x = df[c].astype(float); out(f"      {c:<16} mean {x.mean():>14.4f}  p50 {x.quantile(.5):>12.4f}  p90 {x.quantile(.9):>12.4f}  p99 {x.quantile(.99):>14.4f}  max {x.max():>16.4f}")
    out(f"    top URI hosts: {df.host.value_counts().head(6).to_dict()}; Token-2022 share {float(df.token22.mean()):.4f}")
    out(f"[done] {time.time() - t00:.0f}s"); open(f"{OUT}/features_run_output_t0_{t0}{tag}.txt", "w").write("\n".join(lines) + "\n")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--self-test", action="store_true"); ap.add_argument("--run", action="store_true"); ap.add_argument("--t0", type=int, default=60); ap.add_argument("--variant", default="v1", choices=["v1", "v2", "v3"]); a = ap.parse_args()
    if a.self_test: self_test()
    if a.run: run(a.t0, a.variant)
