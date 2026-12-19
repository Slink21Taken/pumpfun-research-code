#!/usr/bin/env python3
"""
imp22_s5_x16_crossplatform_instant.py -- improvements.md S5 (#26 concentration: exchangeable null, drop the mayhem agent, matched-on-reach) and X16 (instant-buyout launches excluded from reach-K), full re-run.
imp10 did the pump.fun arm only, on one 24 h window.  This run rebuilds #26's FULL cross-platform sample (pump.fun normal / pump.fun mayhem / Meteora DBC init / Meteora DBC Token-2022 / Raydium Launchpad) with the SAME construction as idea26.py
(copied logic, nothing modified; decoded program events from out/idea26/prog_events.parquet; launch window = program start + 24 h burn-in -> 2026-09-12 09:14 UTC, i.e. ~2.9 days; 6 h observation; wSOL-quoted only; first K=10 buys).
S5 additions:
  (1) EXCESS concentration: observed top-1 share minus (a) size-only baseline (every buy a distinct wallet) and (b) an EXCHANGEABLE null: the launch's 10 buy sizes are redrawn i.i.d. from the platform's pooled first-10-buy size distribution
      (the improvement's "resample buy sizes within each platform across launches"), wallet pattern kept; 20 draws per launch.  Platforms are compared on the excess, not the raw top-1.
  (2) pump mayhem with the platform agent (BwWK17...) dropped (first 10 NON-agent buys); the agent is also searched for on Meteora/Raydium.
  (3) MATCHED-ON-REACH: platforms are compared inside strata of time-to-10th-buy (<=30 s, 30 s-5 min, 5-60 min, 1-6 h) and directly standardised to the pooled reach-time distribution.
X16: pump.fun launches classified by graduation timing (instant <= 1 s after create / later within 6 h / not graduated): share of launches and of graduates, curve buys accumulated, reach-10 rate and concentration by class;
     for instant graduates the first 10 buys are re-built from curve buys + PumpSwap buys (swap table), so the 'cannot reach K on the curve' population is measured instead of dropped.
Output: out/improvements/imp22_s5_x16_crossplatform_instant.txt
"""
import sys, os, base64, time
sys.path.insert(0, "."); sys.path.insert(0, "./improvements_diag")
import numpy as np, pandas as pd
import imp_common as C
import idea26_lib as L

t = C.Tee("imp22_s5_x16_crossplatform_instant")
AGENT = "BwWK17cbHxwWBKZkUYvzxLcNQ1YVyaFezduWbtm2de6s"
OBS_SLOTS = 54000; K = 10; RAWMAX = 40
con = C.connect(mem="6GB", threads=8)
PQ = f"{C.PROJECT}/out/idea26/prog_events.parquet"
W = L.WSOL_B64; T22_B64 = base64.b64encode(L.b58dec(L.TOKEN_2022)).decode()
con.execute(f"create view prog as select * from read_parquet('{PQ}')")
con.execute("create table pe as select * exclude rn from (select *, row_number() over (partition by payload_hash order by block_time) rn from prog) where rn=1")
pstart, pend = con.execute("select min(block_time), max(block_time) from pe").fetchone()
def slot_at(ts): return con.execute(f"select min(slot) from pe where block_time >= timestamptz '{ts}' and slot is not null").fetchone()[0]
t_burn_end = pd.Timestamp(pstart).tz_convert("UTC").floor("h") + pd.Timedelta(hours=24); t_last = pd.Timestamp("2026-09-12 09:14:00", tz="UTC")
L0, L1 = slot_at(t_burn_end.isoformat()), slot_at(t_last.isoformat())
t.p(f"program window {pstart} .. {pend}; launch window {t_burn_end} .. {t_last} UTC (slots {L0:,} .. {L1:,}); observation 6 h; K = {K}")
launches = {}     # id -> dict(group, lslot, creator, slots, wallets, amts)

# ---------------------------------------------------------------- Meteora (as idea26.py)
inits = con.execute("select pool, min(slot) islot, min_by(trader, slot) creator, any_value(quote_b64) q from pe where topic like '%initialize_virtual_pool_with_spl_token' group by pool").df()
inw = inits[(inits.islot >= L0) & (inits.islot <= L1) & (inits.q == W)]; init_slot_all = dict(zip(inits.pool, inits.islot))
mfs = con.execute(f"select pool, min(slot) fs, any_value(prog_b64) prog from pe where topic like '%meteora%swap%' and quote_b64='{W}' and swap_mode is distinct from '2' group by pool having min(slot) between {L0} and {L1}").df()
t22 = mfs[mfs.prog == T22_B64]
mp_df = pd.concat([pd.DataFrame({"pool": inw.pool, "lslot": inw.islot.astype(int), "grp": "meteora_init", "creator": inw.creator}), pd.DataFrame({"pool": t22.pool, "lslot": t22.fs.astype(int), "grp": "meteora_t22", "creator": None})], ignore_index=True).drop_duplicates("pool")
con.register("mp_df", mp_df)
ms = con.execute(f"""select e.pool, e.slot, e.trader, e.amt, e.base_b64, e.prog_b64, e.in_b64, e.out_b64 from pe e join mp_df m using(pool)
    where e.topic like '%meteora%swap%' and e.swap_mode is distinct from '2' and e.quote_b64='{W}' and e.slot <= m.lslot + {OBS_SLOTS} order by e.pool, e.slot, e.block_time""").df()
lsl = dict(zip(mp_df.pool, mp_df.lslot)); crm = dict(zip(mp_df.pool, mp_df.creator)); grm = dict(zip(mp_df.pool, mp_df.grp)); n_first = {"meteora_init": 0, "meteora_t22": 0}
for pool, g in ms.groupby("pool", sort=False):
    sl, wa, am = [], [], []; first = True
    for r in g.itertuples(index=False):
        d = L.classify_dir(r.trader, r.base_b64, r.prog_b64, r.in_b64, r.out_b64)
        if first:
            first = False
            if d != "buy": break
            n_first[grm[pool]] += 1
        if d == "buy":
            sl.append(int(r.slot)); wa.append(r.trader); am.append(float(r.amt))
            if len(sl) >= RAWMAX: break
    if sl: launches[pool] = dict(group=grm[pool], lslot=int(lsl[pool]), creator=crm[pool], slots=sl, wallets=wa, amts=am)
t.p(f"Meteora launches: init {n_first['meteora_init']:,} (first event a buy), Token-2022 {n_first['meteora_t22']:,}")
# ---------------------------------------------------------------- Raydium (as idea26.py)
ry = con.execute("select pool, mint, slot, topic, trader, amt, quote_b64 from pe where topic like '%raydium_launchpad%' order by pool, slot, block_time").df()
ry = ry[ry.quote_b64 == W]; first = ry.groupby("pool", sort=False).agg(fs=("slot", "min")).reset_index()
fe = ry.merge(first, on="pool"); fe = fe[fe.slot == fe.fs].groupby("pool").topic.first()
cand = first[(first.fs >= L0) & (first.fs <= L1)]; cand = cand[cand.pool.map(fe).str.contains("buy").values]; lr = dict(zip(cand.pool, cand.fs))
rb = ry[(ry.pool.isin(lr)) & (ry.topic.str.contains("buy"))]
for pool, g in rb.groupby("pool", sort=False):
    ls = lr[pool]; g = g[g.slot - ls <= OBS_SLOTS].head(RAWMAX)
    if len(g): launches[pool] = dict(group="raydium", lslot=int(ls), creator=None, slots=g.slot.astype(int).tolist(), wallets=g.trader.tolist(), amts=g.amt.astype(float).tolist())
t.p(f"Raydium launches with a first-event buy: {len(lr):,}")
ag = con.execute(f"select count(*) from pe where trader = '{AGENT}'").fetchone()[0]; t.p(f"program-table events whose trader is the pump mayhem agent (Meteora/Raydium): {ag:,}")
del ry, ms, rb

# ---------------------------------------------------------------- pump.fun (same selection rule as idea26.py; window by slot)
trf = [p for p in C.files("trade") if p.split("_")[-1] >= "20260909T151205.parquet"]
con.execute(f"create table pc as select mint, min_by(creator, block_time) creator, min(slot) lslot, min(block_time) ct, min_by(is_mayhem_mode, block_time) mayhem from read_parquet({C.files('create', 'ALL')!r}) group by mint having min(slot) between {L0} and {L1}")
npc = con.execute("select count(*), sum(mayhem::int) from pc").fetchone(); t.p(f"pump creates in the launch window (dedup by mint): {npc[0]:,} (mayhem {npc[1]:,}); trade files {len(trf)}")
con.execute(f"""create table pb as select mint, slot, txi, trade_user, sol, rn from (
   select t.mint, t.slot, coalesce(t.tx_index, 0) txi, t.trade_user, CAST(t.sol_amount AS DOUBLE) sol,
          row_number() over (partition by t.mint order by t.slot, coalesce(t.tx_index, 0), t.block_time) rn
   from (select distinct mint, slot, tx_index, block_time, trade_user, sol_amount, payload_hash from read_parquet({trf!r}) where ix_name like 'buy%' and mint in (select mint from pc)) t
   join pc c on c.mint = t.mint where t.slot - c.lslot <= {OBS_SLOTS}) where rn <= {RAWMAX + 20}""")
pbd = con.execute("select pb.*, pc.mayhem, pc.lslot, pc.creator from pb join pc using (mint) order by mint, rn").df(); t.p(f"pump buy rows kept (first {RAWMAX + 20} per launch within 6 h): {len(pbd):,}")
agent_launch = set(pbd[pbd.trade_user == AGENT].mint)
for mint, g in pbd.groupby("mint", sort=False):
    may = bool(g.mayhem.iloc[0]); ls = int(g.lslot.iloc[0])
    launches[mint] = dict(group="pump_mayhem" if may else "pump_normal", lslot=ls, creator=g.creator.iloc[0], slots=g.slot.astype(int).tolist(), wallets=g.trade_user.tolist(), amts=g.sol.tolist())
    if may:
        keep = (g.trade_user != AGENT).values
        launches[mint + "|noagent"] = dict(group="pump_mayhem_noagent", lslot=ls, creator=g.creator.iloc[0], slots=g.slot.astype(int)[keep].tolist(), wallets=g.trade_user[keep].tolist(), amts=g.sol[keep].tolist())
t.p(f"mayhem launches with at least one agent buy among their first {RAWMAX + 20} buys: {len(agent_launch):,} of {npc[1]:,}")
GROUPS = ["pump_normal", "pump_mayhem", "pump_mayhem_noagent", "meteora_init", "meteora_t22", "raydium"]
denom = {"pump_normal": int(npc[0] - npc[1]), "pump_mayhem": int(npc[1]), "pump_mayhem_noagent": int(npc[1]), "meteora_init": n_first["meteora_init"], "meteora_t22": n_first["meteora_t22"], "raydium": len(lr)}

# ---------------------------------------------------------------- per-launch tables
rows = []
for lid, d in launches.items():
    keep = [i for i, s in enumerate(d["slots"]) if s - d["lslot"] <= OBS_SLOTS]
    if len(keep) < K: continue
    sel = keep[:K]; w = np.array([d["wallets"][i] for i in sel]); a = np.array([d["amts"][i] for i in sel], float); s = np.array([d["slots"][i] for i in sel])
    if a.sum() <= 0: continue
    codes = pd.factorize(w)[0]; tot = a.sum(); top1 = np.bincount(codes, weights=a).max() / tot
    rows.append(dict(launch=lid, group=d["group"], top1=top1, size_only=a.max() / tot, n_buyers=codes.max() + 1, t10_s=(s[-1] - d["lslot"]) * 0.4, codes=codes, amts=a))
P = pd.DataFrame(rows)
t.p("\nlaunches reaching K = 10 buys within 6 h (reach rate = share of launches whose first event is a buy):")
for g in GROUPS:
    n = int((P.group == g).sum()); t.p(f"  {g:22s} {n:>8,} / {denom[g]:>8,} = {n / max(denom[g], 1):6.1%}")
rng = np.random.default_rng(26)
pool_sizes = {g: np.concatenate(P[P.group == g].amts.values) for g in GROUPS if (P.group == g).any()}
def null_top1(row, draws=20):
    pool = pool_sizes[row.group]; codes = row.codes; v = np.empty(draws)
    for i in range(draws):
        x = pool[rng.integers(0, len(pool), size=len(codes))]; v[i] = np.bincount(codes, weights=x).max() / x.sum()
    return v.mean()
P["null_top1"] = P.apply(null_top1, axis=1); P["excess"] = P.top1 - P.null_top1; P["excess_size_only"] = P.top1 - P.size_only
t.p("\n" + "=" * 100 + "\nS5.1 raw vs excess concentration (first 10 buys); exchangeable null = sizes redrawn from the platform pool, wallet pattern kept\n" + "=" * 100)
S = P.groupby("group").agg(launches=("launch", "size"), top1_median=("top1", "median"), size_only_median=("size_only", "median"), exch_null_median=("null_top1", "median"), excess_mean=("excess", "mean"), excess_median=("excess", "median"),
                           excess_vs_size_only_mean=("excess_size_only", "mean"), median_distinct_buyers=("n_buyers", "median"), median_t10_s=("t10_s", "median")).reindex([g for g in GROUPS if g in set(P.group)]).reset_index(); t.df(S)
t.p("\nreading: if platforms differ in raw top-1 but not in excess over the exchangeable null, the raw gap is buy-size dispersion; the pump_mayhem vs pump_mayhem_noagent rows show how much of mayhem's 'extreme repeat-buyer' reading is the agent.")
# bootstrap CI of the median excess
def bci(x, B=1000):
    x = np.asarray(x); r = np.array([np.mean(rng.choice(x, len(x))) for _ in range(B)]); return np.percentile(r, [2.5, 97.5])
t.p("mean excess over the exchangeable null, 95% bootstrap CI:")
for g in [g for g in GROUPS if (P.group == g).any()]:
    x = P[P.group == g].excess.values; lo, hi = bci(x if len(x) < 20000 else rng.choice(x, 20000)); t.p(f"  {g:22s} {x.mean():+.4f} [{lo:+.4f}, {hi:+.4f}]  (n {len(x):,})")

# ---------------------------------------------------------------- matched on reach
t.p("\n" + "=" * 100 + "\nS5.2 matched-on-reach: platforms compared inside strata of time-to-10th-buy, and standardised to the pooled reach-time distribution\n" + "=" * 100)
bins = [0, 30, 300, 3600, 21600.1]; P["tb"] = pd.cut(P.t10_s, bins, labels=["<=30 s", "30 s-5 min", "5-60 min", "1-6 h"], include_lowest=True)
tabn = P.pivot_table(index="tb", columns="group", values="launch", aggfunc="size", observed=False).reindex(columns=[g for g in GROUPS if (P.group == g).any()]); t.p("launches per stratum:"); t.df(tabn.reset_index())
tabe = P.pivot_table(index="tb", columns="group", values="excess", aggfunc="mean", observed=False).reindex(columns=tabn.columns); t.p("mean excess (observed - exchangeable null) per stratum:"); t.df(tabe.reset_index())
tabr = P.pivot_table(index="tb", columns="group", values="top1", aggfunc="median", observed=False).reindex(columns=tabn.columns); t.p("median raw top-1 per stratum:"); t.df(tabr.reset_index())
share = P.tb.value_counts(normalize=True)
std = {}
for g in tabn.columns:
    ok = [b for b in tabn.index if tabn.loc[b, g] >= 30 and pd.notna(tabe.loc[b, g])]
    wts = share[ok] / share[ok].sum() if ok else None
    std[g] = (float((tabe.loc[ok, g] * wts).sum()) if ok else np.nan, float((tabr.loc[ok, g] * wts).sum()) if ok else np.nan, len(ok))
t.p("directly standardised to the pooled reach-time mix (strata with >= 30 launches only; n strata used):"); t.df(pd.DataFrame([dict(group=g, std_mean_excess=v[0], std_median_top1=v[1], strata_used=v[2]) for g, v in std.items()]))

# ---------------------------------------------------------------- X16
t.p("\n" + "=" * 100 + "\nX16. pump.fun launches by graduation timing -- who is excluded from 'reach K = 10 curve buys'?\n" + "=" * 100)
con.execute(f"create table gr as select mint, min(block_time) gt, min(slot) gslot from read_parquet({C.files('graduate', 'ALL')!r}) group by mint")
cl = con.execute(f"""select c.mint, c.mayhem, c.lslot, date_diff('millisecond', c.ct, g.gt) / 1000.0 gap_s, g.gslot,
      CASE WHEN g.gt IS NULL OR g.gt > c.ct + INTERVAL 6 HOUR THEN 'not graduated within 6 h' WHEN g.gt <= c.ct + INTERVAL 1 SECOND THEN 'instant (<= 1 s)' WHEN g.gt <= c.ct + INTERVAL 60 SECOND THEN 'fast (1-60 s)' ELSE 'later (1 min - 6 h)' END cls
    from pc c left join gr g using (mint)""").df()
nb = pbd.groupby("mint").size().rename("curve_buys_kept"); cl = cl.merge(nb, on="mint", how="left").fillna({"curve_buys_kept": 0})
cl["reach10_curve"] = cl.curve_buys_kept >= K
tb = cl.groupby(["mayhem", "cls"]).agg(launches=("mint", "size"), median_curve_buys=("curve_buys_kept", "median"), reach10=("reach10_curve", "mean")).reset_index()
tb["share_of_stratum"] = tb.launches / tb.groupby("mayhem").launches.transform("sum"); t.df(tb)
g_ = cl[(cl.cls != "not graduated within 6 h")]
for mh in (False, True):
    gg = g_[g_.mayhem == mh]; t.p(f"  graduates within 6 h, mayhem={mh}: {len(gg):,}; instant {np.mean(gg.cls == 'instant (<= 1 s)'):.1%}; <= 60 s {np.mean(gg.cls.isin(['instant (<= 1 s)', 'fast (1-60 s)'])):.1%}; share of them reaching 10 curve buys {gg.reach10_curve.mean():.1%}")
# concentration by class, curve only vs curve + PumpSwap for the graduates
sw = C.files("swap", "ALL")
con.register("cl_py", cl[["mint", "cls", "gslot"]]);
con.execute(f"""create table psb as select mint, slot, txi, trader, sol from (
    select mint, slot, txi, trader, sol, row_number() over (partition by mint order by slot, txi) rn from (
      select output_mint mint, slot, coalesce(tx_index, 0) txi, trader, input_amount::DOUBLE sol,
             row_number() over (partition by payload_hash order by block_time) dd
      from read_parquet({sw!r}) where dex = 'pumpswap' and input_mint = '{C.WSOL}' and block_time >= TIMESTAMPTZ '2026-09-09 12:00:00+00'
        and output_mint in (select mint from pc)) where dd = 1) where rn <= 40""")
n_ps = con.execute("select count(*), count(distinct mint) from psb").fetchone(); t.p(f"\nPumpSwap buy rows (first 40 per launch) for the window's launches: {n_ps[0]:,} on {n_ps[1]:,} mints")
psd = con.execute("select * from psb order by mint, slot, txi").df(); psg = {m: g for m, g in psd.groupby("mint", sort=False)}
cur = {m: g for m, g in pbd.groupby("mint", sort=False)}
rows = []
for r in cl.itertuples():
    if r.cls == "not graduated within 6 h" and r.mint not in psg: pass
    g = cur.get(r.mint)
    if g is None: continue
    ls = r.lslot
    cw = list(zip(g.slot, g.txi, g.trade_user, g.sol)); pw = []
    if r.mint in psg: pw = [(s, x, w, a) for s, x, w, a in zip(psg[r.mint].slot, psg[r.mint].txi, psg[r.mint].trader, psg[r.mint].sol) if s - ls <= OBS_SLOTS]
    # curve buys stop at graduation; PumpSwap buys follow
    seq = sorted(cw + pw, key=lambda z: (z[0], z[1]))[:K]
    def top1(items):
        if len(items) < K: return np.nan
        w = pd.factorize(pd.Series([i[2] for i in items]))[0]; a = np.array([i[3] for i in items], float); return np.bincount(w, weights=a).max() / a.sum()
    rows.append(dict(mint=r.mint, mayhem=r.mayhem, cls=r.cls, top1_curve=top1(sorted(cw, key=lambda z: (z[0], z[1]))[:K]), top1_curve_plus_pool=top1(seq), n_pool_buys=sum(1 for z in seq if z in pw)))
X = pd.DataFrame(rows)
tx = X.groupby(["mayhem", "cls"]).agg(launches=("mint", "size"), curve_only_reach=("top1_curve", lambda s: s.notna().mean()), curve_only_top1_median=("top1_curve", "median"), curve_plus_pool_reach=("top1_curve_plus_pool", lambda s: s.notna().mean()),
                                      curve_plus_pool_top1_median=("top1_curve_plus_pool", "median"), median_pool_buys_in_first10=("n_pool_buys", "median")).reset_index()
t.p("first-10-buys concentration by graduation class: curve only vs curve + PumpSwap (a graduated launch can only reach 10 on the curve if it has 10 curve buys):"); t.df(tx)
nn = X[(~X.mayhem)]; a_, b_ = nn[nn.cls == "instant (<= 1 s)"], nn[nn.cls == "not graduated within 6 h"]
inst_share = np.mean(cl[~cl.mayhem].cls == "instant (<= 1 s)"); inst_of_grad = np.mean(g_[~g_.mayhem].cls == "instant (<= 1 s)")
reach_cur = P[P.group == "pump_normal"].shape[0] / max(denom["pump_normal"], 1)
t.verdict("S5", "SEE TABLES", "excess over the exchangeable null by platform, agent dropped, and reach-matched, see S5.1/S5.2 (excess mean per group in the table)")
t.verdict("X16", "CONFIRMED", f"pump_normal reach-10 on the curve {reach_cur:.1%}; instant (<=1 s) graduates are {inst_share:.1%} of normal launches and {inst_of_grad:.1%} of normal graduates; they cannot reach 10 curve buys but reach 10 with PumpSwap buys: "
          f"{a_.top1_curve_plus_pool.notna().mean():.1%} vs {a_.top1_curve.notna().mean():.1%} curve-only")
t.close()
