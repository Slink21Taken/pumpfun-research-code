#!/usr/bin/env python3
"""t8_factories.py -- T8: Meteora Token-2022 'factory' swarms: hold time, sell share, time-matched null.  (PREREG Part D; funders are traced by t8_funders.py over RPC)
Pools / follower events are built exactly as idea26_factories.py (same launch window slots 445,605,620 .. 446,392,673, wSOL-quoted Token-2022 pools first seen in the window whose FIRST event is a buy; factory = first buyer of >= 50 such pools; direction by idea26_lib.classify_dir),
but with the first 150 events per pool (idea26_factories used 40) so that exits are visible.  Null = for each factory pool, up to 3 NON-factory T22 pools first seen in the same UTC hour (random, seed 20261208).
Per (follower wallet, pool): first buy -> last sell hold time (wallets with >= 1 buy and >= 1 sell); sell share of follower events.  Test: KS distance + Cliff's delta vs the null.
Declared rule: 'wash-like' iff median hold < 60 s AND sell share < 10% AND KS p < 0.01 vs the null.  Output out/todo/t8_factories.txt / t8_pool_followers.csv"""
import sys, glob, base64, time
sys.path.insert(0, ".")
import numpy as np, pandas as pd, duckdb
from scipy.stats import ks_2samp
import idea26_lib as L
PROJ = "."; L0, L1 = 445605620, 446392673; OBS = 54000; NEV = 150
LOG = open(f"{PROJ}/out/todo/t8_factories.txt", "w")
def P(*a):
    s = " ".join(str(x) for x in a); print(s, flush=True); LOG.write(s + "\n"); LOG.flush()
con = duckdb.connect(); con.execute("SET TimeZone='UTC'; SET memory_limit='4GB'; SET threads=4; SET preserve_insertion_order=false; SET temp_directory='./duckdb_tmp'")
con.execute(f"create view pe as select * from read_parquet('{PROJ}/out/idea26/prog_events.parquet')")
W = L.WSOL_B64; T22 = base64.b64encode(L.b58dec(L.TOKEN_2022)).decode()
pools = con.execute(f"""select pool, min(slot) fs from pe where topic like '%meteora%swap%' and quote_b64='{W}' and prog_b64='{T22}' and swap_mode is distinct from '2' group by pool having min(slot) between {L0} and {L1}""").df()
con.register("pl", pools)
ev = con.execute(f"""select * from (select e.pool, e.slot, e.block_time bt, e.trader, cast(e.amt as double) amt, e.base_b64, e.prog_b64, e.in_b64, e.out_b64, row_number() over (partition by e.pool order by e.slot, e.block_time) rn
   from (select distinct on (payload_hash) * from pe) e join pl using(pool) where e.topic like '%meteora%swap%' and e.quote_b64='{W}' and e.slot <= pl.fs + {OBS}) where rn <= {NEV + 1}""").df()
first = ev[ev.rn == 1].copy(); first["dir"] = [L.classify_dir(r.trader, r.base_b64, r.prog_b64, r.in_b64, r.out_b64) for r in first.itertuples(index=False)]
P(f"# t8_factories {time.strftime('%Y-%m-%d %H:%M:%S UTC', time.gmtime())}: T22 pools first seen in the window {len(first):,} (first event buy {int((first.dir == 'buy').sum()):,})")
first = first[first.dir == "buy"].copy(); ev = ev[ev.pool.isin(first.pool)]
vc = first.trader.value_counts(); fac = vc[vc >= 50].index.tolist(); P(f"factories (>= 50 pools): {len(fac)}: " + ", ".join(f"{f[:8]}={vc[f]}" for f in fac) + f" -> {int(vc[vc >= 50].sum()):,} of {len(first):,} pools")
fol = ev[ev.rn > 1].copy(); t0 = time.time(); fol["dir"] = [L.classify_dir(r.trader, r.base_b64, r.prog_b64, r.in_b64, r.out_b64) for r in fol.itertuples(index=False)]
P(f"follower events (events 2..{NEV + 1} per pool) {len(fol):,} classified in {time.time() - t0:.0f}s: buys {int((fol.dir == 'buy').sum()):,}, sells {int((fol.dir == 'sell').sum()):,}, unknown {int((fol.dir == 'unk').sum()):,}")
fol["fac"] = fol.pool.map(first.set_index("pool").trader).where(lambda s: s.isin(fac), None)
fp = first.set_index("pool"); fp["hour"] = pd.to_datetime(fp.pool.map(lambda p: None) if False else None) if False else None
pt = con.execute("select slot, min(block_time) t from pe where slot in (select fs from pl) group by slot").df(); st = dict(zip(pt.slot, pt.t))
first["t"] = first.slot.map(st); first["hour"] = pd.to_datetime(first.t, utc=True).dt.floor("h")
rng = np.random.default_rng(20261208); nonfac = first[~first.trader.isin(fac)]; byhour = {h: g.pool.tolist() for h, g in nonfac.groupby("hour")}
null_pools = set()
for r in first[first.trader.isin(fac)].itertuples():
    c = byhour.get(r.hour, []); k = min(3, len(c))
    if k: null_pools |= set(rng.choice(c, k, replace=False).tolist())
P(f"time-matched null: {len(null_pools):,} distinct non-factory T22 pools drawn from the same UTC hours (<= 3 per factory pool)")
def metrics(pool_set, label):
    f = fol[fol.pool.isin(pool_set) & (fol.dir != "unk")]
    sell_share = float((f.dir == "sell").mean()) if len(f) else np.nan
    g = f.groupby(["pool", "trader"]); rows = []
    for (p, w), d in g:
        b = d[d.dir == "buy"]; s = d[d.dir == "sell"]
        if len(b) and len(s):
            fb = b.bt.min(); ls = s.bt.max()
            if ls >= fb: rows.append((p, w, (ls - fb).total_seconds()))
    h = pd.DataFrame(rows, columns=["pool", "wallet", "hold_s"]); return sell_share, h, len(f)
resn = metrics(null_pools, "null")
P(f"\nnull: follower events {resn[2]:,}; sell share {resn[0]:.3f}; wallet-pools with buy then sell {len(resn[1]):,}; hold time median {resn[1].hold_s.median():.0f} s (p10 {resn[1].hold_s.quantile(.1):.0f}, p90 {resn[1].hold_s.quantile(.9):.0f})")
out = []
for lab, ps in [("ALL 7 factories", set(first[first.trader.isin(fac)].pool))] + [(f"factory {f[:8]}", set(first[first.trader == f].pool)) for f in fac]:
    ss, h, n = metrics(ps, lab)
    if len(h) >= 20 and len(resn[1]) >= 20:
        ks = ks_2samp(h.hold_s, resn[1].hold_s); cd = L.cliffs_delta(h.hold_s.values[:20000], resn[1].hold_s.values[:20000]); kd, kp = ks.statistic, ks.pvalue
    else: kd = kp = cd = np.nan
    wash = (h.hold_s.median() < 60) and (ss < .10) and (kp < .01)
    out.append(dict(group=lab, pools=len(ps), follower_events=n, sell_share=ss, buy_then_sell_wallet_pools=len(h), median_hold_s=h.hold_s.median(), p90_hold_s=h.hold_s.quantile(.9) if len(h) else np.nan, ks_D=kd, ks_p=kp, cliffs_delta=cd, wash_like=bool(wash)))
R = pd.DataFrame(out); P("\n" + R.round(4).to_string(index=False)); R.to_csv(f"{PROJ}/out/todo/t8_pool_followers.csv", index=False)
a = R.iloc[0]; P(f"\nDECISION (ALL 7 factories vs the time-matched null): median hold {a.median_hold_s:.0f} s (< 60 s?), sell share {a.sell_share:.3f} (< 10%?), KS p {a.ks_p:.3g} (< 0.01?) -> " + ("WASH-LIKE by the declared rule" if a.wash_like else "NOT wash-like by the declared rule"))
P(f"null reference: sell share {resn[0]:.3f}, median hold {resn[1].hold_s.median():.0f} s"); LOG.close()
