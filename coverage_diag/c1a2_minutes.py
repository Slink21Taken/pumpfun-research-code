#!/usr/bin/env python3
"""c1a2_minutes.py -- Round 5 step 1A-2 (exploratory refinement declared in extended_validation.txt section 12 before running): minute-level event-row share of txmeta signatures in EVENT-BEARING classes.
EVENT-BEARING := discriminants with >= 5,000 signatures and event-row share >= 0.5 in out/coverage/c1a_by_class.csv.  DROPOUT MINUTE := n >= 50 and k/n < 0.90; DROPOUT INTERVAL := >= 3 consecutive dropout minutes.
Output out/coverage/c1a2_minutes.txt, c1a2_minute_cache/, c1a2_dropout_intervals.csv, c1a2_minutes_all.csv.  Resources: nice, DuckDB 3 GB / 3 threads, one txmeta file at a time."""
import glob, os, time
import duckdb, pandas as pd
PROJ = "."; OUT = f"{PROJ}/out/coverage"; os.makedirs(f"{OUT}/c1a2_minute_cache", exist_ok=True)
ROOT1 = glob.glob(f"{PROJ}/hf_cache/datasets--Slinky21--Pumpfun_v2_dataset/snapshots/*/p01_2026-08_to_2026-11")[0]
ROOT2 = glob.glob(f"{PROJ}/hf_cache/hub/datasets--Slinky21--Pumpfun_v2_dataset/snapshots/*/p01_2026-08_to_2026-11")[0]
LOG = open(f"{OUT}/c1a2_minutes.txt", "a")
def P(*a):
    s = " ".join(str(x) for x in a); print(s, flush=True); LOG.write(s + "\n"); LOG.flush()
cls = pd.read_csv(f"{OUT}/c1a_by_class.csv"); EV = cls[(cls.n >= 5000) & (cls.share_with_event >= 0.5)].disc.tolist(); NON = cls[(cls.n >= 5000) & (cls.share_with_event < 0.5)]
P(f"# c1a2_minutes {time.strftime('%Y-%m-%d %H:%M:%S UTC', time.gmtime())}; event-bearing discriminants {len(EV)} (cover {cls[cls.disc.isin(EV)].n.sum():,} of {cls.n.sum():,} signatures); non-event discriminants with >= 5,000 signatures: {len(NON)}")
P("  non-event classes (share_with_event < 0.5, n >= 5,000):"); P(NON.head(12).to_string(index=False, float_format=lambda x: f"{x:.4f}"))
con = duckdb.connect(); con.execute(f"SET TimeZone='UTC'; SET memory_limit='3GB'; SET threads=3; SET preserve_insertion_order=false; SET temp_directory='{PROJ}/duckdb_tmp'")
con.register("evset", pd.DataFrame({"disc": EV})); con.execute("SELECT 1").fetchall()
res = []
for dd, root in (("2026-09_d01-12", ROOT2), ("2026-10_d01-12", ROOT1)):
    for f in sorted(glob.glob(f"{root}/{dd}/txmeta/*.parquet")):
        name = os.path.basename(f).replace(".parquet", ""); cp = f"{OUT}/c1a2_minute_cache/{name}.csv"; res.append(cp)
        if os.path.exists(cp): continue
        ev = {t: sorted(glob.glob(f"{ROOT1}/{dd}/{t}/*.parquet")) for t in ("trade", "create", "graduate")}
        tmin, tmax = con.execute(f"SELECT min(block_time), max(block_time) FROM read_parquet('{f}')").fetchone()
        rng = f"BETWEEN TIMESTAMPTZ '{tmin}' - INTERVAL 300 SECOND AND TIMESTAMPTZ '{tmax}' + INTERVAL 300 SECOND"
        con.execute("DROP TABLE IF EXISTS ev"); con.execute("DROP TABLE IF EXISTS tm")
        con.execute(f"""CREATE TABLE ev AS SELECT DISTINCT signature FROM (SELECT signature, block_time FROM read_parquet({ev['trade']!r}) WHERE block_time {rng}
            UNION ALL SELECT signature, block_time FROM read_parquet({ev['create']!r}) WHERE block_time {rng} UNION ALL SELECT signature, block_time FROM read_parquet({ev['graduate']!r}) WHERE block_time {rng})""")
        con.execute(f"CREATE TABLE tm AS SELECT signature, any_value(first_parent_program_discriminant) d, min(block_time) bt FROM read_parquet('{f}') GROUP BY signature")
        df = con.execute("""SELECT date_trunc('minute', bt) AS minute, count(*) AS n, sum((ev.signature IS NOT NULL)::INT) AS k
            FROM tm LEFT JOIN ev USING (signature) WHERE tm.d IN (SELECT disc FROM evset) GROUP BY 1""").df()
        df["dd"] = dd; df.to_csv(cp, index=False)
        P(f"  {name}: minutes {len(df)}, event-bearing signatures {df.n.sum():,}, with event row {100*df.k.sum()/df.n.sum():.3f}%")
m = pd.concat([pd.read_csv(c) for c in res], ignore_index=True); m["minute"] = pd.to_datetime(m["minute"], utc=True)
m = m.groupby(["minute", "dd"], as_index=False).agg(n=("n", "sum"), k=("k", "sum")).sort_values("minute").reset_index(drop=True); m["share"] = m.k / m.n; m.to_csv(f"{OUT}/c1a2_minutes_all.csv", index=False)
m["drop"] = (m.n >= 50) & (m.share < 0.90)
P(f"\nMINUTES with >= 1 event-bearing signature: {len(m):,}; with n >= 50: {(m.n >= 50).sum():,}; dropout minutes (n >= 50, share < 0.90): {int(m['drop'].sum()):,} ({100*m['drop'].sum()/(m.n >= 50).sum():.3f}% of minutes with n >= 50)")
tot_n, tot_k = m.n.sum(), m.k.sum(); out_n, out_k = m[~m['drop']].n.sum(), m[~m['drop']].k.sum(); in_n, in_k = m[m['drop']].n.sum(), m[m['drop']].k.sum()
P(f"ALL event-bearing signatures {tot_n:,}: with event row {100*tot_k/tot_n:.4f}%;  OUTSIDE dropout minutes {out_n:,}: {100*out_k/out_n:.4f}% (floor = failed transactions + true misses);  INSIDE dropout minutes {in_n:,}: {100*in_k/in_n:.2f}%")
P(f"  share of all event-bearing signatures lying in dropout minutes: {100*in_n/tot_n:.3f}%;  share of all 'no event row' signatures that lie in dropout minutes: {100*(in_n-in_k)/(tot_n-tot_k):.1f}%")
# intervals: >= 3 consecutive dropout minutes (consecutive = difference of exactly 60 s between kept minute rows; rows exist only when n>0)
d = m[m['drop']].copy(); d["gap"] = d.minute.diff().dt.total_seconds().fillna(9999) > 60; d["grp"] = d.gap.cumsum()
iv = d.groupby("grp").agg(start=("minute", "min"), end=("minute", "max"), minutes=("minute", "count"), n=("n", "sum"), k=("k", "sum")); iv["share"] = iv.k / iv.n; iv = iv[iv.minutes >= 3].sort_values("minutes", ascending=False)
iv.to_csv(f"{OUT}/c1a2_dropout_intervals.csv"); P(f"\nDROPOUT INTERVALS (>= 3 consecutive dropout minutes): {len(iv)}; total {int(iv.minutes.sum()):,} minutes = {iv.minutes.sum()/60:.1f} h; lost (no event row) signatures in them {int((iv.n-iv.k).sum()):,}")
P("  25 longest:"); P(iv.head(25).to_string(float_format=lambda x: f"{x:.3f}"))
m["day"] = m.minute.dt.date; pd_ = m.groupby("day").agg(minutes=("minute", "count"), drop_min=("drop", "sum"), n=("n", "sum"), k=("k", "sum")); pd_["share"] = pd_.k / pd_.n
P("\nPER DAY: dropout minutes and event-row share (event-bearing classes):"); P(pd_.to_string(float_format=lambda x: f"{x:.4f}"))
P(f"\nDAYS with >= 30 dropout minutes: {(pd_.drop_min >= 30).sum()} of {len(pd_)}")
LOG.close()
