#!/usr/bin/env python3
"""t125_attribution.py -- T1 (client attribution), T2 (buy-side bundles), T5 (exact-amount fingerprints) exactly as in PREREG A5 / A5.1.
Window: SEP clean window 2026-09-08 12:10 -> 09-12 15:04 UTC; trade files at every second position (<= 4 files); txmeta joined by signature.  Output out/todo/t125_attribution.txt"""
import sys, glob, time, hashlib
sys.path.insert(0, ".")
import numpy as np, pandas as pd, duckdb
PROJ = "."
ROOT = glob.glob(f"{PROJ}/hf_cache/datasets--Slinky21--Pumpfun_v2_dataset/snapshots/*/p01_2026-08_to_2026-11")[0]
TXM = sorted(glob.glob(f"{PROJ}/hf_cache/hub/datasets--Slinky21--Pumpfun_v2_dataset/snapshots/*/p01_2026-08_to_2026-11/2026-09_d01-12/txmeta/*.parquet"))
LOG = open(f"{PROJ}/out/todo/t125_attribution.txt", "w")
def P(*a):
    s = " ".join(str(x) for x in a); print(s, flush=True); LOG.write(s + "\n"); LOG.flush()
con = duckdb.connect(); con.execute("SET TimeZone='UTC'; SET memory_limit='5GB'; SET threads=4; SET temp_directory='./duckdb_tmp'; SET preserve_insertion_order=false")
W0, W1 = "2026-09-08 12:10:00+00", "2026-09-12 15:04:00+00"
tf = sorted(glob.glob(f"{ROOT}/2026-09_d01-12/trade/*.parquet"))
tf = [f for f in tf if f.split("_")[-1][:8] in ("20260909", "20260910", "20260911", "20260912")]; tf = tf[::2][:4]
P(f"# t125_attribution {time.strftime('%Y-%m-%d %H:%M:%S UTC', time.gmtime())}; trade files {[f.split('_')[-1] for f in tf]}; txmeta files {len(TXM)}")
con.execute(f"""CREATE TABLE tr AS SELECT * FROM (SELECT signature, mint, trade_user u, ix_name, sol_amount + fee + coalesce(creator_fee, 0) total, is_buy, block_time bt, row_number() OVER (PARTITION BY payload_hash ORDER BY block_time) rn
    FROM read_parquet({tf!r}) WHERE block_time >= TIMESTAMPTZ '{W0}' AND block_time <= TIMESTAMPTZ '{W1}') WHERE rn = 1""")
tmin, tmax = con.execute("SELECT min(bt), max(bt) FROM tr").fetchone(); P(f"trade rows (deduped by payload_hash) {con.execute('SELECT count(*) FROM tr').fetchone()[0]:,}; {tmin} -> {tmax}")
con.execute(f"""CREATE TABLE m AS SELECT signature, any_value(ix_iix_programs) progs, any_value(ordered_unique_parent_program_discriminants_hash) tmpl, any_value(ix_count) ixc, any_value(num_signers) nsig
    FROM read_parquet({TXM!r}) WHERE block_time >= TIMESTAMPTZ '{tmin}' - INTERVAL 5 MINUTE AND block_time <= TIMESTAMPTZ '{tmax}' + INTERVAL 5 MINUTE GROUP BY signature""")
# =========================== T1
P("\n" + "=" * 100 + "\nT1  client attribution (Rule A named programs; Rule B template key trained on even signatures, tested on odd)\n" + "=" * 100)
CL = {"FLASHX8DrLbgeR8FcfNV1F5krxYcYMUdBkrP1EPBtxB9": "FLASHX8", "6Vo3245eszAb5wuqEMw8mGdbfRUdKbHhDHP5LcaGuTAB": "6Vo3245e", "term9YPb9mzAsABaqN71A4xdbxHmpBNZavpBiQKZzN3": "term9YPb", "GMgnVFR8Jb39LoXsEVzb3DvBy3ywCmdmJquHUy1Lrkqb": "GMGN", "JUP6LkbZbjS1jKKwapdHNy74zcZ3tLUZoi5QNyVTaV4": "Jupiter"}
cases = " + ".join(f"(m.progs LIKE '%{a}%')::INT" for a in CL); first = " ".join(f"WHEN m.progs LIKE '%{a}%' THEN '{n}'" for a, n in CL.items())
con.execute(f"""CREATE TABLE sg AS SELECT s.signature, m.tmpl, m.ixc, m.nsig, ({cases}) nnamed, CASE WHEN ({cases}) = 0 THEN NULL WHEN ({cases}) > 1 THEN 'multi' ELSE CASE {first} END END la,
    (hash(s.signature) % 2 = 0) is_train FROM (SELECT DISTINCT signature FROM tr) s JOIN m USING (signature)""")
tot_sig = con.execute("SELECT count(DISTINCT signature) FROM tr").fetchone()[0]; n_sg = con.execute("SELECT count(*) FROM sg").fetchone()[0]
P(f"distinct trade signatures {tot_sig:,}; with a txmeta row {n_sg:,} ({n_sg / tot_sig:.2%})")
cov_a = con.execute("SELECT avg((la IS NOT NULL)::INT) FROM sg").fetchone()[0]; P(f"Rule A coverage (>= 1 named client program): {cov_a:.2%}; label shares: " + ", ".join(f"{k} {v:.2%}" for k, v in con.execute("SELECT la, count(*) / sum(count(*)) OVER () FROM sg WHERE la IS NOT NULL GROUP BY 1 ORDER BY 2 DESC").fetchall()))
con.execute("""CREATE TABLE keymap AS SELECT tmpl, ixc, nsig, la_major, n_lab, share FROM (SELECT tmpl, ixc, nsig, la la_major, count(*) n_lab, count(*) * 1.0 / sum(count(*)) OVER (PARTITION BY tmpl, ixc, nsig) share, row_number() OVER (PARTITION BY tmpl, ixc, nsig ORDER BY count(*) DESC) rk
    FROM sg WHERE is_train AND la IS NOT NULL GROUP BY tmpl, ixc, nsig, la) WHERE rk = 1""")
con.execute("""CREATE TABLE keytot AS SELECT tmpl, ixc, nsig, count(*) n_train_lab FROM sg WHERE is_train AND la IS NOT NULL GROUP BY 1, 2, 3""")
con.execute("""CREATE TABLE keyrule AS SELECT k.tmpl, k.ixc, k.nsig, k.la_major lb FROM keymap k JOIN keytot t USING (tmpl, ixc, nsig) WHERE t.n_train_lab >= 30 AND k.n_lab * 1.0 / t.n_train_lab >= 0.8""")
P(f"Rule B keys with a label (train n >= 30, majority >= 0.8): {con.execute('SELECT count(*) FROM keyrule').fetchone()[0]:,}")
con.execute("""CREATE TABLE te AS SELECT sg.*, r.lb FROM sg LEFT JOIN keyrule r ON sg.tmpl IS NOT DISTINCT FROM r.tmpl AND sg.ixc IS NOT DISTINCT FROM r.ixc AND sg.nsig IS NOT DISTINCT FROM r.nsig WHERE NOT is_train""")
r = con.execute("""SELECT count(*) n, avg((la IS NOT NULL)::INT) covA, avg((lb IS NOT NULL)::INT) covB, avg((la IS NOT NULL OR lb IS NOT NULL)::INT) covAB,
   count(*) FILTER (WHERE la IS NOT NULL AND lb IS NOT NULL) both_lab, avg((la = lb)::INT) FILTER (WHERE la IS NOT NULL AND lb IS NOT NULL) agree FROM te""").fetchone()
P(f"TEST half n {r[0]:,}: coverage A {r[1]:.2%}, B {r[2]:.2%}, A-or-B {r[3]:.2%}; jointly labelled {r[4]:,}; agreement on jointly labelled {r[5]:.2%}")
P("agreement by A label (jointly labelled):"); P(con.execute("SELECT la, count(*) n, avg((la = lb)::INT) agree FROM te WHERE la IS NOT NULL AND lb IS NOT NULL GROUP BY 1 ORDER BY 2 DESC").df().round(4).to_string(index=False))
feas = r[3] >= .80 and r[5] >= .90; P(f"DECISION T1: FEASIBLE iff coverage(A or B) >= 80% AND agreement >= 90% -> coverage {r[3]:.2%}, agreement {r[5]:.2%} -> {'FEASIBLE' if feas else 'NOT FEASIBLE by the declared rule'}.  (Caveat: B is trained on A's labels; agreement shows template purity, not correctness.)")
# =========================== T2 / T5
P("\n" + "=" * 100 + "\nT2  buy-side bundles; T5 exact-amount fingerprints\n" + "=" * 100)
con.execute("""CREATE TABLE bsig AS SELECT signature FROM tr GROUP BY signature HAVING count(*) = 4 AND sum((ix_name = 'sell')::INT) = 4 AND count(DISTINCT u) >= 4""")
bw = con.execute("SELECT DISTINCT u, signature FROM tr WHERE signature IN (SELECT signature FROM bsig)").df()
nb = bw.signature.nunique(); P(f"four-seller bundle signatures {nb:,}; bundle wallets {bw.u.nunique():,}")
con.execute("CREATE TABLE bw AS SELECT DISTINCT u FROM tr WHERE signature IN (SELECT signature FROM bsig)")
tp = con.execute("SELECT m.tmpl, count(*) n FROM bsig JOIN m USING (signature) GROUP BY 1 ORDER BY 2 DESC LIMIT 5").df(); tp["share"] = tp.n / tp.n.sum() if len(tp) else 0
nbm = con.execute("SELECT count(*) FROM bsig JOIN m USING (signature)").fetchone()[0]; tp["share"] = tp.n / nbm
Tset = tp.tmpl.head(1 if tp.share.iloc[0] >= .5 else 3).tolist(); P(f"bundle templates (share of bundle signatures with txmeta): " + "; ".join(f"{t[:10] if t else None}={s:.2%}" for t, s in zip(tp.tmpl, tp.share)) + f"; T* = top {len(Tset)}")
con.execute("SELECT 1").fetchall()   # close the open result before register (first run crashed here: duckdb ResourceInUseException)
con.register("tstar", pd.DataFrame({"tmpl": Tset}))
con.execute("""CREATE TABLE bg AS SELECT signature, mint FROM tr GROUP BY 1, 2 HAVING count(*) >= 2 AND sum(is_buy::INT) = count(*) AND count(DISTINCT u) >= 2""")
con.execute("CREATE TABLE bgw AS SELECT DISTINCT t.u, (m.tmpl IN (SELECT tmpl FROM tstar)) same_t FROM tr t JOIN bg USING (signature, mint) LEFT JOIN m ON m.signature = t.signature")
con.execute("CREATE TABLE act AS SELECT u, count(*) ntr FROM tr GROUP BY 1")
con.execute("""CREATE TABLE wal AS SELECT a.u, a.ntr, (a.u IN (SELECT u FROM bw)) is_b, ntile(10) OVER (ORDER BY a.ntr) dec,
   coalesce((SELECT bool_or(same_t) FROM bgw WHERE bgw.u = a.u), false) in_same, (a.u IN (SELECT u FROM bgw)) in_any FROM act a""")
W = con.execute("SELECT * FROM wal").df(); P(f"wallets in the window {len(W):,}; buy-side multi-wallet groups {con.execute('SELECT count(*) FROM bg').fetchone()[0]:,}")
rng = np.random.default_rng(20261208)
def test(col, label):
    B = W[W.is_b]; C = W[~W.is_b]; ctrl_idx = []
    for dec, g in B.groupby("dec"):
        pool = C[C.dec == dec]; k = min(len(pool), 5 * len(g)); ctrl_idx += rng.choice(pool.index.values, k, replace=False).tolist()
    Cm = W.loc[ctrl_idx]
    def orr(b, c):
        a, bb = b[col].sum() + .5, (~b[col]).sum() + .5; cc, dd = c[col].sum() + .5, (~c[col]).sum() + .5; return a * dd / (bb * cc)
    o = orr(B, Cm); bs = []
    for _ in range(1000):
        bi = B.sample(len(B), replace=True, random_state=int(rng.integers(1e9))); ci = Cm.sample(len(Cm), replace=True, random_state=int(rng.integers(1e9))); bs.append(orr(bi, ci))
    lo, hi = np.percentile(bs, [2.5, 97.5]); P(f"  {label}: bundle wallets {len(B):,}: {B[col].mean():.3%} appear; matched controls {len(Cm):,}: {Cm[col].mean():.3%}; OR {o:.2f} (bootstrap 95% CI {lo:.2f}-{hi:.2f})"); return o, lo, hi
o, lo, hi = test("in_same", "same-template multi-wallet BUY groups (T*)"); test("in_any", "any multi-wallet BUY group (template-free)")
P(f"DECISION T2: supports 'one terminal's multi-wallet product' iff OR > 2 and CI excludes 1 -> OR {o:.2f}, CI {lo:.2f}-{hi:.2f} -> {'SUPPORTED' if (o > 2 and lo > 1) else 'NOT SUPPORTED by the declared rule'}")
# ---- T5
con.execute("CREATE TABLE bt AS SELECT u, total FROM tr WHERE ix_name LIKE 'buy%' AND total > 0")
con.execute("CREATE TABLE uni AS SELECT u FROM bt GROUP BY u HAVING count(*) >= 3")
con.execute("CREATE TABLE rare AS SELECT total, count(DISTINCT u) nw FROM bt WHERE u IN (SELECT u FROM uni) GROUP BY total HAVING count(DISTINCT u) BETWEEN 2 AND 20")
P(f"\nT5: wallet universe (>= 3 buys) {con.execute('SELECT count(*) FROM uni').fetchone()[0]:,}; rare exact totals (2..20 wallets) {con.execute('SELECT count(*) FROM rare').fetchone()[0]:,}")
con.execute("CREATE TABLE rw AS SELECT DISTINCT b.u, b.total, r.nw FROM bt b JOIN rare r USING (total) WHERE b.u IN (SELECT u FROM uni)")
pr = con.execute("""SELECT a.u u1, b.u u2, sum(1.0 / ln(1 + a.nw)) w FROM rw a JOIN rw b ON a.total = b.total AND a.u < b.u GROUP BY 1, 2""").df()
P(f"wallet pairs sharing >= 1 rare exact amount {len(pr):,}; total weight {pr.w.sum():,.1f}")
gid = bw.drop_duplicates("u").set_index("u"); bsg = bw.groupby("signature").u.apply(list)
grp = {}
for i, ws in enumerate(bsg):
    for w_ in ws: grp.setdefault(w_, i)
uni = con.execute("SELECT u FROM uni").df().u.values; inuni = [w_ for w_ in grp if w_ in set(uni)]
sizes = pd.Series({w_: grp[w_] for w_ in inuni}).value_counts()
def share_of(gmap):
    g1 = pr.u1.map(gmap); g2 = pr.u2.map(gmap); same = g1.notna() & (g1 == g2); return float(pr.w[same].sum() / pr.w.sum())
obs = share_of(grp)
null = []
for _ in range(2000):
    pick = rng.permutation(uni); gm = {}; pos = 0
    for gi, sz in sizes.items():
        for w_ in pick[pos:pos + sz]: gm[w_] = gi
        pos += sz
    null.append(share_of(gm))
null = np.array(null); p = (1 + (null >= obs).sum()) / 2001
P(f"bundle groups with >= 1 universe wallet: {len(sizes):,} (wallets {len(inuni):,}); observed idf-weighted share of rare-amount pair weight on bundle-mate pairs {obs:.6f}; null mean {null.mean():.6f}, max {null.max():.6f}; p = {p:.5f}")
P(f"DECISION T5: supported iff p < 0.01 -> " + ("SUPPORTED" if p < .01 else "NOT SUPPORTED by the declared rule") + f"; observed pair-count on bundle-mates {int(((pr.u1.map(grp).notna()) & (pr.u1.map(grp) == pr.u2.map(grp))).sum())}")
LOG.close()
