#!/usr/bin/env python3
"""
val14_fingerprints.py -- stayed / drifted check of the infrastructure / entity-fingerprint ideas:
  #7  metadata-hosting fingerprints (create.uri host)                       windows SEP, AUG, OCT (create table is local for all)
  #4  instruction-hash fingerprinting (txmeta.ix_iix_hash)                  SEP, OCT only (AUG txmeta not downloaded -> n/a)
  #5  tip-routing topology (txmeta.tip_wallet)                              SEP, OCT only
  #8 / #6  signer-keyed exact mint-set groups (txmeta.first_signer + buys)  SEP, OCT only
  #17 block-builder fingerprinting: FIRST READ ONLY (never run before, so there is no logged number to drift from; the dataset has no validator / builder identity, only tip_provider (int code) and tip_wallet).
Logged originals (research_done.txt, 2026-09_d01-12):
  #7  1 create file (43,699 mints): ipfs.io 18,317 tokens / 7,514 creators (41.9%); metadata.j7tracker.io 14,502 / 2,667 (33.2%); meta.uxento.io 3,615 / 502; low-diversity hosts metadata.pumper.ink 209/1, cdn-nj.qeqeqzxzx.xyz 114/1,
      metadata.levitatingbananatree.xyz 135/2 = candidate single-operator infra; pumpdev.io 77/76 = shared tool.
  #4  31.9M txmeta rows, 6.0M distinct hashes; p50 / p90 n_distinct_signers per hash = 1.0, p99 = 2.0; rotating-wallet table (>= 10 signers, >= 100 tx, >= 3 tx/signer, 20 rows) 'independently clean'; the platform-infra signer
      Gygj9QQb is excluded; read: shared bot template / SDK across many disposable single-use wallets, not one operator rotating wallets.
  #5  after excluding 52 known relay tip accounts and 62 fanout>=100 wallets the candidate table collapsed to 1 row with n_tx = 3: NULL (no usable rotating-wallet signal from tip routing).
  #8/#6  62,720,300 signer pairs share >= 2 mints; clean tail of 175 exact mint-set pairs / 227 wallets (idea #6), 99.96% of those wallets' trades self-paid; same-slot timing > 95% for the top Jaccard=1.0 pairs.
Rules (val_common2): shares +-5 pp; levels +-25%; rare-event counts x0.5..x2 (per day where windows differ); persistence rules stated per row.  Windows: val_common WINDOWS (SEP 4.9 d reference).  READ-ONLY.
Output: out/validation/val14_fingerprints.txt / .csv
"""
import sys; sys.path.insert(0, "./validation_diag")
import val_common2 as V2; V = V2.V
import pandas as pd, numpy as np, os
t = V.Tee("val14_fingerprints"); con = V.connect("8GB", 8)
M = {}; extra = []
def put(k, lab, v): M.setdefault(k, {})[lab] = v
def txf(lab, t0, t1):
    keep = []
    for f in V.TXMETA[lab]:
        r = con.execute(f"SELECT min(block_time), max(block_time) FROM read_parquet('{f}')").fetchone()
        if r[0] is not None and r[1] >= pd.Timestamp(t0) and r[0] <= pd.Timestamp(t1): keep.append(f)
    return keep
HOSTRE = "^[a-zA-Z]+://([^/:?#]+)"
HOSTS = {}
# ======================= #7 (all three windows)
for lab in V.LABELS:
    W0, W1 = V.WINDOWS[lab]; CE = V.cohort_end(lab); crf = V.win_files(con, "create", lab, W0, CE)
    h = con.execute(f"""SELECT host, count(*) n, count(DISTINCT creator) nc FROM (SELECT mint, any_value(creator) creator, lower(regexp_extract(any_value(uri), '{HOSTRE}', 1)) host FROM read_parquet({crf!r})
        WHERE block_time BETWEEN TIMESTAMPTZ '{W0}' AND TIMESTAMPTZ '{CE}' GROUP BY mint) WHERE host IS NOT NULL AND host <> '' GROUP BY host ORDER BY n DESC""").df()
    days = (pd.Timestamp(CE) - pd.Timestamp(W0)) / pd.Timedelta(days=1); tot = int(h.n.sum()); HOSTS[lab] = h.set_index("host")
    put("7 share of tokens hosted on ipfs.io", lab, float(h[h.host == "ipfs.io"].n.sum() / tot))
    put("7 share of tokens hosted on metadata.j7tracker.io", lab, float(h[h.host == "metadata.j7tracker.io"].n.sum() / tot)); put("7 share of tokens hosted on meta.uxento.io", lab, float(h[h.host == "meta.uxento.io"].n.sum() / tot))
    put("7 share of tokens on the top-5 hosts", lab, float(h.n.head(5).sum() / tot))
    cand = h[(h.n >= 100) & (h.nc <= 3)]; put("7 single-operator candidate hosts (>= 100 tokens, <= 3 creators) per day", lab, len(cand) / days); put("7 share of tokens on candidate single-operator hosts", lab, float(cand.n.sum() / tot))
    extra.append(f"{lab} #7: tokens {tot:,}; hosts {len(h):,}; top-8: " + "; ".join(f"{r.host} {r.n}/{r.nc}" for r in h.head(8).itertuples()) + f"; candidates {len(cand)}")
NAMED = ["metadata.pumper.ink", "cdn-nj.qeqeqzxzx.xyz", "metadata.levitatingbananatree.xyz"]
for lab in V.LABELS:
    put("7 the 3 logged single-operator hosts (pumper.ink, qeqeqzxzx.xyz, levitatingbananatree.xyz) still active with >= 20 tokens (share of the 3)", lab, float(np.mean([(x in HOSTS[lab].index) and HOSTS[lab].loc[x, "n"] >= 20 for x in NAMED])))
    extra.append(f"{lab} #7 logged hosts: " + "; ".join(f"{x} {int(HOSTS[lab].loc[x, 'n']) if x in HOSTS[lab].index else 0}/{int(HOSTS[lab].loc[x, 'nc']) if x in HOSTS[lab].index else 0}" for x in NAMED + ["pumpdev.io"]))
cs = {lab: set(HOSTS[lab][(HOSTS[lab].n >= 100) & (HOSTS[lab].nc <= 3)].index) for lab in V.LABELS}
for lab in ("AUG", "OCT"):
    inter = cs["SEP"] & cs[lab]; put("7 SEP candidate single-operator hosts that are again candidates in the window (share of SEP candidates)", lab, len(inter) / max(len(cs["SEP"]), 1)); put("7 SEP candidate hosts that appear at all with >= 20 tokens (share)", lab, float(np.mean([h_ in HOSTS[lab].index and HOSTS[lab].loc[h_, "n"] >= 20 for h_ in cs["SEP"]])) if cs["SEP"] else float("nan"))
    top = list(HOSTS["SEP"].index[:25]); a = pd.Series([HOSTS["SEP"].loc[x, "n"] for x in top]).rank(); b = pd.Series([HOSTS[lab].n.get(x, 0) for x in top]).rank(); put("7 Spearman of token counts across SEP's top-25 hosts (SEP vs window)", lab, float(a.corr(b)))
put("7 SEP candidate single-operator hosts that are again candidates in the window (share of SEP candidates)", "SEP", 1.0); put("7 SEP candidate hosts that appear at all with >= 20 tokens (share)", "SEP", 1.0); put("7 Spearman of token counts across SEP's top-25 hosts (SEP vs window)", "SEP", 1.0)
extra.append(f"SEP candidate hosts ({len(cs['SEP'])}): " + ", ".join(sorted(cs["SEP"])[:15]) + f"; AUG {len(cs['AUG'])}; OCT {len(cs['OCT'])}")

# ======================= txmeta ideas (SEP, OCT)
for lab in ("SEP", "OCT"):
    W0, W1 = V.WINDOWS[lab]; CE = V.cohort_end(lab); days = (pd.Timestamp(W1) - pd.Timestamp(W0)) / pd.Timedelta(days=1)
    tmf = txf(lab, W0, W1); trf = V.win_files(con, "trade", lab); crf = V.win_files(con, "create", lab, W0, CE); grf = V.win_files(con, "graduate", lab)
    t.p(f"\n=== {lab}: txmeta files {len(tmf)}, trade {len(trf)}, create {len(crf)}, graduate {len(grf)}")
    for tb in ("tmh", "jb", "ms"): con.execute(f"DROP TABLE IF EXISTS {tb}")
    con.execute(f"""CREATE TABLE tmh AS SELECT sig, s, h, tw, tp FROM (SELECT signature sig, first_signer s, ix_iix_hash h, tip_wallet tw, tip_provider tp, row_number() OVER (PARTITION BY payload_hash ORDER BY block_time) rn
        FROM read_parquet({tmf!r}) WHERE block_time BETWEEN TIMESTAMPTZ '{W0}' AND TIMESTAMPTZ '{W1}') WHERE rn = 1""")
    ntx = con.execute("SELECT count(*) FROM tmh").fetchall()[0][0]; extra.append(f"{lab} txmeta rows {ntx:,}")
    # ---- #4
    con.execute(f"DROP TABLE IF EXISTS hs_{lab}")
    con.execute(f"CREATE TABLE hs_{lab} AS SELECT h, count(*) n, count(DISTINCT s) ns FROM tmh WHERE h IS NOT NULL AND s IS NOT NULL AND s NOT LIKE 'Gygj9QQb%' GROUP BY h")
    r = con.execute(f"""SELECT count(*) nh, sum(n) tx, quantile_cont(ns, 0.5) p50, quantile_cont(ns, 0.9) p90, quantile_cont(ns, 0.99) p99,
        count(*) FILTER (WHERE ns >= 10 AND n >= 100 AND n / ns >= 3) n_rot, sum(n) FILTER (WHERE ns >= 10 AND n >= 100 AND n / ns >= 3) tx_rot,
        count(*) FILTER (WHERE ns <= 3 AND n >= 50) n_single, sum(n) FILTER (WHERE ns <= 3 AND n >= 50) tx_single FROM hs_{lab}""").fetchdf().iloc[0]
    put("4 distinct ix_iix_hash per transaction (diversity)", lab, float(r.nh / r.tx)); put("4 p99 of distinct signers per hash", lab, float(r.p99)); put("4 p90 of distinct signers per hash", lab, float(r.p90))
    put("4 rotating-template hashes (>= 10 signers, >= 100 tx, >= 3 tx/signer) per day", lab, float(r.n_rot / days)); put("4 share of txs under rotating-template hashes", lab, float(r.tx_rot / r.tx))
    put("4 single-operator candidate hashes (<= 3 signers, >= 50 tx) per day", lab, float(r.n_single / days)); put("4 share of txs under single-operator candidate hashes", lab, float(r.tx_single / r.tx))
    extra.append(f"{lab} #4: hashes {int(r.nh):,}; tx {int(r.tx):,}; ns p50 {r.p50:.1f} p90 {r.p90:.1f} p99 {r.p99:.1f}; rotating {int(r.n_rot)}; single-op {int(r.n_single)}")
    # ---- #5
    r = con.execute("""WITH w AS (SELECT tw, count(*) n, count(DISTINCT s) ns FROM tmh WHERE tw IS NOT NULL GROUP BY tw)
        SELECT (SELECT count(tw) FROM tmh) tipped, (SELECT count(*) FROM tmh) tot, count(*) nw, sum(n) tx, sum(n) FILTER (WHERE ns >= 100) tx_relay, count(*) FILTER (WHERE ns >= 100) n_relay,
        sum(n) FILTER (WHERE ns BETWEEN 2 AND 99) tx_mid, count(*) FILTER (WHERE ns BETWEEN 2 AND 99 AND n >= 50) n_mid50, sum(n) FILTER (WHERE ns = 1) tx_one, count(*) FILTER (WHERE ns = 1 AND n >= 50) n_one50 FROM w""").fetchdf().iloc[0]
    put("5 share of txs that carry a tip_wallet", lab, float(r.tipped / r.tot)); put("5 share of tipped txs routed through high-fanout (>= 100 signers) tip wallets", lab, float(r.tx_relay / r.tx))
    put("5 share of tipped txs through residual tip wallets (2-99 signers)", lab, float(r.tx_mid / r.tx)); put("5 residual tip wallets (2-99 signers, >= 50 tx) per day", lab, float(r.n_mid50 / days))
    put("5 single-signer tip wallets (1 signer, >= 50 tx) per day", lab, float(r.n_one50 / days)); extra.append(f"{lab} #5: tip wallets {int(r.nw):,}; relay-like {int(r.n_relay)}; residual(>=50tx) {int(r.n_mid50)}; single-signer(>=50tx) {int(r.n_one50)}")
    con.execute(f"DROP TABLE IF EXISTS tw_{lab}"); con.execute(f"CREATE TABLE tw_{lab} AS SELECT tw, count(*) n FROM tmh WHERE tw IS NOT NULL GROUP BY tw")
    # ---- #8 / #6  signer-keyed groups
    con.execute(f"""CREATE TABLE jb AS SELECT t.mint, x.s u, (t.trade_user = x.s) self FROM (SELECT mint, signature, trade_user FROM read_parquet({trf!r}) WHERE ix_name LIKE 'buy%' AND block_time BETWEEN TIMESTAMPTZ '{W0}' AND TIMESTAMPTZ '{W1}') t
        JOIN tmh x ON x.sig = t.signature""")
    sp = con.execute("SELECT avg(self::int), count(*) FROM jb").fetchall()[0]; put("8 share of buy rows signed by the trading wallet itself (first_signer = trade_user)", lab, float(sp[0]))
    con.execute(f"""CREATE TABLE ms AS SELECT mint, u FROM (SELECT mint, u, row_number() OVER (PARTITION BY mint ORDER BY md5(u)) r FROM (SELECT DISTINCT mint, u FROM jb)) WHERE r <= 300""")
    con.execute(f"DROP TABLE IF EXISTS sg_{lab}"); con.execute(f"DROP TABLE IF EXISTS sm_{lab}")
    con.execute(f"CREATE TABLE sm_{lab} AS SELECT * FROM ms")
    con.execute(f"""CREATE TABLE sg_{lab} AS SELECT u, n, h, count(*) OVER (PARTITION BY h) gsize FROM (SELECT u, count(*) n, md5(string_agg(mint, ',' ORDER BY mint)) h FROM ms GROUP BY u HAVING count(*) >= 30)""")
    g = con.execute(f"SELECT count(*) w30, count(DISTINCT h) FILTER (WHERE gsize >= 2) groups, count(*) FILTER (WHERE gsize >= 2) wig, count(*) FILTER (WHERE gsize = 2) / 2 pairs FROM sg_{lab}").fetchdf().iloc[0]
    put("8 signer-keyed exact mint-set groups (signers with >= 30 mints, identical sets) per day", lab, float(g.groups / days)); put("8 signers inside such groups per day", lab, float(g.wig / days))
    extra.append(f"{lab} #8: buy rows {int(sp[1]):,} joined; signers with >=30 mints {int(g.w30):,}; groups {int(g.groups)}; signers in groups {int(g.wig)}; exact pairs {int(g.pairs)}")
    ss = con.execute(f"SELECT avg(self::int) FROM jb WHERE u IN (SELECT u FROM sg_{lab} WHERE gsize >= 2)").fetchall()[0][0]; put("8 share of group members' buy rows signed by the wallet itself (first_signer = trade_user)", lab, float(ss) if ss is not None else float("nan"))
    # ---- #17 first read
    con.execute("DROP TABLE IF EXISTS L17")
    con.execute(f"""CREATE TABLE L17 AS WITH c AS (SELECT mint, any_value(signature) sig, min(block_time) bt, bool_or(is_mayhem_mode) may FROM read_parquet({crf!r}) WHERE block_time BETWEEN TIMESTAMPTZ '{W0}' AND TIMESTAMPTZ '{CE}' GROUP BY mint),
        g AS (SELECT mint, min(block_time) gt FROM read_parquet({grf!r}) GROUP BY mint)
        SELECT coalesce(x.tp, -1) tp, count(*) n, avg((g.gt IS NOT NULL AND g.gt <= c.bt + INTERVAL 6 HOUR)::int) grad6, avg(c.may::int) may FROM c LEFT JOIN tmh x ON x.sig = c.sig LEFT JOIN g ON g.mint = c.mint GROUP BY 1""")
    L = con.execute("SELECT * FROM L17 ORDER BY n DESC").df(); L["share"] = L.n / L.n.sum(); put17 = L; t.p(f"{lab} #17 launches by tip_provider code of the create tx (-1 = no txmeta row / untipped):"); t.df(L)
    extra.append(f"{lab} #17 provider table above"); M.setdefault("_L17", {})[lab] = L
    for tb in ("tmh", "jb", "ms"): con.execute(f"DROP TABLE IF EXISTS {tb}")

# ---- cross-window persistence (SEP -> OCT)
for nm, a, b in (("4 SEP top-50 rotating-template hashes that are again rotating-template hashes in OCT (share)", "hs_SEP", "hs_OCT"),):
    top = con.execute("SELECT h FROM hs_SEP WHERE ns >= 10 AND n >= 100 AND n / ns >= 3 ORDER BY n DESC LIMIT 50").df().h.tolist()
    if top:
        q = f"SELECT count(*) FILTER (WHERE ns >= 10 AND n >= 100 AND n / ns >= 3), count(*) FILTER (WHERE n >= 100), count(*) FROM hs_OCT WHERE h IN ({','.join(repr(x) for x in top)})"
        r = con.execute(q).fetchall()[0]; put(nm, "SEP", 1.0); put(nm, "OCT", r[0] / len(top)); put("4 SEP top-50 rotating-template hashes that appear in OCT with >= 100 tx (share)", "SEP", 1.0); put("4 SEP top-50 rotating-template hashes that appear in OCT with >= 100 tx (share)", "OCT", r[1] / len(top))
        extra.append(f"#4 persistence: SEP top rotating hashes {len(top)}; in OCT any rows {r[2]}; with >=100 tx {r[1]}; again rotating {r[0]}")
top = con.execute("SELECT tw FROM tw_SEP ORDER BY n DESC LIMIT 10").df().tw.tolist(); r = con.execute(f"SELECT count(*) FROM (SELECT tw FROM tw_OCT ORDER BY n DESC LIMIT 10) WHERE tw IN ({','.join(repr(x) for x in top)})").fetchall()[0][0]
put("5 overlap of the top-10 tip wallets by tx, SEP vs window (share)", "SEP", 1.0); put("5 overlap of the top-10 tip wallets by tx, SEP vs window (share)", "OCT", r / 10)
r = con.execute("""SELECT count(*) w_oct_active, count(*) FILTER (WHERE b.gsize >= 2) in_grp, count(*) FILTER (WHERE b.gsize >= 2 AND EXISTS (SELECT 1 FROM sg_SEP a2 JOIN sg_OCT b2 ON a2.u = b2.u WHERE a2.h = a.h AND b2.h = b.h AND a2.u <> a.u)) with_partner
    FROM sg_SEP a JOIN sg_OCT b USING (u) WHERE a.gsize >= 2""").fetchdf().iloc[0]; ng = con.execute("SELECT count(*) FROM sg_SEP WHERE gsize >= 2").fetchall()[0][0]
put("8 SEP signer-group members that are in an OCT signer group again with a SEP partner (share of SEP members)", "SEP", 1.0); put("8 SEP signer-group members that are in an OCT signer group again with a SEP partner (share of SEP members)", "OCT", float(r.with_partner / max(ng, 1)))
put("8 same, conditional on the signer still having >= 30 mints in OCT (val07's convention)", "SEP", 1.0); put("8 same, conditional on the signer still having >= 30 mints in OCT (val07's convention)", "OCT", float(r.with_partner / max(r.w_oct_active, 1)))
extra.append(f"#8 persistence: SEP group signers {ng}; also >=30-mint signers in OCT {int(r.w_oct_active)}; in an OCT group {int(r.in_grp)}; with a SEP partner again {int(r.with_partner)}")
v7 = pd.read_csv(f"{V.OUT}/val07_groups.csv"); extra.append("val07 (trade_user-keyed, same rules) groups per day: " + ", ".join(f"{r.window} {r.groups_per_day:.1f}" for r in v7.itertuples()))
# #17 stability
L = M.pop("_L17"); a = L["SEP"].set_index("tp"); b = L["OCT"].set_index("tp"); common = [p for p in a.index if p in b.index and a.loc[p, "n"] >= 300 and b.loc[p, "n"] >= 300]
sp17 = lambda col: float(a.loc[common, col].rank().corr(b.loc[common, col].rank())) if len(common) >= 4 else float("nan")
rows17 = [("17 providers with >= 300 launches in both windows", float(len(common)), "n"), ("17 Spearman of launch share by tip_provider code, SEP vs OCT", sp17("share"), "rho"), ("17 Spearman of 6-h graduation rate by tip_provider code, SEP vs OCT", sp17("grad6"), "rho"),
          ("17 Spearman of mayhem share by tip_provider code, SEP vs OCT", sp17("may"), "rho")]

t.p("\n=========== RESULTS (SEP = reference; #7 has AUG; the txmeta ideas have no AUG: txmeta not downloaded) ===========")
RULE = [("7 share of tokens hosted on ipfs.io", "share", "41.9%"), ("7 share of tokens hosted on metadata.j7tracker.io", "share", "33.2%"), ("7 share of tokens hosted on meta.uxento.io", "share", "8.3%"), ("7 share of tokens on the top-5", "share", None),
        ("7 single-operator candidate hosts", "level", "3 named (pumper.ink, qeqeqzxzx.xyz, levitatingbananatree.xyz)"), ("7 share of tokens on candidate", "ratio", None), ("7 the 3 logged", "persist", "pumper.ink 209/1, qeqeqzxzx.xyz 114/1, levitatingbananatree.xyz 135/2 (Aug 1-file sample)"), ("7 SEP candidate single-operator hosts that are again", "persist", None),
        ("7 SEP candidate hosts that appear", "persist", None), ("7 Spearman", "rho", None),
        ("4 distinct ix_iix_hash", "level", "18.8% (6.0M of 31.9M)"), ("4 p99", "level", "2.0"), ("4 p90", "level", "1.0"), ("4 rotating-template hashes", "level", "20-row table"), ("4 share of txs under rotating", "ratio", None),
        ("4 single-operator candidate hashes", "level", "20-row table"), ("4 share of txs under single", "ratio", None), ("4 SEP top-50 rotating-template hashes that are again", "persist", None), ("4 SEP top-50 rotating-template hashes that appear", "persist", None),
        ("5 share of txs that carry", "share", "NOTE: tip_wallet is non-null on 100% of rows, uninformative"), ("5 share of tipped txs routed through high", "share", None), ("5 share of tipped txs through residual", "null", "null (1 row, n_tx = 3 after exclusion): STAYED if residual share < 1%"),
        ("5 residual tip wallets", "ratio", "1 candidate (n_tx = 3)"), ("5 single-signer tip wallets", "ratio", None), ("5 overlap of the top-10", "persist", None),
        ("8 share of buy rows signed", "share", "(all buys; the logged 99.96% was for the 227 group wallets only)"), ("8 share of group members", "share", "99.96% (227 wallets)"), ("8 signer-keyed exact mint-set groups", "ratio", "175 pairs / 12 d (trade_user-keyed val07: 30 / day SEP)"), ("8 signers inside", "ratio", "227 wallets / 12 d"),
        ("8 SEP signer-group members", "persist", None), ("8 same, conditional", "persist", "val07 trade_user-keyed: 34-41% conditional")]
for k, vals in M.items():
    kind, orig = next((r[1], r[2]) for r in RULE if k.startswith(r[0]))
    V2.rec(t, k.split()[0], k[len(k.split()[0]) + 1:], vals, kind, orig, bound=(0.2 if (k.startswith("8 SEP") or k.startswith("8 same")) else (0.01 if k.startswith("5 share of tipped txs through residual") else None)))
for nm, v, kind in rows17:
    t.p(f"  [17] {nm[3:]}: {v:.3f}   (FIRST READ: no logged original, no stayed/drifted call)"); V2.ROWS.append({"idea": "17", "metric": nm[3:], "rule": "first read", "val_SEP": None, "val_AUG": None, "val_OCT": v, "verdict_AUG": "n/a", "verdict_OCT": "first read (no prior result)", "original_logged": "none: idea #17 was never run", "note": ""})
t.p("\nmore detail:"); [t.p("  " + e) for e in extra]
for idea in ("7", "4", "5", "8"): t.verdict(f"#{idea} (val14)", V2.overall(idea) + (" (SEP vs AUG and OCT)" if idea == "7" else " (SEP vs OCT only; AUG txmeta not downloaded)"), "see rows above")
t.verdict("#17 (val14)", "first read only", "no builder identity in the dataset; proxy = tip_provider code of the create tx; see provider tables and Spearman rows")
V2.save("val14_fingerprints"); t.close()
