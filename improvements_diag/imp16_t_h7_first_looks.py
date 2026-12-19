#!/usr/bin/env python3
"""
imp16_t_h7_first_looks.py -- first-look feasibility checks for improvements.md T1 (client attribution), T2 (multi-wallet buy signatures), T5 (exact-amount fingerprints), H7 (tip labelling lower bound).
These are PROPOSALS in the review, not claims: the question here is only whether the data can support them and whether a cheap first look shows structure.
Window: one 12 h trade file (trade_20260909T031149, 09-08 15:11 -> 09-09 03:11 UTC) joined to txmeta.
Output: out/improvements/imp16_t_h7_first_looks.txt
"""
import sys, os
sys.path.insert(0, "."); sys.path.insert(0, "./improvements_diag")
import numpy as np, pandas as pd
import imp_common as C

t = C.Tee("imp16_t_h7_first_looks")
con = C.connect(mem="3GB", threads=3); tm = C.txmeta_files()
f = [p for p in C.files("trade") if p.endswith("trade_20260909T031149.parquet")][0]
con.execute(f"""CREATE TABLE tr AS SELECT signature, mint, trade_user u, ix_name, CAST(sol_amount AS DOUBLE) sol, CAST(fee AS DOUBLE) fee, CAST(coalesce(creator_fee, 0) AS DOUBLE) cfee, virtual_sol_reserves vsr
    FROM read_parquet('{f}') WHERE ix_name LIKE 'buy%' OR ix_name = 'sell'""")
con.execute(f"""CREATE TABLE m AS SELECT signature, any_value(ix_iix_programs) progs, any_value(unique_programs) uprogs, min(coalesce(tip_amount, 0)) tip, min(num_signers) nsig, any_value(tip_provider) tprov FROM read_parquet({tm!r})
    WHERE block_time >= TIMESTAMPTZ '2026-09-08 15:00:00+00' AND block_time < TIMESTAMPTZ '2026-09-09 03:30:00+00' GROUP BY signature""")
n = con.execute("SELECT count(*), count(DISTINCT signature) FROM tr").fetchone(); t.p(f"trade rows {n[0]:,}; distinct signatures {n[1]:,}")

# ---------------- T1
t.p("=" * 100 + "\nT1. Client / front-end attribution from txmeta program lists\n" + "=" * 100)
CL = {"FLASHX8DrLbgeR8FcfNV1F5krxYcYMUdBkrP1EPBtxB9": "FLASHX8 (named in the log's tool census)", "6Vo3245eszAb5wuqEMw8mGdbfRUdKbHhDHP5LcaGuTAB": "6Vo3245e (Pump App per the log)", "term9YPb9mzAsABaqN71A4xdbxHmpBNZavpBiQKZzN3": "term9YPb",
      "GMgnVFR8Jb39LoXsEVzb3DvBy3ywCmdmJquHUy1Lrkqb": "GMGN router (per the log)", "JUP6LkbZbjS1jKKwapdHNy74zcZ3tLUZoi5QNyVTaV4": "Jupiter v6", "MAyhSmzXzV1pTf7LsNkrNwkWKTo4ougAJ1PPg47MD4e": "Mayhem program"}
sig = con.execute("SELECT DISTINCT signature FROM tr").fetchdf(); tot = con.execute("SELECT count(*) FROM (SELECT DISTINCT t.signature FROM tr t JOIN m USING (signature))").fetchone()[0]
rows = []; cond = []
for a, nm in CL.items():
    c = con.execute(f"SELECT count(DISTINCT t.signature) FROM tr t JOIN m USING (signature) WHERE m.progs LIKE '%{a}%'").fetchone()[0]; rows.append(dict(client=nm, tx=c, share=c / tot)); cond.append(f"m.progs LIKE '%{a}%'")
t.df(pd.DataFrame(rows))
u = con.execute(f"SELECT count(DISTINCT t.signature) FROM tr t JOIN m USING (signature) WHERE {' OR '.join(cond[:5])}").fetchone()[0]
t.p(f"transactions carrying at least one of the five named client/router programs: {u:,} of {tot:,} ({u / tot:.1%}); the rest need ALT authorities / compute-budget menus (not in txmeta columns) to attribute")
t.p(f"transactions with a txmeta row: {tot:,} of {n[1]:,} ({tot / n[1]:.1%})")

# ---------------- T2
t.p("\n" + "=" * 100 + "\nT2. Multi-wallet BUY signatures (buy-side bundles)\n" + "=" * 100)
g = con.execute("SELECT signature, mint, count(*) n, count(DISTINCT u) nu, sum((ix_name LIKE 'buy%')::int) nb, sum((ix_name = 'sell')::int) ns FROM tr GROUP BY 1, 2 HAVING count(*) >= 2").fetchdf()
ba = g[(g.nb == g.n) & (g.nu >= 2)]; sa = g[(g.ns == g.n) & (g.nu >= 2)]
t.p(f"multi-row (signature, mint) groups {len(g):,}; all-buy groups with >= 2 distinct wallets {len(ba):,} ({len(ba) / len(g):.1%}); all-sell multi-wallet groups {len(sa):,} ({len(sa) / len(g):.1%}); sizes of buy-side groups: " + str(ba.n.value_counts().head(5).to_dict()))
t.p(f"  => buy-side multi-wallet bundles exist ({len(ba):,} groups in 12 h) but are {len(ba) / max(len(sa), 1):.2f}x the sell-side count: T2 is feasible with the same census code.")

# ---------------- T5
t.p("\n" + "=" * 100 + "\nT5. Exact-amount fingerprints (preset spend sizes)\n" + "=" * 100)
b = con.execute("SELECT ix_name, sol + fee + cfee AS total, sol FROM tr WHERE ix_name LIKE 'buy%' AND sol > 0").fetchdf()
for ix, gg in b.groupby("ix_name"):
    tt = gg.total.round().astype("int64"); vc = tt.value_counts();
    t.p(f"  ix_name={ix!r}: buys {len(gg):,}; total-paid multiple of 1e6 lamports (0.001 SOL): {(tt % 1_000_000 == 0).mean():.3%} (a uniform continuum would give 0.0001%); multiple of 1e7: {(tt % 10_000_000 == 0).mean():.3%}; distinct totals {len(vc):,}")
    t.p(f"     top 8 totals (lamports -> share): " + "; ".join(f"{int(k):,} -> {v / len(gg):.2%}" for k, v in vc.head(8).items()))
ex = b[b.ix_name != "buy"]; ex_s = ex.total.round().astype("int64").value_counts(normalize=True)
t.p(f"  share of exact-in buys whose total equals one of the 10 most common totals: {ex_s.head(10).sum():.1%}; of exact-out ('buy') buys the same measure: {b[b.ix_name == 'buy'].total.round().astype('int64').value_counts(normalize=True).head(10).sum():.1%}")

# ---------------- H7
t.p("\n" + "=" * 100 + "\nH7. Tip labelling lower bound\n" + "=" * 100)
r = con.execute("SELECT avg((tip > 0)::int), avg((tprov IS NOT NULL)::int), count(*) FROM (SELECT DISTINCT t.signature, m.tip, m.tprov FROM tr t JOIN m USING (signature))").fetchone()
t.p(f"transactions with tip_amount > 0 (labelled by txmeta): {r[0]:.1%}; tip_provider present {r[1]:.1%} (n {r[2]:,}); the review reports a further 14.6-35% carrying an unlabelled 100,000-lamport-class transfer -- not detectable from these columns (needs instruction accounts)")
t.verdict("T1/T2/T5/H7", "SEE TABLES", "feasibility of client attribution, buy-side bundles, exact-amount fingerprints; labelled-tip share")
t.close()
