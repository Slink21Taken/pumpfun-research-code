"""
pumpfun_easy_wins.py

Runs the "easy / cheap" tier of the pump.fun research backlog in one pass:
single-table or simple-join queries only — no clustering, no graph
traversal, no cross-launchpad joins, no dependency on another backlog
item's output. Each idea is its own function so you can run all of them
or cherry-pick one via --only.

IDEAS COVERED (backlog numbering from pumpfun_research_ideas.md):
  #7   Metadata-hosting fingerprinting      (create)
  #8   Signer-level cartel Jaccard          (txmeta + trade)
  #9   Priority-fee regime field            (txmeta, daily)
  #10  Slot-density vs trade-count          (trade)
  #11  tx_index vs fee calibration          (txmeta + trade)
  #13  Reserve-triple template detection    (create)
  #14  Creator-self-trade timing precision  (create + trade)
  #16  "Dead reserve" true-death timestamp  (trade)
  #19  Reserve round-trip / wash-volume     (trade, self-join)
  #23  Transfer-only wash activity          (transfer + trade)  [** see note **]

** #23 note: the schema report this script was originally built against
only showed create/graduate/swap/trade/txmeta folders. --inspect-transfer
confirmed the real location and schema:
    p01_2026-08_to_2026-11/2026-08_d13-24/other/transfer_*.parquet
(folder is `other/`, not `transfer/` — matched because files are found by
the path SEGMENT "transfer" appearing anywhere, which still catches these
via the filename). Confirmed columns: block_time, slot, tx_index,
signature, payload_hash, from_wallet, to_wallet, amount, token_address,
instruction_index, is_pump_style_mint, event_ts, ingested_at, source_topic.
Note there is NO `mint` column here — it's `token_address` — and
run_idea_23() aliases it to `mint` in-query to join against trade_events.

NOT INCLUDED (excluded per user's filter — third-party data, heavy
build, or hard dependency on another idea's output first):
  #1 (needs non-human wallet exclusion), #2/#3 (gated on #11's result),
  #4/#5 (real clustering infra), #6 (superset of #8), #12 (needs full
  --all-days creator-history state), #15/#18 (multi-table timing-window
  joins), #17 (needs external validator data), #20-22/#25-27 (graph /
  cross-launchpad / needs synthetic ground truth first), #24/#26/#27
  (multi-launchpad = third-party data by definition), #28-32 (paper
  framing, built on everything else converging).

USAGE
  pip install huggingface_hub pyarrow fsspec duckdb requests

  # Run everything, 1 representative file per event type (fast, default):
  python pumpfun_easy_wins.py

  # Run just a couple of ideas:
  python pumpfun_easy_wins.py --only 11,13,19

  # Widen to more files per event type (slower — swap/trade/txmeta are
  # tens of millions of rows PER FILE, so go carefully):
  python pumpfun_easy_wins.py --files-per-type 3

  # Sanity-check the transfer schema before trusting idea #23:
  python pumpfun_easy_wins.py --inspect-transfer
"""

import argparse
import json
import sys
from collections import defaultdict

import pandas as pd

try:
    import duckdb
    from huggingface_hub import HfFileSystem, hf_hub_url
    import pyarrow.parquet as pq
except ImportError as e:
    print(f"Missing dependency: {e}")
    print("Run: pip install huggingface_hub pyarrow fsspec duckdb requests")
    sys.exit(1)


REPO = "Slinky21/Pumpfun_v2_dataset"
EVENT_TYPES = ["create", "graduate", "swap", "trade", "txmeta"]

# Folder containing `transfer` per the user — used only by run_idea_23 /
# --inspect-transfer. Confirmed-added-later, so it isn't in EVENT_TYPES
# above (those were grouped against the full repo listing, which predates
# this folder in the schema report this script was written against).
TRANSFER_PARTITION_HINT = "p01_2026-08_to_2026-11/2026-08_d13-24/other/"


# --------------------------------------------------------------------------
# File discovery / HF access
# --------------------------------------------------------------------------

def list_parquet_files(prefix_filter: str | None = None) -> list[str]:
    """List every parquet file in the repo, optionally filtered to a path prefix."""
    fs = HfFileSystem()
    all_files = fs.glob(f"datasets/{REPO}/**/*.parquet")
    if prefix_filter:
        all_files = [f for f in all_files if prefix_filter in f]
    return all_files


def group_by_event_type(files: list[str]) -> dict[str, list[str]]:
    """
    Groups by matching a path SEGMENT exactly (e.g. '.../trade/trade_*.parquet'
    -> segment 'trade'). Confirmed via --inspect-transfer that transfer files
    do NOT follow this pattern: they live under an 'other/' segment
    (p01_.../2026-08_d13-24/other/transfer_20260815T033655.parquet), so an
    exact-segment match on 'transfer' finds nothing. Falls back to matching
    the FILENAME prefix for 'transfer' specifically so the reported count
    here actually matches what main()'s separate substring-filter ends up
    using for transfer_urls — previously these two diverged (this function
    reported 0 while the urls-used were built via a different, working
    filter), which was silently confusing, not a 'found nothing so it's
    fine' case.
    """
    groups: dict[str, list[str]] = defaultdict(list)
    for f in files:
        parts = f.split("/")
        matched = False
        for et in EVENT_TYPES:
            if et in parts:
                groups[et].append(f)
                matched = True
                break
        if not matched and parts[-1].startswith("transfer"):
            groups["transfer"].append(f)
    return groups


def pick_files(groups: dict[str, list[str]], event_type: str, n: int) -> list[str]:
    candidates = sorted(groups.get(event_type, []))
    if not candidates:
        print(f"  [WARN] no '{event_type}' files found at all.")
        return []
    return candidates[:n]


def hf_path_to_resolve_url(hf_path: str) -> str:
    """hf_path looks like 'datasets/<repo>/<rest>' — strip the 'datasets/<repo>/' prefix."""
    prefix = f"datasets/{REPO}/"
    rel = hf_path[len(prefix):] if hf_path.startswith(prefix) else hf_path
    return hf_hub_url(repo_id=REPO, filename=rel, repo_type="dataset")


def make_duckdb_conn() -> "duckdb.DuckDBPyConnection":
    """
    DuckDB can read parquet straight off http(s) URLs via httpfs. HF's
    resolve URLs are plain https redirects (no special auth needed for
    this public dataset), so httpfs works directly — no need to route
    through HfFileSystem/fsspec for the actual query, only for listing
    files (HfFileSystem gives us the clean repo-relative paths; plain
    httpfs can't glob the HF tree API itself).
    """
    con = duckdb.connect(database=":memory:")
    con.execute("INSTALL httpfs; LOAD httpfs;")
    return con


def urls_for(groups: dict[str, list[str]], event_type: str, n: int) -> list[str]:
    files = pick_files(groups, event_type, n)
    return [hf_path_to_resolve_url(f) for f in files]


def parquet_scan_list_sql(urls: list[str]) -> str:
    """DuckDB read_parquet() accepts a list of paths/URLs directly."""
    quoted = ", ".join(f"'{u}'" for u in urls)
    return f"read_parquet([{quoted}])"


# --------------------------------------------------------------------------
# Idea #7 — Metadata-hosting fingerprinting
# --------------------------------------------------------------------------

def run_idea_7(con, create_urls: list[str]):
    print("\n" + "=" * 70)
    print("#7 — Metadata-hosting fingerprinting (create_events.uri domain)")
    print("=" * 70)
    sql = f"""
        WITH parsed AS (
            SELECT
                mint,
                creator,
                uri,
                -- crude host extraction: strip scheme, take up to first '/'
                regexp_extract(uri, '^[a-zA-Z]+://([^/]+)', 1) AS host
            FROM {parquet_scan_list_sql(create_urls)}
            WHERE uri IS NOT NULL AND uri != ''
        )
        SELECT
            host,
            COUNT(*) AS n_tokens,
            COUNT(DISTINCT creator) AS n_distinct_creators
        FROM parsed
        WHERE host IS NOT NULL AND host != ''
        GROUP BY host
        HAVING COUNT(*) >= 3
        ORDER BY n_tokens DESC
        LIMIT 25
    """
    df = con.execute(sql).df()
    print(df.to_string(index=False))
    print(
        "\nInterpretation: hosts with high n_tokens but LOW n_distinct_creators "
        "are candidate shared-infra fingerprints (many tokens, few unique "
        "wallets funneling through the same metadata host). Hosts where "
        "n_tokens ~= n_distinct_creators are probably just popular generic "
        "services (e.g. ipfs.io) and not a useful signal on their own."
    )
    return df


# --------------------------------------------------------------------------
# Idea #8 — Signer-level cartel Jaccard
# --------------------------------------------------------------------------
# --------------------------------------------------------------------------
# Idea #8 diagnostic — signers-per-mint distribution (run BEFORE #8 proper
# to decide whether --max-signers-per-mint is actually costing you signal)
# --------------------------------------------------------------------------

def run_idea_8_diagnose_signers(con, txmeta_urls: list[str], trade_urls: list[str], current_cap: int = 50):
    """
    Cheap precursor to run_idea_8: builds trade_signer (same join as #8)
    and reports the FULL distribution of distinct-signers-per-mint, so you
    can tell whether --max-signers-per-mint is excluding a negligible tail
    or a substantial chunk of mints before committing to a full #8 run.
    No self-join, no pairing — just the join + one GROUP BY, so this is
    cheap relative to #8 itself.
    """
    print("\n" + "=" * 70)
    print(f"#8 diagnostic — signers-per-mint distribution (current cap: {current_cap})")
    print("=" * 70)
    sql = f"""
        WITH trade_signer AS (
            SELECT DISTINCT t.mint, tm.first_signer
            FROM {parquet_scan_list_sql(trade_urls)} t
            JOIN {parquet_scan_list_sql(txmeta_urls)} tm
              ON t.signature = tm.signature
            WHERE tm.first_signer IS NOT NULL
        ),
        mint_signer_counts AS (
            SELECT mint, COUNT(DISTINCT first_signer) AS n_signers
            FROM trade_signer
            GROUP BY mint
        )
        SELECT
            COUNT(*) AS n_mints_total,
            SUM(CASE WHEN n_signers > {current_cap} THEN 1 ELSE 0 END) AS n_mints_excluded_at_current_cap,
            ROUND(100.0 * SUM(CASE WHEN n_signers > {current_cap} THEN 1 ELSE 0 END) / COUNT(*), 2) AS pct_mints_excluded,
            MIN(n_signers) AS min_signers,
            median(n_signers) AS median_signers,
            quantile_cont(n_signers, 0.90) AS p90_signers,
            quantile_cont(n_signers, 0.99) AS p99_signers,
            MAX(n_signers) AS max_signers
        FROM mint_signer_counts
    """
    dist = con.execute(sql).df()
    print("Overall distribution:")
    print(dist.to_string(index=False))

    # Histogram of exclusion impact at a few candidate cap values, so you
    # can see where the curve bends before picking a new --max-signers-per-mint.
    candidate_caps = sorted(set([current_cap, 25, 50, 100, 150, 200, 300, 500]))
    bucket_sql = f"""
        WITH trade_signer AS (
            SELECT DISTINCT t.mint, tm.first_signer
            FROM {parquet_scan_list_sql(trade_urls)} t
            JOIN {parquet_scan_list_sql(txmeta_urls)} tm
              ON t.signature = tm.signature
            WHERE tm.first_signer IS NOT NULL
        ),
        mint_signer_counts AS (
            SELECT mint, COUNT(DISTINCT first_signer) AS n_signers
            FROM trade_signer
            GROUP BY mint
        )
        SELECT
            {", ".join(
                f"SUM(CASE WHEN n_signers > {c} THEN 1 ELSE 0 END) AS excluded_at_{c}"
                for c in candidate_caps
            )},
            COUNT(*) AS n_mints_total
        FROM mint_signer_counts
    """
    buckets = con.execute(bucket_sql).df()
    print(f"\nMints excluded at various candidate caps (out of {int(buckets['n_mints_total'].iloc[0]):,} total mints):")
    for c in candidate_caps:
        n_excl = int(buckets[f"excluded_at_{c}"].iloc[0])
        n_total = int(buckets["n_mints_total"].iloc[0])
        pct = round(100.0 * n_excl / n_total, 2) if n_total else 0.0
        marker = "  <-- current" if c == current_cap else ""
        print(f"  cap={c:>4}: {n_excl:>7,} mints excluded ({pct:>5.2f}%){marker}")

    print(
        "\nInterpretation: if pct_mints_excluded at the current cap is small "
        "(low single digits), the cap is barely binding and raising it won't "
        "meaningfully change #8's results — the blowup risk isn't worth it. "
        "If it's substantial, look at where the per-cap table above flattens "
        "out (diminishing returns point) to pick a new --max-signers-per-mint "
        "that recovers most of the excluded mints without reintroducing "
        "O(n^2) blowup risk from the remaining long tail (p99_signers / "
        "max_signers above tell you how heavy that tail actually is)."
    )
    return dist


def run_idea_8(
    con,
    txmeta_urls: list[str],
    trade_urls: list[str],
    top_n_pairs: int = 25,
    max_signers_per_mint: int = 500,
    max_filtered_rows: int = 2_000_000,
    mint_batch_size: int = 500,
):
    print("\n" + "=" * 70)
    print("#8 — Signer-level cartel Jaccard (first_signer, not trade_user)")
    print("=" * 70)
    # PREVIOUS VERSION OOMED on an 8GB box: it built signer_mints (one LIST
    # column per signer) then did `JOIN b ON a.first_signer < b.first_signer`
    # — DuckDB can't hash-join an inequality predicate, so that's a true
    # cross join. With tens of thousands of distinct signers in a single
    # trade/txmeta file, that's low-billions of pair comparisons, each
    # running list_intersect/list_distinct, fully materialized before the
    # WHERE filter ever discards a row.
    #
    # First fix (kept): explode signer->mint into flat rows, then self-join
    # ON SHARED MINT (an equality predicate DuckDB CAN hash-join). Two
    # signers only ever produce a joined row if they actually traded the
    # same mint, so cost scales with (signers-per-mint)^2 summed per mint
    # — not (total-signers)^2. max_signers_per_mint caps the worst case
    # (e.g. SOL-wrapper-style mints with huge signer counts) by excluding
    # mints with more than that many distinct signers from the pairing step
    # entirely — those are almost certainly not cartel signal anyway (too
    # popular to mean anything), just O(n^2) landmines.
    #
    # STILL OOMED after that fix, because capping any SINGLE mint's signer
    # count doesn't cap the SUM over all mints that clear the cap. With
    # tens of thousands of distinct mints in a trade/txmeta file (each up
    # to 500 signers), the one-shot self-join across the whole `filtered`
    # table still has to materialize and group billions of pair rows
    # before `HAVING COUNT(DISTINCT a.mint) >= 2` can discard anything —
    # DuckDB has to see every pair to know which ones qualify.
    #
    # Three further fixes applied below (none of them loosen
    # max_signers_per_mint, and none change what's computed — same
    # Jaccard definition, same filters, same output columns):
    #
    #   1. GLOBAL ROW BUDGET: after building `filtered`, check its total
    #      row count against max_filtered_rows before attempting any
    #      pairing. This catches the case the per-mint cap can't: lots of
    #      mints each individually under the cap, summing to something
    #      unworkable. If the budget is exceeded, we fail fast with a
    #      clear message instead of letting the OS kill the process.
    #
    #   2. MINT-BY-MINT BATCHED PAIRING, NOT ONE GLOBAL SELF-JOIN: instead
    #      of asking DuckDB to self-join `filtered` against itself in one
    #      shot (which forces it to hold the full cross-mint pair set in
    #      memory at once), we iterate over mints in batches
    #      (mint_batch_size at a time) and run the self-join against only
    #      that batch's rows each time, accumulating partial per-pair
    #      shared-mint counts into a running total in Python. Peak memory
    #      is now bounded by one batch's worst case, not the sum across
    #      every mint in the file. This is mathematically identical to the
    #      one-shot query — COUNT(DISTINCT a.mint) over all mints equals
    #      the sum of per-batch mint-presence indicators — just computed
    #      incrementally instead of all at once.
    #
    #   3. CANDIDATE PAIRS FIRST, FULL AGGREGATION SECOND: within each
    #      batch, we don't carry the >=2-shared-mint filter as a `HAVING`
    #      applied only at the very end of one big GROUP BY. Because
    #      pairing is now batched, each batch's GROUP BY is already much
    #      smaller, and batch results are merged with a running dict keyed
    #      by (signer_a, signer_b) — so a pair's accumulated count only
    #      ever needs O(1) space per pair seen so far, not O(all pairs
    #      across all mints) held simultaneously in one DuckDB
    #      aggregation. The final >=2 filter is applied once, after
    #      merging, over the much smaller set of pairs that actually
    #      recurred across batches.
    sql_filtered = f"""
        WITH trade_signer AS (
            SELECT DISTINCT t.mint, tm.first_signer
            FROM {parquet_scan_list_sql(trade_urls)} t
            JOIN {parquet_scan_list_sql(txmeta_urls)} tm
              ON t.signature = tm.signature
            WHERE tm.first_signer IS NOT NULL
        ),
        signer_n_mints AS (
            SELECT first_signer, COUNT(DISTINCT mint) AS n_mints
            FROM trade_signer
            GROUP BY first_signer
            HAVING COUNT(DISTINCT mint) BETWEEN 2 AND 200  -- drop 1-off and mega-bot noise
        ),
        mint_signer_counts AS (
            SELECT mint, COUNT(DISTINCT first_signer) AS n_signers_this_mint
            FROM trade_signer
            GROUP BY mint
            HAVING COUNT(DISTINCT first_signer) <= {max_signers_per_mint}
        )
        SELECT ts.mint, ts.first_signer
        FROM trade_signer ts
        JOIN signer_n_mints sm ON ts.first_signer = sm.first_signer
        JOIN mint_signer_counts mc ON ts.mint = mc.mint
    """
    # Materialize `filtered` once as a DuckDB table so repeated batched
    # queries against it (below) don't re-run the trade/txmeta join and
    # dedup from scratch each time — that join is the expensive part
    # (tens of millions of rows per file), and we only want to pay for it
    # once regardless of how many mint batches follow.
    con.execute("DROP TABLE IF EXISTS _idea8_filtered")
    con.execute(f"CREATE TEMP TABLE _idea8_filtered AS {sql_filtered}")

    n_filtered_rows = con.execute("SELECT COUNT(*) FROM _idea8_filtered").fetchone()[0]
    print(
        f"  (mint, signer) rows after per-mint/per-signer caps: {n_filtered_rows:,} "
        f"(budget: {max_filtered_rows:,})"
    )
    if n_filtered_rows > max_filtered_rows:
        print(
            f"\n  ABORTING #8: {n_filtered_rows:,} filtered rows exceeds "
            f"--max-filtered-rows ({max_filtered_rows:,}). Capping any single "
            "mint's signer count (--max-signers-per-mint) doesn't bound the "
            "SUM across all mints — this file simply has too many "
            "qualifying (mint, signer) pairs for the pairing step to be "
            "safe at this budget. Options: raise --max-filtered-rows if you "
            "have the memory headroom, narrow --files-per-type, or lower "
            "--max-signers-per-mint (reduces the per-mint cap, which also "
            "reduces this total)."
        )
        con.execute("DROP TABLE IF EXISTS _idea8_filtered")
        return None

    distinct_mints = con.execute(
        "SELECT DISTINCT mint FROM _idea8_filtered ORDER BY mint"
    ).df()["mint"].tolist()
    n_mints = len(distinct_mints)
    n_batches = (n_mints + mint_batch_size - 1) // mint_batch_size if n_mints else 0
    print(
        f"  pairing {n_mints:,} distinct mints in {n_batches} batch(es) of "
        f"up to {mint_batch_size} mints each (bounds peak memory to one "
        "batch's worst case, not the sum across all mints)"
    )

    # Running shared-mint-count accumulator across batches — now a DuckDB
    # table instead of a Python dict. The dict version OOMs because it
    # holds one (signer_a, signer_b)->int Python entry PER PAIR SEEN IN
    # ANY BATCH, unbounded, in RAM, for the whole run — e.g. 21M+ tuple-
    # keyed dict entries by batch 161/238, each costing ~150-250 bytes of
    # Python object overhead, well before the final >=2 filter ever gets
    # to discard anything. DuckDB can aggregate the same data out-of-core
    # (spilling to disk under memory pressure) instead of forcing it all
    # into live Python objects at once.
    con.execute("DROP TABLE IF EXISTS _idea8_pair_batches")
    con.execute("""
        CREATE TEMP TABLE _idea8_pair_batches (
            signer_a VARCHAR, signer_b VARCHAR, n_shared_in_batch BIGINT
        )
    """)

    for batch_idx in range(n_batches):
        batch_mints = distinct_mints[
            batch_idx * mint_batch_size: (batch_idx + 1) * mint_batch_size
        ]
        quoted_mints = ", ".join(f"'{m}'" for m in batch_mints)
        batch_sql = f"""
            INSERT INTO _idea8_pair_batches
            SELECT
                a.first_signer AS signer_a,
                b.first_signer AS signer_b,
                COUNT(DISTINCT a.mint) AS n_shared_in_batch
            FROM _idea8_filtered a
            JOIN _idea8_filtered b
              ON a.mint = b.mint
             AND a.first_signer < b.first_signer
            WHERE a.mint IN ({quoted_mints})
            GROUP BY a.first_signer, b.first_signer
        """
        con.execute(batch_sql)
        if n_batches > 1 and (batch_idx + 1) % max(1, n_batches // 10) == 0:
            n_rows_so_far = con.execute(
                "SELECT COUNT(*) FROM _idea8_pair_batches"
            ).fetchone()[0]
            print(f"    ...batch {batch_idx + 1}/{n_batches} done, {n_rows_so_far:,} batch-pair rows written so far")

    # Merge across batches and apply the >=2-shared-mint filter in one
    # DuckDB aggregation (out-of-core if needed) instead of a live Python
    # dict. Same two-sided pair key as before (signer_a < signer_b is
    # already enforced by the join predicate per batch, so a given pair
    # is always written in the same orientation across batches).
    con.execute("DROP TABLE IF EXISTS _idea8_qualifying")
    con.execute("""
        CREATE TEMP TABLE _idea8_qualifying AS
        SELECT signer_a, signer_b, SUM(n_shared_in_batch) AS n_shared
        FROM _idea8_pair_batches
        GROUP BY signer_a, signer_b
        HAVING SUM(n_shared_in_batch) >= 2
    """)
    con.execute("DROP TABLE IF EXISTS _idea8_pair_batches")

    n_qualifying = con.execute("SELECT COUNT(*) FROM _idea8_qualifying").fetchone()[0]
    n_pairs_seen = n_qualifying  # exact "pairs seen" pre-filter count no longer cheaply available; report qualifying count only
    print(f"  {n_qualifying:,} signer pairs share >= 2 mints")

    if n_qualifying == 0:
        print("\n  No qualifying pairs — nothing further to report for #8.")
        con.execute("DROP TABLE IF EXISTS _idea8_filtered")
        con.execute("DROP TABLE IF EXISTS _idea8_qualifying")
        return pd.DataFrame(columns=[
            "signer_a", "signer_b", "n_shared", "a_total_mints",
            "b_total_mints", "n_union", "jaccard",
        ])

    totals_sql = f"""
        WITH signer_n_mints AS (
            SELECT first_signer, COUNT(DISTINCT mint) AS n_mints
            FROM _idea8_filtered
            GROUP BY first_signer
        )
        SELECT
            p.signer_a, p.signer_b, p.n_shared,
            na.n_mints AS a_total_mints,
            nb.n_mints AS b_total_mints,
            (na.n_mints + nb.n_mints - p.n_shared) AS n_union,
            ROUND(p.n_shared * 1.0 / (na.n_mints + nb.n_mints - p.n_shared), 3) AS jaccard
        FROM _idea8_qualifying p
        JOIN signer_n_mints na ON p.signer_a = na.first_signer
        JOIN signer_n_mints nb ON p.signer_b = nb.first_signer
        ORDER BY jaccard DESC, n_shared DESC
        LIMIT {top_n_pairs}
    """
    df = con.execute(totals_sql).df()
    con.execute("DROP TABLE IF EXISTS _idea8_filtered")
    con.execute("DROP TABLE IF EXISTS _idea8_qualifying")
    print(df.to_string(index=False))
    print(
        "\nWARNING: no non-human wallet exclusion applied (backlog flags this "
        "as a precondition for wallet-level features, and NON_HUMAN_WALLET_"
        "ADDRESSES was empty-by-design in the main pipeline as of the "
        "backlog's writing). Signer-level keying may be less exposed to this "
        "than wallet-level, but treat high-Jaccard pairs here as candidates "
        "to manually check, not confirmed cartels, until that exclusion list "
        f"is built.\nNote: mints with more than {max_signers_per_mint} "
        "distinct signers were excluded from pairing entirely (cost-control "
        "cap, not a correctness choice) — lower --max-signers-per-mint "
        "if this still runs heavy, or raise it if you have headroom and "
        "want those mints included. Pairing itself is now batched by mint "
        f"(--mint-batch-size {mint_batch_size}) with a global row budget "
        f"(--max-filtered-rows {max_filtered_rows}) so one file's total "
        "(mint, signer) volume can't exhaust memory even when every "
        "individual mint stays under the per-mint cap."
    )

    if df is not None and len(df) > 0:
        run_idea_8_timing_check(con, trade_urls, txmeta_urls, df)

    return df


def run_idea_8_timing_check(con, trade_urls: list[str], txmeta_urls: list[str], pairs_df, top_n_check: int = 10):
    """
    Follow-up to run_idea_8: jaccard=1.0 (identical mint sets) is a strong
    signal, but it's ambiguous between two readings:
      (a) same operator running two wallets through shared infra, or
      (b) `first_signer` degeneracy — e.g. a relayer/router/multisig program
          address landing in first_signer instead of the actual trading
          wallet, making two UNRELATED traders look identical just because
          they both routed through the same infra artifact.
    This checks trade TIMING for the top pairs: for each shared mint, how
    close in slot are signer A's trades to signer B's nearest trade on the
    same mint? Tight slot proximity across many mints = plausibly the same
    operator alternating or coordinating between two wallets. Loose/random
    proximity = the mint-set match is probably not behaviorally meaningful
    on its own (still worth checking against #4/#5 — instruction/tip
    fingerprinting — before concluding anything either way).
    """
    print("\n" + "-" * 70)
    print(f"#8 follow-up — trade-timing check for top {top_n_check} jaccard=1.0 pairs")
    print("-" * 70)
    check_pairs = pairs_df.head(top_n_check)
    # One query per pair (top_n_check is small, default 10 — this is cheap
    # relative to the main #8 query since it only touches trades belonging
    # to two specific signers, not the full signer population).
    results = []
    for row in check_pairs.itertuples():
        # Cap trades-per-signer-per-mint considered, in case either signer
        # wash-trades one mint heavily (the a-JOIN-b below is otherwise
        # O(trades_on_mint_a * trades_on_mint_b) per mint, per pair).
        pair_sql = f"""
            WITH raw_signer_trades AS (
                SELECT t.mint, t.slot, t.tx_index, tm.first_signer
                FROM {parquet_scan_list_sql(trade_urls)} t
                JOIN {parquet_scan_list_sql(txmeta_urls)} tm ON t.signature = tm.signature
                WHERE tm.first_signer IN ('{row.signer_a}', '{row.signer_b}')
            ),
            signer_trades AS (
                SELECT mint, slot, tx_index, first_signer
                FROM (
                    SELECT *, ROW_NUMBER() OVER (
                        PARTITION BY mint, first_signer ORDER BY slot, tx_index
                    ) AS rn_cap
                    FROM raw_signer_trades
                )
                WHERE rn_cap <= 200  -- defensive cap, not expected to bind for these pairs
            ),
            a AS (SELECT mint, slot, tx_index FROM signer_trades WHERE first_signer = '{row.signer_a}'),
            b AS (SELECT mint, slot, tx_index FROM signer_trades WHERE first_signer = '{row.signer_b}'),
            nearest AS (
                SELECT
                    a.mint, a.slot AS a_slot, b.slot AS b_slot,
                    ABS(a.slot - b.slot) AS slot_gap,
                    ROW_NUMBER() OVER (PARTITION BY a.mint, a.slot, a.tx_index ORDER BY ABS(a.slot - b.slot)) AS rn
                FROM a JOIN b ON a.mint = b.mint
            )
            SELECT
                median(slot_gap) AS median_slot_gap,
                quantile_cont(slot_gap, 0.90) AS p90_slot_gap,
                COUNT(*) AS n_comparisons,
                SUM(CASE WHEN slot_gap = 0 THEN 1 ELSE 0 END) * 1.0 / COUNT(*) AS pct_same_slot
            FROM nearest
            WHERE rn = 1
        """
        try:
            r = con.execute(pair_sql).df()
            results.append({
                "signer_a": row.signer_a,
                "signer_b": row.signer_b,
                "n_shared_mints": row.n_shared,
                "median_slot_gap": r["median_slot_gap"].iloc[0],
                "p90_slot_gap": r["p90_slot_gap"].iloc[0],
                "pct_same_slot": round(r["pct_same_slot"].iloc[0], 3) if r["pct_same_slot"].iloc[0] is not None else None,
            })
        except Exception as e:
            results.append({
                "signer_a": row.signer_a, "signer_b": row.signer_b,
                "n_shared_mints": row.n_shared, "median_slot_gap": None,
                "p90_slot_gap": None, "pct_same_slot": None, "error": str(e),
            })

    out = pd.DataFrame(results)
    print(out.to_string(index=False))
    print(
        "\nInterpretation: median_slot_gap near 0 and high pct_same_slot "
        "(trades landing in the literal same slot, i.e. same block) is a "
        "much stronger same-operator signal than the mint-set match alone "
        "— two independent signers coincidentally trading the exact same "
        "mint set is already unlikely, but doing so in the SAME SLOT "
        "repeatedly is close to needing the same bot/script driving both. "
        "A large median_slot_gap despite jaccard=1.0 is the pattern to be "
        "suspicious of — it would suggest first_signer isn't cleanly "
        "identifying a trading entity (e.g. a shared relayer/router address "
        "landing in first_signer for otherwise-unrelated traders) rather "
        "than confirming a real cartel."
    )
    return out


# --------------------------------------------------------------------------
# Idea #9 — Priority-fee regime field (single-file version)
# --------------------------------------------------------------------------

def run_idea_9(con, txmeta_urls: list[str]):
    print("\n" + "=" * 70)
    print("#9 — Priority-fee regime signal (per-file, not yet multi-day)")
    print("=" * 70)
    print(
        "NOTE: this is the CHEAP single-file version — a computed field, not "
        "the full diagnose_new_corpus.py multi-day regime-break scan "
        "(which this script doesn't have). Run this across --files-per-type "
        "N files and eyeball the trend manually; a real jump-detector needs "
        "the full scan infrastructure the backlog describes separately."
    )
    sql = f"""
        SELECT
            date_trunc('hour', block_time) AS hour_bucket,
            COUNT(*) AS n_tx,
            median(compute_unit_price) AS median_cu_price,
            median(priority_fee) AS median_priority_fee,
            quantile_cont(priority_fee, 0.90) AS p90_priority_fee
        FROM {parquet_scan_list_sql(txmeta_urls)}
        GROUP BY hour_bucket
        ORDER BY hour_bucket
    """
    df = con.execute(sql).df()
    print(df.to_string(index=False))
    print(
        "\nInterpretation: look for a hour-over-hour jump in median_cu_price "
        "or p90_priority_fee that ISN'T mirrored by a jump in n_tx — that "
        "pattern (fees up, volume flat) is more likely network congestion "
        "than organic demand, and is a candidate confound for any fee-based "
        "feature elsewhere in the backlog (ideas #2, #3)."
    )
    return df


# --------------------------------------------------------------------------
# Idea #10 — Slot-density vs raw trade count
# --------------------------------------------------------------------------

def run_idea_10(con, trade_urls: list[str], early_n_trades: int = 50):
    print("\n" + "=" * 70)
    print(f"#10 — Slot-density vs trade count (first {early_n_trades} trades/token)")
    print("=" * 70)
    sql = f"""
        WITH ranked AS (
            SELECT
                mint, slot,
                ROW_NUMBER() OVER (PARTITION BY mint ORDER BY block_time, slot, tx_index) AS rn
            FROM {parquet_scan_list_sql(trade_urls)}
        ),
        early AS (
            SELECT mint, slot FROM ranked WHERE rn <= {early_n_trades}
        )
        SELECT
            mint,
            COUNT(*) AS n_trades,
            COUNT(DISTINCT slot) AS n_distinct_slots,
            ROUND(COUNT(DISTINCT slot) * 1.0 / COUNT(*), 3) AS slot_density_ratio
        FROM early
        GROUP BY mint
        HAVING COUNT(*) >= 10
        ORDER BY slot_density_ratio ASC
        LIMIT 30
    """
    df = con.execute(sql).df()
    print(df.to_string(index=False))
    print(
        "\nInterpretation: slot_density_ratio near 1.0 = each trade basically "
        "got its own slot (organic-looking pacing). Ratio well below 1.0 = "
        "many trades are bunching into the same slots (bundled/bot-driven "
        "co-occurrence) even though raw trade COUNT looks the same as a "
        "spread-out token. This is the slot-level check against old-corpus "
        "finding #1 that the backlog describes."
    )
    return df


# --------------------------------------------------------------------------
# Idea #11 — tx_index vs fee calibration (PRIORITY: run this first)
# --------------------------------------------------------------------------

def run_idea_11(con, trade_urls: list[str], txmeta_urls: list[str]):
    print("\n" + "=" * 70)
    print("#11 — tx_index vs compute_unit_price calibration (RUN THIS FIRST)")
    print("=" * 70)
    sql = f"""
        WITH joined AS (
            SELECT
                t.mint, t.slot, t.tx_index,
                tm.compute_unit_price
            FROM {parquet_scan_list_sql(trade_urls)} t
            JOIN {parquet_scan_list_sql(txmeta_urls)} tm
              ON t.signature = tm.signature
            WHERE tm.compute_unit_price IS NOT NULL AND t.tx_index IS NOT NULL
        )
        SELECT
            corr(tx_index, compute_unit_price) AS pearson_corr_tx_index_vs_fee,
            corr(-tx_index, compute_unit_price) AS pearson_corr_rank_vs_fee_flipped,
            COUNT(*) AS n_rows
        FROM joined
    """
    df = con.execute(sql).df()
    print(df.to_string(index=False))
    print(
        "\nInterpretation: strongly negative corr(tx_index, compute_unit_price) "
        "means higher fee -> lower tx_index (earlier position) -> real "
        "priority auction, fee buys position. Correlation near 0 means fee "
        "doesn't predict within-slot ordering here, and ideas #2/#3 (which "
        "build fee-based urgency signals on top of this assumption) are on "
        "weaker ground than they look — de-prioritize those until this is "
        "resolved one way or the other."
    )
    return df


# --------------------------------------------------------------------------
# Idea #13 — Reserve-triple template detection
# --------------------------------------------------------------------------

def run_idea_13(con, create_urls: list[str]):
    print("\n" + "=" * 70)
    print("#13 — Cross-mint reserve-triple template detection")
    print("=" * 70)
    sql = f"""
        SELECT
            real_token_reserves, virtual_sol_reserves, virtual_token_reserves,
            COUNT(*) AS n_tokens,
            ROUND(100.0 * COUNT(*) / SUM(COUNT(*)) OVER (), 2) AS pct_of_all
        FROM {parquet_scan_list_sql(create_urls)}
        GROUP BY real_token_reserves, virtual_sol_reserves, virtual_token_reserves
        ORDER BY n_tokens DESC
        LIMIT 20
    """
    df = con.execute(sql).df()
    print(df.to_string(index=False))
    print(
        "\nInterpretation: if one triple dominates (high pct_of_all), that's "
        "the platform-default launch curve. Tokens on a DIFFERENT triple are "
        "candidates for a non-standard launch mode / manual curve tuning / "
        "a minting tool that bypasses the default — worth a follow-up join "
        "back to `is_mayhem_mode` and `creator` to see if those tokens cluster."
    )
    return df


# --------------------------------------------------------------------------
# Idea #14 — Creator-self-trade timing precision
# --------------------------------------------------------------------------

def run_idea_14(con, create_urls: list[str], trade_urls: list[str], n_examples: int = 10):
    print("\n" + "=" * 70)
    print("#14 — Creator-self-trade timing precision (slots elapsed)")
    print("=" * 70)
    # PREVIOUS VERSION BUG: `ORDER BY slots_elapsed ASC LIMIT 30` is
    # structurally guaranteed to return only the smallest values in the
    # entire dataset — it cannot show the real distribution no matter how
    # mixed creator behavior actually is. Every run showed slots_elapsed=0
    # for all 30 rows, which looked suspiciously clean but was a query
    # artifact (sampling the floor of the distribution), not evidence that
    # "every creator is a bot." Fixed: compute full-distribution stats
    # first (this is what actually answers the question), then show a
    # SPREAD of example rows (min/median/p90/max slice) instead of just
    # the bottom slice, so the examples match what the distribution says.
    base_cte = f"""
        WITH first_self_trade AS (
            SELECT
                t.mint,
                t.creator,
                MIN(t.slot) AS first_self_trade_slot
            FROM {parquet_scan_list_sql(trade_urls)} t
            WHERE t.trade_user = t.creator
            GROUP BY t.mint, t.creator
        ),
        joined AS (
            SELECT
                c.mint, c.creator, c.slot AS create_slot,
                f.first_self_trade_slot,
                (f.first_self_trade_slot - c.slot) AS slots_elapsed
            FROM {parquet_scan_list_sql(create_urls)} c
            JOIN first_self_trade f
              ON c.mint = f.mint AND c.creator = f.creator
        )
    """
    dist_sql = base_cte + """
        SELECT
            COUNT(*) AS n_creator_self_trades,
            SUM(CASE WHEN slots_elapsed = 0 THEN 1 ELSE 0 END) AS n_zero_slot,
            ROUND(SUM(CASE WHEN slots_elapsed = 0 THEN 1 ELSE 0 END) * 100.0 / COUNT(*), 1) AS pct_zero_slot,
            MIN(slots_elapsed) AS min_slots,
            median(slots_elapsed) AS median_slots,
            quantile_cont(slots_elapsed, 0.90) AS p90_slots,
            MAX(slots_elapsed) AS max_slots
        FROM joined
    """
    dist = con.execute(dist_sql).df()
    print("Distribution (full dataset, not just the extremes):")
    print(dist.to_string(index=False))

    n_total = int(dist["n_creator_self_trades"].iloc[0])
    examples = pd.DataFrame()
    if n_total > 0:
        # Stratified sample: a few rows from each rough percentile band,
        # using NTILE so the printed examples actually represent the
        # spread rather than all landing at one extreme.
        sample_sql = base_cte + f"""
        , banded AS (
            SELECT *, NTILE(5) OVER (ORDER BY slots_elapsed) AS band
            FROM joined
        )
        SELECT mint, creator, create_slot, first_self_trade_slot, slots_elapsed, band
        FROM banded
        QUALIFY ROW_NUMBER() OVER (PARTITION BY band ORDER BY slots_elapsed) <= {max(1, n_examples // 5)}
        ORDER BY band, slots_elapsed
        """
        examples = con.execute(sample_sql).df()
        print(f"\nExample rows, one slice per quintile of the slots_elapsed distribution:")
        print(examples.to_string(index=False))

    print(
        "\nInterpretation: pct_zero_slot tells you what fraction of creator "
        "self-trades happen in the SAME slot as the create event (the "
        "strongest possible 'scripted bot' reading). If that percentage is "
        "well under 100%, most creators are NOT doing this — the earlier "
        "LIMIT-30-sorted-ascending view was only ever showing the most "
        "automated tail, not the typical case. median_slots and p90_slots "
        "show how spread out the 'human clicking buy' tail actually is."
    )
    return {"distribution": dist, "examples": examples}


# --------------------------------------------------------------------------
# Idea #16 — "Dead reserve" true-death timestamp
# --------------------------------------------------------------------------

def run_idea_16(con, trade_urls: list[str], stale_threshold_trades: int = 5):
    print("\n" + "=" * 70)
    print("#16 — 'Dead reserve' true-death timestamp (reserves stop moving)")
    print("=" * 70)
    sql = f"""
        WITH ordered AS (
            SELECT
                mint, block_time, real_token_reserves,
                LAG(real_token_reserves) OVER (PARTITION BY mint ORDER BY block_time, slot, tx_index)
                    AS prev_real_token_reserves,
                ROW_NUMBER() OVER (PARTITION BY mint ORDER BY block_time DESC) AS rn_from_end
            FROM {parquet_scan_list_sql(trade_urls)}
        ),
        last_real_change AS (
            SELECT
                mint,
                MAX(block_time) FILTER (
                    WHERE prev_real_token_reserves IS NOT NULL
                      AND real_token_reserves != prev_real_token_reserves
                ) AS last_reserve_change_ts,
                MAX(block_time) AS last_trade_ts_any
            FROM ordered
            GROUP BY mint
        )
        SELECT
            mint,
            last_reserve_change_ts,
            last_trade_ts_any,
            date_diff('second', last_reserve_change_ts, last_trade_ts_any) AS trickle_seconds_after_death
        FROM last_real_change
        WHERE last_reserve_change_ts IS NOT NULL
          AND last_trade_ts_any > last_reserve_change_ts
        ORDER BY trickle_seconds_after_death DESC
        LIMIT 30
    """
    df = con.execute(sql).df()
    print(df.to_string(index=False))
    print(
        "\nInterpretation: trickle_seconds_after_death is time spent LOOKING "
        "alive (trades keep posting) after real_token_reserves has actually "
        "stopped moving — i.e. wash/dust trades with no real curve impact. "
        "A reserve-based 'true death' timestamp is more honest than relying "
        "on trade silence alone (avoids the old corpus's outcome_label='dead' "
        "vs graduated_at IS NULL naming collision)."
    )
    return df


# --------------------------------------------------------------------------
# Idea #19 — Reserve round-trip / wash-volume detection
# --------------------------------------------------------------------------

def run_idea_19(con, trade_urls: list[str], window_seconds: int = 30, n_examples: int = 10):
    print("\n" + "=" * 70)
    print(f"#19 — Reserve round-trip / wash-volume (same wallet, <= {window_seconds}s)")
    print("=" * 70)
    # PREVIOUS VERSION HAD TWO ISSUES:
    #   1. `ORDER BY seconds_between ASC LIMIT 30` is structurally
    #      guaranteed to show only the fastest round-trips in the dataset
    #      (same floor-of-distribution artifact as #14) — every run showed
    #      seconds_between=1 for all 30 rows, which looked suspicious but
    #      was a query artifact, not evidence that wash trades are always
    #      ~1 second.
    #   2. The buy->sell join matched EVERY sell within the window after a
    #      buy, not just the nearest one — a wallet with one buy and three
    #      partial sells in the window produced three rows, inflating
    #      counts and further skewing toward the fast end.
    # Fixed: dedupe to nearest sell per buy (QUALIFY+ROW_NUMBER), compute
    # the full-window distribution, then show a spread of examples across
    # the distribution instead of just the fastest ones.
    base_cte = f"""
        WITH t AS (
            SELECT mint, trade_user, is_buy, block_time, sol_amount, token_amount
            FROM {parquet_scan_list_sql(trade_urls)}
            WHERE trade_user IS NOT NULL
        ),
        buys AS (SELECT * FROM t WHERE is_buy = true),
        sells AS (SELECT * FROM t WHERE is_buy IS NOT true),  -- schema sample showed is_buy null on sells
        all_pairs AS (
            SELECT
                b.mint, b.trade_user,
                b.block_time AS buy_ts, s.block_time AS sell_ts,
                date_diff('second', b.block_time, s.block_time) AS seconds_between,
                b.sol_amount AS buy_sol, s.sol_amount AS sell_sol
            FROM buys b
            JOIN sells s
              ON b.mint = s.mint
             AND b.trade_user = s.trade_user
             AND s.block_time > b.block_time
             AND date_diff('second', b.block_time, s.block_time) <= {window_seconds}
        ),
        round_trips AS (
            -- nearest sell per buy only, to avoid one buy fanning out into
            -- multiple rows when several sells land in the window
            SELECT *
            FROM all_pairs
            QUALIFY ROW_NUMBER() OVER (
                PARTITION BY mint, trade_user, buy_ts ORDER BY seconds_between
            ) = 1
        )
    """
    dist_sql = base_cte + """
        SELECT
            COUNT(*) AS n_round_trips,
            SUM(CASE WHEN seconds_between <= 2 THEN 1 ELSE 0 END) AS n_within_2s,
            ROUND(SUM(CASE WHEN seconds_between <= 2 THEN 1 ELSE 0 END) * 100.0 / COUNT(*), 1) AS pct_within_2s,
            MIN(seconds_between) AS min_seconds,
            median(seconds_between) AS median_seconds,
            quantile_cont(seconds_between, 0.90) AS p90_seconds,
            MAX(seconds_between) AS max_seconds
        FROM round_trips
    """
    dist = con.execute(dist_sql).df()
    print(f"Distribution of buy->sell round-trips within {window_seconds}s (full set, not just the fastest):")
    print(dist.to_string(index=False))

    n_total = int(dist["n_round_trips"].iloc[0])
    examples = pd.DataFrame()
    if n_total > 0:
        sample_sql = base_cte + f"""
        , banded AS (
            SELECT *, NTILE(5) OVER (ORDER BY seconds_between) AS band
            FROM round_trips
        )
        SELECT mint, trade_user, buy_ts, sell_ts, seconds_between, buy_sol, sell_sol, band
        FROM banded
        QUALIFY ROW_NUMBER() OVER (PARTITION BY band ORDER BY seconds_between) <= {max(1, n_examples // 5)}
        ORDER BY band, seconds_between
        """
        examples = con.execute(sample_sql).df()
        print(f"\nExample rows, one slice per quintile of the seconds_between distribution:")
        print(examples.to_string(index=False))

    print(
        "\nNOTE: sample rows showed is_buy=true on buys but NULL (not false) "
        "on sells — query treats 'is_buy IS NOT true' as sell to be safe. "
        "Verify this holds across your actual file set.\n"
        "Interpretation: pct_within_2s tells you what fraction of round-trips "
        f"inside the {window_seconds}s window happen almost instantly (strongest "
        "wash-trading reading). median/p90 show how the rest of the window is "
        "actually used — if most round-trips are closer to the window edge "
        "than to 1-2 seconds, that's a materially different (and more "
        "ambiguous) pattern than 'everything is near-instant', which the "
        "earlier LIMIT-30-ascending view couldn't distinguish."
    )
    return {"distribution": dist, "examples": examples}


# --------------------------------------------------------------------------
# Idea #23 — Transfer-only wash activity  [** UNVERIFIED SCHEMA **]
# --------------------------------------------------------------------------

def inspect_transfer_schema(con):
    """
    Run with --inspect-transfer BEFORE trusting run_idea_23(). Lists actual
    files under the transfer partition and prints one file's real schema,
    the same way the original schema-inspection script did for the other
    five event types.
    """
    print("\n" + "=" * 70)
    print("Inspecting transfer/ schema (idea #23 precondition)")
    print("=" * 70)
    files = list_parquet_files(prefix_filter="transfer")
    if not files:
        print(
            f"  No files matched a 'transfer' path segment anywhere in the repo.\n"
            f"  Expected something under: {TRANSFER_PARTITION_HINT}\n"
            f"  The folder may use different naming than the create/graduate/"
            f"swap/trade/txmeta folders did, or may not be reachable from this "
            f"environment. List the repo tree manually and adjust "
            f"TRANSFER_PARTITION_HINT / group_by_event_type() if so."
        )
        return None
    print(f"  Found {len(files)} transfer file(s). Reading schema from the first one...")
    rep = sorted(files)[0]
    url = hf_path_to_resolve_url(rep)
    fs = HfFileSystem()
    hf_path = rep if rep.startswith("datasets/") else f"datasets/{REPO}/{rep}"
    with fs.open(hf_path, "rb") as f:
        pf = pq.ParquetFile(f)
        schema = pf.schema_arrow
        num_rows = pf.metadata.num_rows
    print(f"  file: {rep}")
    print(f"  rows: {num_rows:,}")
    print("  columns:")
    for field in schema:
        print(f"    - {field.name}: {field.type}")
    print(
        "\n  ^ Compare these names against run_idea_23()'s SQL below "
        "(from_wallet/to_wallet/mint/event_ts/amount assumed) and fix the "
        "query if they differ before trusting its output."
    )
    return rep


def run_idea_23(con, transfer_urls: list[str], trade_urls: list[str], swap_urls: list[str]):
    print("\n" + "=" * 70)
    print("#23 — Transfer-only wash activity")
    print("=" * 70)
    if not transfer_urls:
        print(
            "  No transfer files resolved — skipping. Run with "
            "--inspect-transfer to see why, or pass --transfer-date-dir "
            "explicitly if the auto-detected path is wrong."
        )
        return None
    # Column names confirmed via --inspect-transfer against the real HF
    # export (2026-08_d13-24/other/transfer_*.parquet): the mint-equivalent
    # column is `token_address`, not `mint` — trade_events uses `mint`, so
    # the join below is explicitly aliased across that name difference.
    # `is_pump_style_mint` is a hardcoded-true constant per the backlog
    # (don't branch on it expecting variation) — not used as a filter here.
    #
    # IMPORTANT: "no trade footprint" alone is NOT enough to flag a token as
    # a wash candidate. `trade_events` is pump.fun-native bonding-curve
    # activity only; post-graduation activity happens on `swap_events`
    # (dex='pumpswap'), keyed on input_mint/output_mint rather than a single
    # mint column, with NO trade_user/is_buy equivalent. A graduated token
    # can legitimately have zero trade_events rows and heavy swap_events
    # rows, which would look identical to a wash case if swap activity isn't
    # also checked — so this query requires BOTH trade AND swap footprint to
    # be low/absent before calling something a candidate.
    swap_cte = ""
    swap_join = ""
    swap_select = "0 AS n_swaps,"
    swap_filter = ""
    if swap_urls:
        swap_cte = f"""
        , swap_vol AS (
            SELECT mint, COUNT(*) AS n_swaps FROM (
                SELECT input_mint AS mint FROM {parquet_scan_list_sql(swap_urls)}
                WHERE input_mint LIKE '%pump'
                UNION ALL
                SELECT output_mint AS mint FROM {parquet_scan_list_sql(swap_urls)}
                WHERE output_mint LIKE '%pump'
            )
            GROUP BY mint
        )"""
        swap_join = "LEFT JOIN swap_vol sw ON tv.mint = sw.mint"
        swap_select = "COALESCE(sw.n_swaps, 0) AS n_swaps,"
        swap_filter = "AND (sw.n_swaps IS NULL OR sw.n_swaps < 5)"
    else:
        print(
            "  [WARN] no swap files resolved — running trade-only check. "
            "Results may include graduated tokens whose activity moved to "
            "swap_events and would otherwise be excluded. Pass matching "
            "--files-per-type coverage for swap/ to tighten this."
        )

    sql = f"""
        WITH transfer_vol AS (
            SELECT
                token_address AS mint,
                COUNT(*) AS n_transfers,
                COUNT(DISTINCT from_wallet) AS n_distinct_senders,
                COUNT(DISTINCT to_wallet) AS n_distinct_receivers
            FROM {parquet_scan_list_sql(transfer_urls)}
            GROUP BY token_address
        ),
        trade_vol AS (
            SELECT mint, COUNT(*) AS n_trades
            FROM {parquet_scan_list_sql(trade_urls)}
            GROUP BY mint
        )
        {swap_cte}
        SELECT
            tv.mint,
            tv.n_transfers,
            tv.n_distinct_senders,
            tv.n_distinct_receivers,
            COALESCE(tr.n_trades, 0) AS n_trades,
            {swap_select}
            ROUND(tv.n_transfers * 1.0 / NULLIF(tr.n_trades, 0), 2) AS transfer_to_trade_ratio
        FROM transfer_vol tv
        LEFT JOIN trade_vol tr ON tv.mint = tr.mint
        {swap_join}
        WHERE tv.n_transfers >= 10
          AND (tr.n_trades IS NULL OR tr.n_trades < 5)
          AND (tv.n_distinct_senders + tv.n_distinct_receivers) <= 10
          {swap_filter}
        ORDER BY tv.n_transfers DESC
        LIMIT 30
    """
    try:
        df = con.execute(sql).df()
    except Exception as e:
        print(f"  QUERY FAILED — almost certainly a column-name mismatch: {e}")
        print("  Run with --inspect-transfer and fix run_idea_23()'s column names.")
        return None
    print(df.to_string(index=False))
    print(
        "\nInterpretation: tokens with lots of transfer activity but almost "
        "no trade AND no swap footprint, concentrated in a small set of "
        "wallets, are candidates for pure-transfer wash activity — inflating "
        "holder/activity counts without ever touching the bonding curve, "
        "paying trade fees, or trading on the post-graduation AMM. Invisible "
        "to every feature in the prior single-platform reports.\n"
        "Reminder: this is still only "
        f"{len(trade_urls)} trade file(s) and {len(swap_urls) if swap_urls else 0} "
        "swap file(s) — a token showing n_trades=0/n_swaps=0 here means zero "
        "in THESE files specifically, not necessarily zero ever. Widen "
        "--files-per-type before treating any row as confirmed."
    )
    return df


# --------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------

IDEA_NUMBERS = ["7", "8", "8d", "9", "10", "11", "13", "14", "16", "19", "23"]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument(
        "--only", type=str, default=None,
        help="Comma-separated subset of idea numbers to run, e.g. '11,13,19'. Default: all.",
    )
    ap.add_argument(
        "--files-per-type", type=int, default=1,
        help="How many parquet files per event type to scan (default 1). "
             "swap/trade/txmeta are tens of millions of rows PER FILE — "
             "raise this carefully.",
    )
    ap.add_argument(
        "--max-signers-per-mint", type=int, default=500,
        help="Idea #8 only: exclude mints with more than this many distinct "
             "first_signers from the pairwise-Jaccard step (cost-control cap "
             "— those mints are too popular to be cartel signal anyway, and "
             "are a major O(n^2)-per-mint blowup risk). Default 500. Lower "
             "this if #8 still runs heavy.",
    )
    ap.add_argument(
        "--max-filtered-rows", type=int, default=2_000_000,
        help="Idea #8 only: global budget on total (mint, signer) rows after "
             "per-mint/per-signer caps, checked BEFORE pairing starts. "
             "max-signers-per-mint only bounds any SINGLE mint's cost; this "
             "bounds the SUM across every mint in the file, which is what "
             "actually exhausts memory when many mints each sit just under "
             "the per-mint cap. If this is exceeded, #8 aborts with a clear "
             "message instead of letting the OS OOM-kill the process. Raise "
             "it if you have memory headroom, or narrow --files-per-type / "
             "lower --max-signers-per-mint to bring the total down.",
    )
    ap.add_argument(
        "--mint-batch-size", type=int, default=500,
        help="Idea #8 only: number of mints paired per batch. Pairing is "
             "done mint-batch-by-mint-batch (not as one self-join across "
             "every mint at once), so peak memory is bounded by one batch's "
             "worst case rather than the sum over all mints in the file. "
             "Lower this for tighter memory, raise it for fewer, larger "
             "batches if you have headroom. Does not change the result, "
             "only how it's computed.",
    )
    ap.add_argument(
        "--transfer-date-dir", type=str, default=None,
        help="Override the date-dir segment to search for transfer/ files "
             "(default: auto-detect anywhere 'transfer' appears in the path).",
    )
    ap.add_argument(
        "--inspect-transfer", action="store_true",
        help="Just print the real schema of a transfer/ file and exit — "
             "run this before trusting idea #23.",
    )
    args = ap.parse_args()

    con = make_duckdb_conn()

    if args.inspect_transfer:
        inspect_transfer_schema(con)
        return

    selected = set(args.only.split(",")) if args.only else set(IDEA_NUMBERS)
    unknown = selected - set(IDEA_NUMBERS)
    if unknown:
        print(f"Unknown idea number(s) in --only: {unknown}. Valid: {IDEA_NUMBERS}")
        sys.exit(1)

    print("Listing repo files...")
    all_files = list_parquet_files()
    groups = group_by_event_type(all_files)
    for et in EVENT_TYPES + ["transfer"]:
        print(f"  {et}: {len(groups.get(et, []))} files found")

    n = args.files_per_type
    create_urls = urls_for(groups, "create", n)
    trade_urls = urls_for(groups, "trade", n)
    swap_urls = urls_for(groups, "swap", n)
    txmeta_urls = urls_for(groups, "txmeta", n)

    if args.transfer_date_dir:
        # Explicit override: substring-match against the raw file list
        # rather than the fixed grouping, in case the user is pointing at
        # a differently-named partition than the one --inspect-transfer
        # already confirmed.
        transfer_files = [f for f in all_files if args.transfer_date_dir in f]
        transfer_urls = [hf_path_to_resolve_url(f) for f in sorted(transfer_files)[:n]]
    else:
        transfer_urls = urls_for(groups, "transfer", n)

    results = {}

    if "7" in selected:
        results["7"] = run_idea_7(con, create_urls)

    if "8d" in selected:
        results["8d"] = run_idea_8_diagnose_signers(con, txmeta_urls, trade_urls, current_cap=args.max_signers_per_mint)
    if "8" in selected:
        results["8"] = run_idea_8(
            con, txmeta_urls, trade_urls,
            max_signers_per_mint=args.max_signers_per_mint,
            max_filtered_rows=args.max_filtered_rows,
            mint_batch_size=args.mint_batch_size,
        )

    if "8" in selected:
        results["8"] = run_idea_8(
            con, txmeta_urls, trade_urls,
            max_signers_per_mint=args.max_signers_per_mint,
            max_filtered_rows=args.max_filtered_rows,
            mint_batch_size=args.mint_batch_size,
        )
    if "9" in selected:
        results["9"] = run_idea_9(con, txmeta_urls)
    if "10" in selected:
        results["10"] = run_idea_10(con, trade_urls)
    if "11" in selected:
        results["11"] = run_idea_11(con, trade_urls, txmeta_urls)
    if "13" in selected:
        results["13"] = run_idea_13(con, create_urls)
    if "14" in selected:
        results["14"] = run_idea_14(con, create_urls, trade_urls)
    if "16" in selected:
        results["16"] = run_idea_16(con, trade_urls)
    if "19" in selected:
        results["19"] = run_idea_19(con, trade_urls)
    if "23" in selected:
        results["23"] = run_idea_23(con, transfer_urls, trade_urls, swap_urls)

    print("\n" + "=" * 70)
    print(f"Done. Ran {len(selected)} idea(s): {sorted(selected)}")
    print("=" * 70)


if __name__ == "__main__":
    main()
