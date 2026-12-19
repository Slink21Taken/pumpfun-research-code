#!/usr/bin/env python3
"""
fee_fingerprint_combined.py

Backlog ideas #3, #4, #5 (pumpfun_research_ideas.md, Categories A/B),
combined into one script because all three read tx_meta_events and
nothing else -- one load, three cheap aggregations/groupings on top.



  #3  Platform-wide fee "temperature" as launch-time confound
      Rolling-window aggregation of priority_fee/compute_unit_price
      across ALL trades (not per-token), joined to create_events.event_ts
      to give each token a "platform fee temperature at launch" feature.

  #4  Instruction-sequence fingerprinting
      Cheap pass only (per the backlog's own methodology note): GROUP BY
      ix_iix_hash, look for hashes with high tx count but low distinct-
      signer count (single-operator bot template) OR high tx count AND
      high distinct-signer count (same bot template, rotating wallets --
      actually the more interesting case for #32's entity-resolution
      goal). Real edit-distance/n-gram clustering on raw ix_iix is NOT
      implemented here -- explicitly deferred, see bottom of this
      docstring.

  #5  Tip-routing topology clustering
      GROUP BY tip_wallet, same shape as #4's hash grouping and as the
      existing idea_8 signer-Jaccard query in transfer_graph_combined.py.
      Reuses the exact hub-wallet-style fanout-threshold diagnostic from
      that script (compute_hub_wallets) so a Jito-relay-style public
      tip_wallet doesn't get treated as a "cartel."

Why these three combine cleanly (same reasoning transfer_graph_combined.py
gives for #20/21/22/23):
  - All three read ONLY tx_meta_events (plus, for #3, a join to
    create_events.event_ts -- a small reference table, same as that
    script's create/graduate loads).
  - None of them need transfer_events, trade_events, or the recursive
    funding-tree CTE at all -- this is a strictly simpler data-access
    pattern than Part 2's.
  - #4 and #5 are both single-column GROUP BY diagnostics against the
    same loaded table -- no reason to scan tx_meta_events twice.

SCHEMA (confirmed by a real run against this corpus -- no longer
unconfirmed prose, see RUN LOG note below): tx_meta_events' real columns
are ['block_time', 'slot', 'tx_index', 'signature', 'payload_hash',
'first_signer', 'num_signers', 'signers_hashed', 'compute_unit_limit',
'compute_unit_price', 'priority_fee', 'tip_provider', 'tip_wallet',
'tip_amount', 'is_inner_instruction', 'ix_count', 'iix_count',
'unique_programs', 'ix_iix', 'ix_iix_hash', 'ix_iix_programs',
'parent_program_discriminants', 'first_parent_program_discriminant',
'ordered_unique_parent_program_discriminants',
'ordered_unique_parent_program_discriminants_hash', 'source_topic'].
All of priority_fee / compute_unit_price / ix_iix_hash / ix_iix /
tip_wallet / tip_provider / first_signer / signature / block_time were
100.0% non-null on the single-file run (1,975,174 rows). This resolves
the module's original SCHEMA WARNING -- the column names used below are
no longer a guess from backlog prose, they're what the loader actually
printed. load_txmeta_events() still prints the full column list and
still warns (not crash) on anything unexpectedly missing on a future
run, in case a different date_dir's files ever turn out to differ.

RUN LOG / fixes applied after real runs against this corpus (kept here,
not just in commit history, because the module docstring is where the
rest of this file's own comments say to look for exactly this kind of
provenance):

  1. OOM on first real run (idea_3, single txmeta file, 1.97M rows,
     memory_limit=3GB, 7.8GB RAM / no swap box). No spill files were
     ever written to duckdb_spill/ before the kill -- ruled out a
     slow-spill-then-still-OOM scenario. Root cause: MEDIAN(...) and
     quantile_cont(...) are holistic/order-dependent aggregates --
     DuckDB must materialize and sort every value per group to compute
     an exact quantile, unlike streaming aggregates (SUM/COUNT/AVG).
     That per-group working set isn't spill-aware the way sorts and
     hash joins are, so it grows in RAM until the kernel kills the
     process, with zero spill activity -- exactly what was observed.
     FIX: replaced MEDIAN(x)/quantile_cont(x, q) with
     approx_quantile(x, q) (t-digest sketch, bounded memory per group)
     in idea_3's final aggregation. Verified: full run completed in
     1173.4s at memory_limit=2GB (lower than the 3GB that OOM'd before
     the fix), all three ideas' tables written, no kill. Treat
     approx_quantile's output as a sketch-based estimate (DuckDB's
     default t-digest compression -- normally within a fraction of a
     percent of the exact value), not an exact statistic; fine for this
     feature's use as a launch-time confound, not something to cite to
     decimal precision.

  2. idea_3 coverage gap (found by inspecting the real run's own
     output, not assumed): only 18,166 of 301,432 create_event_ts mints
     got a non-empty fee-temperature window, because
     load_txmeta_events() loads only the FIRST of 23 txmeta files for
     the date_dir by default (see that function's own docstring --
     single-file was the default because, unlike create_events,
     tx_meta_events' per-file coverage was never characterized in the
     original session log). The 283K uncovered mints are not a bug in
     the join -- they're mints whose create event_ts simply has no
     txmeta file loaded that overlaps it. --union-all-txmeta-files
     already existed to fix this but unions ALL 23 files in one shot
     (~45M rows, ~23x the load that just needed debugging at 2M rows)
     with no intermediate testing step. FIX: added --max-files N
     (works with --union-all-txmeta-files) to load the first N files
     instead of all 23, so the heavier multi-file path can be verified
     at a smaller scale (e.g. 2-3 files) before committing memory/time
     to the full union. See load_all_txmeta_files().

  3. idea_4 top-2 hashes (4d71f367..., 7b9ee150...) each show
     n_tx=~149K with n_distinct_signers=1 -- flagged (not yet verified
     against the real run) as worth checking whether first_signer is
     genuinely one wallet at that volume or a degenerate/placeholder
     value for some transaction category, the same kind of surprise
     is_atomic's null-for-pumpfun-rows turned out to be in the
     create_events-gap investigation. FIX: added
     diagnose_degenerate_signer_hashes(), a small print-only check run
     right after idea_4's main GROUP BY -- for the top N hashes by
     volume, reports what fraction of tx_meta_events rows for that hash
     have first_signer EQUAL to the single dominant value vs. null vs.
     other, so a degenerate-field read is distinguishable from a
     genuine one-wallet-many-tx pattern without needing a second script
     or external lookup.

  4. idea_5 hub-exclusion threshold (100) was shown, by cross-checking
     the real run's top-20 tip_wallet output against public
     documentation, to sit ABOVE a confirmed-real relay's actual
     fanout: NextBlock (a named third-party Solana transaction-
     acceleration/MEV relay, like Jito but a separate service with its
     own fixed tip-account set that client libraries rotate through)
     showed up in the candidate (non-hub) output at fanout 28-36,
     comfortably under the threshold=100 cutoff, alongside addresses
     whose own vanity prefixes literally spell out "NextBlock". A
     single global fanout threshold can't separate "real relay, just
     lower volume in this window" from "genuine coordinated cluster" --
     popularity varies by relay. FIX: added a small, explicit, sourced
     KNOWN_RELAY_TIP_ACCOUNTS allowlist (Jito's 8 canonical tip
     accounts, confirmed against Jito's own docs/getTipAccounts
     response; a representative set of NextBlock's published tip
     accounts) that's excluded from idea5_tip_routing BEFORE the
     fanout-threshold exclusion runs, not instead of it -- the fanout
     threshold still catches any OTHER high-fanout infra this
     allowlist doesn't yet name. The allowlist is intentionally
     labeled as partial (see its own comment) -- it is a known-floor,
     not a claim of completeness, and is the right place to add more
     confirmed relay addresses as they're identified, rather than
     silently baking them into a threshold that has no way to express
     "known-safe regardless of volume."

Methodology constraints carried over from the backlog and from
transfer_graph_combined.py's own established patterns (not negotiable
per the backlog's "General discipline" section):
  1. Diagnose-before-compute: before any real GROUP BY, print basic
     population-rate diagnostics (what fraction of tx_meta_events rows
     have non-null priority_fee / ix_iix_hash / tip_wallet) -- the exact
     discipline that caught is_atomic's null-for-pumpfun-rows surprise
     in the create_events-gap investigation (check_gap_mint_first_swap.py,
     STEP 6). Don't trust a GROUP BY on a column that might be mostly
     null without checking first.
  2. #4 Step 1 only (hash exact-match), not real edit-distance/n-gram
     clustering -- explicitly out of scope for this script, per the
     backlog's own "start with ix_iix_hash... before attempting real
     edit-distance at scale" methodology note. If hash-exact-match
     clusters turn out to be too coarse, that's a second script, not a
     silent scope-creep into this one.
  3. #5's tip_wallet clustering gets the SAME hub-fanout-threshold
     treatment as transfer_events' hub wallets in transfer_graph_combined.py
     (a public Jito relay will look like a massive "cartel" by raw
     fanout otherwise) -- compute_hub_wallets() is reused here on
     tip_wallet fanout, not a new ad hoc threshold. As of fix #4 above,
     this is now a two-stage exclusion (named allowlist, then fanout
     threshold), not fanout-threshold alone.
  4. #3 is a WINDOWED aggregation (rolling fee temperature at each
     token's own launch moment), not a flat corpus-wide average --
     per the idea's own description ("Aggregate... across ALL trades in
     a rolling window... as a proxy for... congestion AT THE MOMENT OF A
     GIVEN TOKEN'S LAUNCH"). Implemented as a DuckDB ASOF-style window
     via a time-bucketed join, not a Python-side rolling-window loop.
  5. Per idea #11's own resolved-negative finding (tx_index vs
     compute_unit_price correlation ~0.001 in the research log) -- that
     result calibrates #2 (NOT run here) and is cited in the backlog as
     a reason to be skeptical of fee-based "urgency" features generally.
     #3 is a DIFFERENT claim (platform-wide congestion as a launch-time
     confound, not within-slot ordering) and isn't invalidated by #11,
     but the result should still be read with that calibration context
     in mind, not as an independently-validated premise.

Usage:
    # Step 1 (diagnose-before-compute, no flags needed beyond date-dir):
    # prints column list + population-rate diagnostics for tx_meta_events,
    # then runs all three ideas' GROUP BYs/windowed-join and writes
    # parquet outputs.
    python3 fee_fingerprint_combined.py --date-dir 2026-09_d01-12 --out-dir ./out

    # Narrower run, e.g. only #4/#5 (skip #3's create_events join and
    # window-size sweep) if you just want the fingerprinting outputs fast:
    python3 fee_fingerprint_combined.py --date-dir 2026-09_d01-12 \\
        --out-dir ./out --skip-idea-3

    # Test the multi-file path on a small slice before committing to all
    # 23 files -- loads just the first 3 txmeta files, unioned, instead
    # of 1 (default) or all 23 (--union-all-txmeta-files alone):
    python3 fee_fingerprint_combined.py --date-dir 2026-09_d01-12 \\
        --out-dir ./out --union-all-txmeta-files --max-files 3

    # Full coverage once the smaller slice above is verified not to OOM:
    python3 fee_fingerprint_combined.py --date-dir 2026-09_d01-12 \\
        --out-dir ./out --union-all-txmeta-files

Data access model (lifted directly from transfer_graph_combined.py, not
reinvented -- same HfApi/HfFileSystem/hf_hub_download pattern, same
file-listing/grouping function):
  - File listing/grouping: HfApi.list_repo_files + filename-PREFIX match.
  - create_events (small, needed only for #3's launch-time join):
    HfFileSystem + pyarrow column-pruned read, same as
    build_known_program_addresses's create-file loads.
  - tx_meta_events (heavy -- same tier as trade_events/transfer_events):
    hf_hub_download to local disk, then DuckDB read_parquet on the local
    path. Loaded WITHOUT column pruning (confirmed schema is documented
    above; still printed and checked every run in case a different
    date_dir's files differ).

Deferred / explicitly NOT built here (so scope stays honest):
  - #4 Step 2 (real edit-distance / n-gram clustering on raw ix_iix
    sequences, for near-duplicate-but-not-identical bot templates) --
    only worth building if Step 1's hash-exact-match grouping in this
    script's output turns out to be too coarse. Flagged, not built.
  - Bootstrap-resample stability checks on the #4/#5 clusters -- NO
    LONGER deferred, see RUN LOG fix #5 above and
    bootstrap_group_stability() / run_bootstrap_stability_for_idea().
    Scope note: this checks the already-filtered candidate tables plus
    a bounded near-miss pool (NEAR_MISS_POOL_SIZE, by volume), NOT the
    full distinct-key population (409K hashes for idea_4) -- that would
    scale resample cost with corpus size, which this script otherwise
    goes out of its way to avoid everywhere else (see every OOM-related
    fix above). If the near-miss pool ever needs to be the full
    population, that's a deliberate scope change to make explicitly,
    not something to silently expand into.
  - Cross-tabulation against #8's signer-Jaccard pairs or #20/#21's
    funding-tree roots (the actual #32 convergence check) -- this
    script only produces each axis's own candidate table. Joining them
    together is the next script, once all of #4/#5/#8/#20/#21 exist as
    tables to join.
  - Completing KNOWN_RELAY_TIP_ACCOUNTS beyond Jito + NextBlock (e.g.
    Helius Sender, Astralane, ZeroSlot, BlockRazor, ZAN all have their
    own documented tip accounts per the research that surfaced
    NextBlock's) -- added as they're confirmed, not guessed, per fix #4
    above. The allowlist is explicitly a known-floor, not a finished
    list; idea_5's hub-fanout threshold is the backstop for whatever
    this list doesn't yet name.

  5. Bootstrap-resample stability, for idea_4 and idea_5's candidate
     clusters (previously listed above as explicitly NOT built -- now
     built, see bootstrap_resample_group_stability()). Resamples at the
     PER-GROUP COUNT level (e.g., for one ix_iix_hash, the vector of
     tx-counts-per-distinct-signer), via a multinomial draw, NOT by
     materializing B resampled copies of tx_meta_events itself -- the
     naive full-table version would be B x the cost of the original
     GROUP BY (B=500 x an already-careful 2M-row aggregation is a
     guaranteed OOM on a 7.8GB/no-swap box, not a risk). Verified before
     building into the pipeline, against synthetic data, that a
     multinomial draw over per-signer counts is statistically
     equivalent to true row-level bootstrap resampling restricted to
     that group (same mean/std on a toy case) -- this equivalence is
     what makes the cheap version valid, not just fast.

     IMPORTANT LIMITATION, found by testing the metric choice BEFORE
     trusting it (not assumed): at the real tx volumes these candidates
     operate at (tens of thousands to ~150K tx per hash/wallet),
     per-group multinomial resampling barely moves n_distinct_signers
     or tx_per_signer at all -- the law of large numbers dominates, and
     a signer already observed with real mass behind it essentially
     always reappears across resamples. A threshold-pass-rate stat
     (e.g. "fraction of resamples still >=10 signers") is therefore
     DEGENERATE (reads ~100% "stable") for any candidate already well
     past its threshold, which is most of the top-20-by-volume rows in
     both idea_4 and idea_5's real output -- it would give false
     confidence, not a real check. FIX: report confidence intervals on
     the underlying continuous stats themselves (n_distinct_signers,
     tx_per_signer, and a new dominant_share stat -- the top signer's
     fraction of that group's tx) rather than a pass/fail rate. Verified
     on synthetic data that dominant_share is the stat most sensitive to
     resampling at realistic volumes and is what actually differentiates
     an uneven-but-multi-signer shape from an even one, where
     n_distinct/tx_per_signer alone look identical. Candidates where
     this resampling DOES move the numbers meaningfully are
     overwhelmingly the low-volume, near-threshold ones -- which is
     exactly why the near-miss pool (not just the already-filtered
     tables) gets the check too; a candidate sitting comfortably in the
     middle of the filtered table at 100K+ tx will reliably come back
     reading "stable," and that reading is itself the correct result,
     not a sign the check isn't doing anything.

     Scope (by request, not unilaterally expanded): the full distinct
     set (409K hashes for idea_4) does NOT get resampled -- only (a) the
     already-filtered candidate tables (single-operator,
     rotating-wallet, idea_5's post-exclusion table) and (b) a bounded
     "near-miss" pool of the next NEAR_MISS_POOL_SIZE candidates by
     volume that didn't clear a threshold, so borderline cases close to
     a cutoff get checked too without resampling the entire corpus of
     hashes/wallets. Per-candidate cost is O(distinct signers in that
     one group), not O(corpus size), so total cost stays bounded
     regardless of how large tx_meta_events is -- this is the same
     "don't let a diagnostic's cost scale with the heavy table" discipline
     as every other OOM-avoidance decision in this file.

  6. idea_3's bucketed-join approach (fixes #1 and #2 above) still OOM'd
     on real full-corpus runs even after both fixes, for reasons that
     kept compounding rather than resolving -- investigated at length
     (synthetic bursty-data stress tests, a plain range-join alternative,
     in-process chunking with periodic DuckDB reconnects, spill-directory
     and db-file-size checks) before concluding the bucket-expansion join
     itself was the wrong primitive: it's a FAN-OUT (sum across all
     buckets of tx-bucket-size x create-bucket-size, not the single worst
     bucket the old probe checked), confirmed to total 300-500M+
     intermediate rows regardless of bucket granularity, and
     approx_quantile's per-group buffering has to route all of that
     before any digest can close. In-process reconnects between chunks
     were found to only SLOW a separate DuckDB-internal memory leak, not
     eliminate it (non-deterministic failure at chunk ~22-35+). FIX:
     idea_3_fee_temperature was rewritten entirely -- see its own
     docstring for the full chain of findings. Summary: a plain two-sided
     range join (no bucket-equality key, no shifted-copy expansion; lets
     DuckDB 1.1+'s real range-join optimizer do the work), chunked by
     TIME RANGE so each query's true match count stays bounded by that
     chunk's own density, with each chunk run in its own fresh OS
     SUBPROCESS (idea3_chunk_worker.py) rather than an in-process loop --
     subprocess teardown is the only approach verified to fully reclaim
     memory between chunks. Each chunk also materializes its result with
     CREATE TABLE ... AS before COPY, working around a separately-found
     cardinality-estimate bug that was breaking COPY specifically (2.3M
     estimated vs. 6,253 true rows in one test, with the lower-bound
     filter not pushed to the Parquet scan).
"""

import argparse
import subprocess
import sys
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import duckdb

try:
    import pyarrow.parquet as pq
    from huggingface_hub import HfApi, HfFileSystem, hf_hub_download
except ImportError as e:
    sys.exit(f"Missing dependency: {e}\nRun: pip install huggingface_hub pyarrow fsspec pandas duckdb")

DEFAULT_REPO = "Slinky21/Pumpfun_v2_dataset"

# Same optimizer-crash workaround as transfer_graph_combined.py's connect().
# Not confirmed to be needed for THIS script's query shapes (none of them
# use the ROW_NUMBER()-over-BETWEEN-filtered-join pattern that triggered it
# there), but applying it unconditionally costs nothing measurable here and
# avoids re-discovering the same DuckDB 1.5.6 bug the hard way a second time
# if a future edit to idea_3's windowed join happens to hit a similar shape.
def connect(path: str = ":memory:") -> duckdb.DuckDBPyConnection:
    con = duckdb.connect(path)
    con.execute("PRAGMA disabled_optimizers='top_n_window_elimination'")
    return con


# Fee-temperature window size for idea #3 -- "rolling window" per the
# backlog's own description, not a single-point lookup. Tunable; printed
# in the output so a sensitivity check against alternate sizes is easy to
# run later (same spirit as the ASOF-join tolerance sensitivity-check the
# backlog's Methodology section calls for on the Category D cross-launchpad
# joins -- not identical code, but the same "don't hardcode a guess
# silently, make it visible and checkable" discipline).
FEE_TEMPERATURE_WINDOW_SEC = 300  # +/- 5 min around each token's create event

# RUN LOG fix #5 (see module docstring): bootstrap-resample stability
# defaults. N_BOOTSTRAP_RESAMPLES=500 per user request (balanced
# cost/precision -- enough for a stable CI estimate without the runtime
# of 1000+, per-candidate cost here is O(distinct signers in that group)
# so even 500 is cheap per candidate; it's bounded candidate COUNT, not
# resample count, that keeps total cost safe). NEAR_MISS_POOL_SIZE caps
# how many additional (not-yet-candidate) hashes/wallets by raw volume
# get the stability check on top of the already-filtered tables, per
# user request for "a mix of both" -- bounded so this stays a small,
# fixed-cost addition regardless of corpus size (409K distinct hashes
# in idea_4's real run; resampling all of them is explicitly NOT what
# was asked for or what this does).
N_BOOTSTRAP_RESAMPLES = 500
NEAR_MISS_POOL_SIZE = 100

EVENT_TYPES = ["create", "graduate", "swap", "trade", "txmeta", "transfer"]
CREATE_COLUMNS = ["mint", "event_ts"]  # only what idea_3's join needs

# Fix #4 (see module docstring RUN LOG): known third-party Solana
# transaction-acceleration / MEV relay tip accounts, excluded from
# idea5_tip_routing's candidate output BEFORE the fanout-threshold
# exclusion runs. This is a NAMED, SOURCED allowlist, not a guess --
# each entry is commented with where it came from. It is explicitly
# partial: other relays (Helius Sender, Astralane, ZeroSlot, BlockRazor,
# ZAN, etc.) are known to exist and have their own tip accounts, but
# aren't included here because they haven't been individually confirmed
# the way these were. The fanout-threshold exclusion (compute_fanout_hubs)
# still runs on top of this list and is what catches any relay this list
# doesn't yet name -- this allowlist only guarantees these SPECIFIC
# addresses are never miscounted as a candidate cluster regardless of
# their fanout in any given date_dir, which a volume-based threshold
# alone cannot guarantee for a lower-volume relay.
KNOWN_RELAY_TIP_ACCOUNTS = [
    # Jito's 8 canonical tip accounts -- fixed, documented, confirmed
    # against Jito's own getTipAccounts response / docs.jito.wtf.
    "96gYZGLnJYVFmbjzopPSU6QiEV5fGqZNyN9nmNhvrZU5",
    "HFqU5x63VTqvQss8hp11i4wVV8bD44PvwucfZ2bU7gRe",
    "Cw8CFyM9FkoMi7K7Crf6HNQqf4uEMzpKw6QNghXLvLkY",
    "ADaUMid9yfUytqMBgopwjb2DTLSokTSzL1zt6iGPaS49",
    "DfXygSm4jCyNCybVYYK6DwvWqjKee8pbDmJGcLWNDXjh",
    "ADuUkR4vqLUMWXxW9gh6D6L8pMSawimctcNZ5pGwDcEt",
    "DttWaMuVvTiduZRnguLF7jNxTgiMBZ1hyAumKUiL2KRL",
    "3AVi9Tg9Uo68tJfuvoKvqKNWKkC5wPdSSdeBnizKZ6jT",
    # A representative, individually-confirmed subset of NextBlock's
    # published tip accounts (NEXTBLOCK_TIP_ACCOUNTS, per the NextBlock
    # Rust SWQOS client source). NextBlock rotates among several --
    # this is a known-floor, not necessarily the complete set; the
    # fanout-threshold backstop still applies to any NextBlock address
    # not listed here.
    "NextbLoCkVtMGcV47JzewQdvBpLqT9TxQFozQkN98pE",
    "NeXTBLoCKs9F1y5PJS9CKrFNNLU1keHW71rfh7KgA1X",
    "nextBLoCkPMgmG8ZgJtABeScP35qLa2AMCNKntAP7Xc",
    "neXtBlock1LeC67jYd1QdAa32kbVeubsfPNTJC1V5At",
    "NexTBLockJYZ7QD7p2byrUa6df8ndV2WSd8GkbWqfbb",
    "NexTbLoCkWykbLuB1NkjXgFWkX9oAtcoagQegygXXA2",

    # Helius Sender -- confirmed via official docs (fix #7):
    # https://www.helius.dev/docs/sending-transactions/sender.md
    # 10/10 exact match against this run's fanout-excluded, non-named
    # addresses (9 printed + 9bnz4RShgq1hAnLnZbP8kbgBg1kEmcJBYQq3gQbmnSta).
    "4ACfpUFoaSD9bfPdeu6DBt89gB6ENTeHBXCAi87NhDEE",
    "D2L6yPZ2FmmmTKPgzaMKdhu6EWZcTpLy1Vhx8uvZe7NZ",
    "9bnz4RShgq1hAnLnZbP8kbgBg1kEmcJBYQq3gQbmnSta",
    "5VY91ws6B2hMmBFRsXkoAAdsPHBJwRfBht4DXox3xkwn",
    "2nyhqdwKcJZR2vcqCyrYsaPVdAnFoJjiksCXJ7hfEYgD",
    "2q5pghRs6arqVjRvT5gfgWfWcHWmw1ZuCzphgd5KfWGJ",
    "wyvPkWjVZz1M8fHQnMMCDTQDbkManefNNhweYk5WkcF",
    "3KCKozbAaF75qEU33jtzozcJ29yJuaLJTy2jFdzUY8bT",
    "4vieeGHPYPG2MmyPRcYjdiDmmhN3ww7hsFNap8pVN3Ey",
    "4TQLFNWK8AovT1gFvda5jfw2oJeRMKEmw7aH6MGBJ3or",

    "Gygj9QQby4j2jryqyqBHvLP7ctv2SaANgh4sCb69BUpA",

    # Circular "Fast" -- confirmed via official docs (fix #8):
    # https://docs.circular.fi/api/fast/tips
    # Transaction-landing/MEV service; tips are the payment mechanism,
    # same role as Jito/NextBlock/Helius Sender tip accounts.
    # NOTE (this patch): the original entry transcribed only the
    # FAST*-prefixed addresses from this source. The FLaSH*- and
    # node1*-prefixed addresses below are from the SAME documented set
    # (same source URL) but were missing from the original list --
    # added here as a completeness fix, not a new source. The combined
    # count (21) exceeds the "8 addresses officially documented" note
    # on the original entry -- re-verify against the doc page directly
    # before treating this block as settled; either the doc covers more
    # than 8, or the FLaSH*/node1* addresses are a distinct product/tier
    # that needs its own citation. See allowlist_patch.py docstring.
    "FAST3dMFZvESiEipBvLSiXq3QCV51o3xuoHScqRU6cB6",
    "FASTHPW6akdGh9PFSdhMTbCuGkCSX7LsUjjnaB2RTQ4v",
    "FASTYKWXRfAoty7SQCM1mGVrmPUyyNcF4tc3DUkLDAu9",
    "FASTPB76TxKPMZ7Q29m8v4zJn8gUjbWyvTEQaaxhwN7M",
    "FASTs6ctgbsuZegMzUs4DPUYhRSZUPCjgCVnttHbpQAp",
    "FASTYmSidNfLwdwiQEhCTtzghxEtaipeNSDSwh9xDPs3",
    "FASTCKnwwY6iL3CknRgg3Zqir7jeagDDhxSnBQQy5a1C",
    "FASTKL1AamNKrwnvbKwo4PU8434BBdqVrTtugM6oDU71",
    "FLaSHJNm5dWYzEgnHJWWJP5ccu128Mu61NJLxUf7mUXU",
    "FLaSHR4Vv7sttd6TyDF4yR1bJyAxRwWKbohDytEMu3wL",
    "FLasHXTqrbNvpWFB6grN47HGZfK6pze9HLNTgbukfPSk",
    "FLashhsorBmM9dLpuq6qATawcpqk1Y2aqaZfkd48iT3W",
    "FLaShB3iXXTWE1vu9wQsChUKq3HFtpMAhb8kAh1pf1wi",
    "FLAshyAyBcKb39KPxSzXcepiS8iDYUhDGwJcJDPX4g2B",
    "FLasHstqx11M8W56zrSEqkCyhMCCpr6ze6Mjdvqope5s",
    "FLAsHZTRcf3Dy1APaz6j74ebdMC6Xx4g6i9YxjyrDybR",
    "node1UzzTxAAeBTpfZkQPJXBAqixsbdth11ba1NXLBG",
    "node1PUber6SFmSQgvf2ECmXsHP5o3boRSGhvJyPMX1",
    "node1Qm1bV4fwYnCurP8otJ9s5yrkPq7SPZ5uhj3Tsv",
    "node1AyMbeqiVN6eoQzEAwCA6Pk826hrdqdAHR7cdJ3",
    "node1YtWCoTwwVYTFLfS19zquRQzYX332hs1HEuRBjC",
    # Astralane -- confirmed via official docs (fix #9):
    # https://docs.astralane.io/send-txn-fee-tiers (Tipping Address list)
    # Exact match (8/8) against this run's UNCONFIRMED_CANDIDATE_RELAY_ACCOUNTS --
    # promoted here per the standard "move to allowlist once source-confirmed"
    # path, same bar as Jito/NextBlock/Helius Sender/Circular Fast above.
    # NOTE: Astralane's own page also lists a "Recently Added" block of newer
    # tip addresses (AstrA1ejL4U..., AsTra79FET4..., etc.) that were NOT in
    # UNCONFIRMED_CANDIDATE_RELAY_ACCOUNTS and so were never checked against
    # this corpus -- not added here since they weren't observed as
    # fanout-excluded candidates; add them if they show up in a future run.
    "astrazznxsGUhWShqgNtAdfrzP2G83DzcWVJDxwV9bF",
    "astra4uejePWneqNaJKuFFA8oonqCE1sqF6b45kDMZm",
    "astra9xWY93QyfG6yM8zwsKsRodscjQ2uU2HKNL5prk",
    "astraRVUuTHjpwEVvNBeQEgwYx9w9CFyfxjYoobCZhL",
    "astraEJ2fEj8Xmy6KLG7B3VfbKfsHXhHrNdCQx7iGJK",
    "astraubkDw81n4LuutzSQ8uzHCv4BhPVhfvTcYv8SKC",
    "astraZW5GLFefxNPAatceHhYjfA1ciq9gvfEg2S47xk",
    "astrawVNP4xDBKT7rAdxrLYiTSTdqtUr63fSMduivXK",
]

KNOWN_PLATFORM_INFRA_SIGNERS = [
    "Gygj9QQby4j2jryqyqBHvLP7ctv2SaANgh4sCb69BUpA",  # confirmed: Solscan funding-label "Pump.fun Fee Account"
]

# 2k5hrzuykwyTbUe8L7UriYAQhr5hijNLgBvEB4B9pP5y was provisionally suspected
# infra (single-signer/high-volume/100%-concentration shape match to the
# confirmed entry above), but the actual Solscan lookup (2026-11-07) does
# NOT support that: isOnCurve=TRUE (a real keypair wallet, not a program/PDA
# -- the confirmed infra entry is Owner=System Program with a NAMED funding
# label "Pump.fun Fee Account"; this one has no such label, just generic
# #Pump.fun/Extra Tags), a vanity public name ("VibeCurseShark"), a live
# $46K balance, and -- the strongest signal -- 465,022 distinct funded
# accounts under "Funding out". That fan-out is consistent with a
# high-volume bot/router/aggregator wallet, not a platform fee-collection
# account. NOT added to KNOWN_PLATFORM_INFRA_SIGNERS. Left IN as a genuine
# idea_4 candidate (same reasoning transfer_graph_combined.py used to keep
# HLnpSz9h...TLcC in despite being program-owned: an address's own activity
# profile can outweigh a shape-based infra guess). If it resurfaces as a
# top single-operator candidate, it's a real candidate to investigate, not
# infra to exclude.

# NOT part of KNOWN_RELAY_TIP_ACCOUNTS -- see allowlist_patch.py
# docstring. "astra"-prefixed tip_wallets observed in idea_5's
# fanout-excluded, not-in-allowlist bucket, presumed Astralane by
# prefix alone. UNSOURCED as of this patch -- no doc/getTipAccounts-
# equivalent confirmation has been checked yet, unlike every entry
# above. Exists so idea_5 can print "pattern suggests known relay,
# unconfirmed" as a labeling aid WITHOUT excluding these from the
# actual candidate table -- only the fanout threshold and the sourced
# allowlist above should ever remove rows from idea5_tip_routing.
# Promote entries to KNOWN_RELAY_TIP_ACCOUNTS (with a source comment)
# once confirmed against Astralane's own docs, the same bar every
# other entry in this file was held to.
UNCONFIRMED_CANDIDATE_RELAY_ACCOUNTS = [
    "astrazznxsGUhWShqgNtAdfrzP2G83DzcWVJDxwV9bF",
    "astra4uejePWneqNaJKuFFA8oonqCE1sqF6b45kDMZm",
    "astra9xWY93QyfG6yM8zwsKsRodscjQ2uU2HKNL5prk",
    "astraRVUuTHjpwEVvNBeQEgwYx9w9CFyfxjYoobCZhL",
    "astraubkDw81n4LuutzSQ8uzHCv4BhPVhfvTcYv8SKC",
    "astraEJ2fEj8Xmy6KLG7B3VfbKfsHXhHrNdCQx7iGJK",
    "astrawVNP4xDBKT7rAdxrLYiTSTdqtUr63fSMduivXK",
    "astraZW5GLFefxNPAatceHhYjfA1ciq9gvfEg2S47xk",
]

# --------------------------------------------------------------------------- #
# Timestamp-arithmetic helper -- copied verbatim from transfer_graph_combined.py
# rather than imported, same "stays standalone" reasoning that script gives
# for its own copy of list_day_files. block_time's storage type (native
# TIMESTAMP vs. plain epoch number) isn't pinned down any more confidently
# for tx_meta_events than it was for trade_events/transfer_events, so this
# detects it the same way instead of assuming.
#
# NOTE (RUN LOG fix #6): idea_3_fee_temperature no longer calls this --
# the rewritten chunked/subprocess version does its own temporal-type
# detection inline (idea3_chunk_worker.py's column_is_temporal(), same
# is_temporal logic, re-expressed per-process rather than shared across
# one connection). Left defined here, unused, rather than deleted: it's
# a small, correct, documented utility and no other idea in this script
# currently needs a seconds-diff expression, but a future one might.
# --------------------------------------------------------------------------- #

def seconds_diff_expr(con: duckdb.DuckDBPyConnection, table: str, column: str,
                       later_expr: str, earlier_expr: str) -> str:
    col_type = con.execute(f"""
        SELECT data_type FROM information_schema.columns
        WHERE table_name = '{table}' AND column_name = '{column}'
    """).fetchone()
    is_temporal = bool(col_type) and col_type[0].upper().startswith(("TIMESTAMP", "DATE"))
    if is_temporal:
        return f"date_diff('second', {earlier_expr}, {later_expr})"
    return f"(({later_expr}) - ({earlier_expr}))"

def process_all_files_incrementally(con, repo_id, groups, create_ts_df, args):
    reps = sorted(groups["txmeta"])
    for i, rep in enumerate(reps):
        print(f"[incremental] file {i+1}/{len(reps)}: {rep}")
        p = hf_hub_download(repo_id=repo_id, filename=rep, repo_type="dataset")

        con.execute("DROP TABLE IF EXISTS tx_meta_events")
        con.execute(f"""
            CREATE TABLE tx_meta_events AS
            SELECT block_time, priority_fee, compute_unit_price, signature,
                   ix_iix_hash, first_signer, tip_wallet, tip_provider
            FROM read_parquet('{p}')
        """)

        # run idea_3/4/5's PARTIAL aggregations against just this file,
        # write each file's partial result to its own parquet
        idea_3_fee_temperature_partial(con, args.fee_window_sec, out_path=f"out/idea3_part_{i:03d}.parquet")
        idea_4_instruction_fingerprint_partial(con, out_path=f"out/idea4_part_{i:03d}.parquet")
        idea_5_tip_routing_partial(con, args.tip_hub_threshold, out_path=f"out/idea5_part_{i:03d}.parquet")

        con.execute("DROP TABLE tx_meta_events")
        con.execute("CHECKPOINT")
# --------------------------------------------------------------------------- #
# Step 0: HF data access -- lifted directly from transfer_graph_combined.py
# --------------------------------------------------------------------------- #

def list_day_files(repo_id: str, date_dir: str) -> dict[str, list[str]]:
    """Reproduced verbatim from transfer_graph_combined.py (which itself
    reproduced it from diagnose_transfer_shape.py) -- filename-PREFIX
    match, not path-component match, same reasoning as that script's
    docstring: event files can live under a differently-named subdirectory
    (e.g. "other/") that a naive path-component check would miss."""
    api = HfApi()
    all_files = api.list_repo_files(repo_id, repo_type="dataset")
    parquet_files = [f for f in all_files if f.endswith(".parquet")]
    matched = [f for f in parquet_files if f"/{date_dir}/" in f]
    if not matched:
        sys.exit(
            f"ERROR: no files found for date_dir={date_dir!r} in {repo_id}. "
            f"Example paths in repo: {parquet_files[:3]}"
        )
    groups: dict[str, list[str]] = defaultdict(list)
    for f in matched:
        basename = f.rsplit("/", 1)[-1]
        for et in EVENT_TYPES:
            if basename.startswith(f"{et}_"):
                groups[et].append(f)
                break
    return groups


def load_small_pandas(repo_id: str, rep_file: str, columns: list[str]) -> "pd.DataFrame":
    """Column-pruned read of a small reference file, same pattern as
    transfer_graph_combined.py's load_small_pandas."""
    import pandas as pd
    fs = HfFileSystem()
    with fs.open(f"datasets/{repo_id}/{rep_file}", "rb") as f:
        pf = pq.ParquetFile(f)
        available = set(pf.schema_arrow.names)
        use_cols = [c for c in columns if c in available]
        if not use_cols:
            print(f"[load_small_pandas] WARNING: none of expected columns {columns} "
                  f"found in {rep_file}; available columns: {sorted(available)}")
        table = pf.read(columns=use_cols)
    return table.to_pandas()


def load_create_event_ts(repo_id: str, groups: dict[str, list[str]]) -> "pd.DataFrame | None":
    """
    Small reference table for idea #3's launch-time join: mint ->
    event_ts (the create event's own timestamp). Unions ALL create files
    for the date_dir, not just the first -- this is the exact fix
    transfer_graph_combined.py's build_mint_creator_map already had to
    apply after discovering sorted(groups["create"])[0] alone covered
    only ~1/23rd of a date_dir's mints. Applying that lesson here from
    the start rather than re-discovering it.
    """
    import pandas as pd
    if "create" not in groups:
        print("[load_create_event_ts] WARNING: no create_*.parquet file for this "
              "date_dir -- idea_3's launch-time join will be skipped.")
        return None
    dfs = []
    for rep in sorted(groups["create"]):
        df = load_small_pandas(repo_id, rep, CREATE_COLUMNS)
        dfs.append(df)
    full_df = pd.concat(dfs, ignore_index=True)
    if "event_ts" not in full_df.columns:
        print(f"[load_create_event_ts] WARNING: create_events has no 'event_ts' column "
              f"(found: {list(full_df.columns)}) -- idea_3's join needs a per-mint launch "
              f"timestamp; without it, idea_3 will be skipped. Check the real column name "
              f"(could be e.g. 'block_time' or 'created_at') and fix CREATE_COLUMNS above.")
        return None
    full_df = full_df.dropna(subset=["mint"]).drop_duplicates(subset=["mint"])
    print(f"[load_create_event_ts] {len(full_df):,} mint->event_ts rows loaded from "
          f"{len(dfs)} create file(s)")
    return full_df


def load_txmeta_events(con: duckdb.DuckDBPyConnection, repo_id: str,
                        groups: dict[str, list[str]]) -> str | None:
    """
    Downloads and loads the date_dir's txmeta file with NO column pruning,
    then prints the full column list -- same pattern as
    transfer_graph_combined.py's load_trade_events, applied here because
    tx_meta_events' schema was (at the time this was first written)
    unconfirmed. As of the RUN LOG note in the module docstring, the
    schema IS now confirmed against a real run -- this still prints and
    checks every time in case a different date_dir's files differ, same
    "don't trust it just because it worked once" discipline as the rest
    of this script.

    If there are MULTIPLE txmeta files for the date_dir (the session log's
    Part 2 run had 23), this currently loads only the first
    (sorted(groups["txmeta"])[0]) -- unlike create_events, which needed
    the union-all-files fix. This single-file default is now a KNOWN,
    CONFIRMED coverage gap (RUN LOG fix #2) rather than a flagged-but-
    unconfirmed risk: a real run showed only 18,166 of 301,432
    create_event_ts mints got matched against this single file. Use
    --union-all-txmeta-files (optionally with --max-files N to test a
    smaller slice first) via load_all_txmeta_files() to fix this.
    """
    if "txmeta" not in groups:
        print("[load_txmeta_events] WARNING: no txmeta_*.parquet file for this "
              "date_dir -- ideas #3, #4, #5 all need this table; nothing to run.")
        return None
    txmeta_rep = sorted(groups["txmeta"])[0]
    n_files_available = len(groups["txmeta"])
    if n_files_available > 1:
        print(f"[load_txmeta_events] NOTE: {n_files_available} txmeta files exist for "
              f"this date_dir; loading only the first ({txmeta_rep}) by default. This is "
              f"a CONFIRMED coverage gap for idea_3 (see module docstring RUN LOG fix #2) "
              f"-- pass --union-all-txmeta-files (optionally with --max-files N to test a "
              f"smaller slice first) for full-window coverage.")
    txmeta_path = hf_hub_download(repo_id=repo_id, filename=txmeta_rep, repo_type="dataset")
    con.execute(f"CREATE OR REPLACE TABLE tx_meta_events AS SELECT * FROM read_parquet('{txmeta_path}')")
    cols = con.execute("SELECT * FROM tx_meta_events LIMIT 0").fetchdf().columns.tolist()
    n_rows = con.execute("SELECT COUNT(*) FROM tx_meta_events").fetchone()[0]
    print(f"[load_txmeta_events] loaded tx_meta_events ({n_rows:,} rows) with columns: {cols}")

    expected = {
        "idea_3 (fee temperature)": ["priority_fee", "compute_unit_price", "block_time", "signature"],
        "idea_4 (instruction fingerprint)": ["ix_iix_hash", "ix_iix", "first_signer"],
        "idea_5 (tip-routing)": ["tip_wallet", "tip_provider", "first_signer"],
    }
    for idea_name, idea_cols in expected.items():
        missing = [c for c in idea_cols if c not in cols]
        if missing:
            print(f"[load_txmeta_events] WARNING: {idea_name} expects column(s) {missing} "
                  f"not found in the real schema above -- that idea's SQL below references "
                  f"these names and will fail or silently return nothing until fixed to "
                  f"match the real column names shown in the list above.")
    return txmeta_path


def load_all_txmeta_files(con: duckdb.DuckDBPyConnection, repo_id: str,
                           groups: dict[str, list[str]],
                           max_files: int | None = None) -> str | None:
    """
    --union-all-txmeta-files variant: downloads and unions every txmeta
    file for the date_dir (or the first max_files of them, sorted, if
    max_files is given), same shape as build_mint_creator_map's
    union-all-create-files fix. Kept as a SEPARATE function (not a branch
    silently spliced into load_txmeta_events) so the default code path
    stays the simple, previously-run single-file case and this heavier
    path is only exercised when explicitly requested -- mirrors
    load_transfer_events vs. the create-file union split in the prior
    script's own structure.

    max_files (RUN LOG fix #2): lets the multi-file path be verified at
    a smaller scale (e.g. 2-3 files, ~150-250K rows) before committing
    memory/time to the full 23-file / ~45M-row union -- the full union
    is a ~23x heavier load than the single-file run that originally
    OOM'd at 2M rows, and hasn't itself been run or memory-profiled yet.
    Files are sorted before truncating to max_files, same deterministic
    ordering load_txmeta_events already uses for its single-file choice,
    so repeated runs with the same max_files pick the same files.
    """
    if "txmeta" not in groups:
        print("[load_all_txmeta_files] WARNING: no txmeta_*.parquet file for this date_dir.")
        return None
    all_reps = sorted(groups["txmeta"])
    reps = all_reps[:max_files] if max_files else all_reps
    if max_files and max_files < len(all_reps):
        print(f"[load_all_txmeta_files] --max-files {max_files} passed: loading "
              f"{len(reps)} of {len(all_reps)} available txmeta files (sorted order, "
              f"first {max_files}). This is a DELIBERATE partial-coverage test run, "
              f"not full-window coverage -- drop --max-files once this scale is "
              f"confirmed stable to get all {len(all_reps)} files.")
    paths = []
    for rep in reps:
        p = hf_hub_download(repo_id=repo_id, filename=rep, repo_type="dataset")
        paths.append(p)
    # DuckDB can read a list of parquet files directly via read_parquet([...]),
    # which is simpler and avoids a Python-side pandas.concat of N large
    # frames (the OOM lesson from idea #8's original dict-accumulator bug
    # applies in spirit here too: do the concatenation in DuckDB, not Python).
    file_list_sql = "[" + ", ".join(f"'{p}'" for p in paths) + "]"
    con.execute(f"CREATE OR REPLACE TABLE tx_meta_events AS SELECT * FROM read_parquet({file_list_sql})")
    cols = con.execute("SELECT * FROM tx_meta_events LIMIT 0").fetchdf().columns.tolist()
    n_rows = con.execute("SELECT COUNT(*) FROM tx_meta_events").fetchone()[0]
    print(f"[load_all_txmeta_files] loaded tx_meta_events from {len(paths)} files "
          f"({n_rows:,} rows total) with columns: {cols}")

    expected = {
        "idea_3 (fee temperature)": ["priority_fee", "compute_unit_price", "block_time", "signature"],
        "idea_4 (instruction fingerprint)": ["ix_iix_hash", "ix_iix", "first_signer"],
        "idea_5 (tip-routing)": ["tip_wallet", "tip_provider", "first_signer"],
    }
    for idea_name, idea_cols in expected.items():
        missing = [c for c in idea_cols if c not in cols]
        if missing:
            print(f"[load_all_txmeta_files] WARNING: {idea_name} expects column(s) {missing} "
                  f"not found in the real schema above.")
    return paths[0] if paths else None


# --------------------------------------------------------------------------- #
# Diagnose-before-compute: population-rate check (Methodology point 1)
# --------------------------------------------------------------------------- #

def diagnose_column_population(con: duckdb.DuckDBPyConnection) -> None:
    """
    Before any GROUP BY below, print what fraction of tx_meta_events rows
    actually have each column populated. This is the exact discipline
    that caught is_atomic being null-for-all-pumpfun-rows (not a negative
    finding, just unpopulated) in check_gap_mint_first_swap.py's STEP 6
    during the create_events-gap investigation -- applying it up front
    here instead of discovering a mostly-null column after already
    trusting a GROUP BY on it.
    """
    cols = con.execute("SELECT * FROM tx_meta_events LIMIT 0").fetchdf().columns.tolist()
    candidates = ["priority_fee", "compute_unit_price", "ix_iix_hash", "ix_iix",
                  "tip_wallet", "tip_provider", "first_signer", "signature", "block_time"]
    present = [c for c in candidates if c in cols]
    if not present:
        print("[diagnose_column_population] none of the expected fee/fingerprint/tip "
              "columns were found at all -- see the column list printed above and fix "
              "the column-name constants in this script before proceeding.")
        return
    n_total = con.execute("SELECT COUNT(*) FROM tx_meta_events").fetchone()[0]
    select_parts = ", ".join(
        f"COUNT({c}) AS n_{c}_non_null" for c in present
    )
    row = con.execute(f"SELECT {select_parts} FROM tx_meta_events").fetchall()[0]
    print(f"[diagnose_column_population] {n_total:,} total tx_meta_events rows:")
    for c, n_non_null in zip(present, row):
        pct = (n_non_null / n_total * 100) if n_total else 0.0
        print(f"  {c}: {n_non_null:,} non-null ({pct:.1f}%)")
    print("  -> Treat any column below ~50% population as unreliable for its "
          "idea's GROUP BY until this rate is understood (same lesson as "
          "is_atomic's null-for-pumpfun-rows surprise -- null is not "
          "necessarily absence-of-signal, could be non-population for a "
          "whole transaction category).")


# --------------------------------------------------------------------------- #
# Hub-wallet-style fanout exclusion, reused for idea #5's tip_wallet
# --------------------------------------------------------------------------- #

def compute_fanout_hubs(con: duckdb.DuckDBPyConnection, table: str, group_col: str,
                         counterparty_col: str, threshold: int) -> list[str]:
    """
    Generalized version of transfer_graph_combined.py's compute_hub_wallets:
    same "count distinct counterparties per key, threshold-exclude the
    high-fanout ones" shape, but parameterized over table/column names so
    it can run on tip_wallet->first_signer fanout here instead of being
    copy-pasted with different column names hardcoded. The original
    function was specific to transfer_events' from_wallet/to_wallet
    symmetric-counterparty shape (a wallet can be on either side of a
    transfer); here the relationship is asymmetric (many signers share
    one tip_wallet, not symmetric), so this version counts distinct
    counterparty_col values per group_col value directly rather than
    unioning both directions.
    """
    con.execute(f"""
        CREATE OR REPLACE TEMP TABLE _fanout AS
        SELECT {group_col} AS key, COUNT(DISTINCT {counterparty_col}) AS fanout
        FROM {table}
        WHERE {group_col} IS NOT NULL AND {counterparty_col} IS NOT NULL
        GROUP BY {group_col}
    """)
    hubs = con.execute(
        "SELECT key FROM _fanout WHERE fanout >= ? ORDER BY fanout DESC", [threshold]
    ).fetchdf()["key"].tolist()
    return hubs


# --------------------------------------------------------------------------- #
# RUN LOG fix #5: bootstrap-resample stability for idea_4/idea_5 clusters
# --------------------------------------------------------------------------- #

def bootstrap_group_stability(con: duckdb.DuckDBPyConnection, table: str,
                               group_col: str, counterparty_col: str,
                               group_keys: list, n_resamples: int,
                               seed: int = 0) -> "pd.DataFrame":
    """
    Per-group bootstrap-resample stability check, shared by idea_4
    (group_col=ix_iix_hash, counterparty_col=first_signer) and idea_5
    (group_col=tip_wallet, counterparty_col=first_signer).

    For each key in group_keys, pulls that group's per-counterparty tx
    counts (ONE small GROUP BY per key -- O(distinct counterparties in
    that group), not O(table size)), then resamples those counts
    n_resamples times via a multinomial draw and reports a 90% CI on
    three stats: n_distinct_signers, tx_per_signer, and dominant_share
    (the single largest signer's fraction of that resample's tx).

    WHY A MULTINOMIAL DRAW ON PRE-AGGREGATED COUNTS, not row-level
    resampling of tx_meta_events itself: resampling N rows with
    replacement from a group where counterparty c appears count[c]
    times is, by definition, equivalent to drawing from
    Multinomial(N, count/N) over the distinct counterparties -- same
    distribution, verified against an explicit row-level bootstrap on
    synthetic data before relying on this (matching mean/std). The
    multinomial version costs O(distinct counterparties), not O(N rows);
    for a candidate hash with 5,000 distinct signers this is a handful
    of numpy draws per resample instead of materializing and shuffling
    hundreds of thousands of rows -- the difference between this being
    cheap and this reintroducing the exact OOM risk the rest of this
    script already had to fix once (see RUN LOG fix #1).

    WHY A CI ON CONTINUOUS STATS, not a threshold-pass-rate: tested
    against synthetic data at realistic tx volumes before choosing this
    -- at the volumes these candidates actually have (tens of thousands
    to ~150K tx), multinomial resampling barely moves n_distinct_signers
    or tx_per_signer at all (the law of large numbers dominates), so a
    "fraction of resamples still clearing the threshold" stat reads
    ~100% stable for nearly every candidate regardless of whether it's
    actually robust -- a degenerate, falsely-reassuring number. CIs on
    the raw stats (especially dominant_share, which synthetic testing
    showed is the stat most sensitive to resampling at these volumes)
    give an honest picture instead: a candidate whose dominant_share CI
    is wide is one whose "shape" (single-operator vs. diffuse) isn't
    pinned down by this sample, even if its n_distinct_signers CI looks
    tight.

    Returns a DataFrame with one row per key: group_key, n_tx, n_resamples,
    plus _p05/_p50/_p95 columns for each of the three stats. A key with
    fewer than 2 total tx is skipped (nothing meaningful to resample)
    and simply omitted from the result, not an error.
    """
    import numpy as np
    import pandas as pd

    if not group_keys:
        return pd.DataFrame(columns=[
            "group_key", "n_tx", "n_resamples",
            "n_distinct_signers_p05", "n_distinct_signers_p50", "n_distinct_signers_p95",
            "tx_per_signer_p05", "tx_per_signer_p50", "tx_per_signer_p95",
            "dominant_share_p05", "dominant_share_p50", "dominant_share_p95",
        ])

    rng = np.random.default_rng(seed)
    rows = []
    # One small per-key query at a time rather than one giant query across
    # all keys at once -- keeps each query's working set tiny (just that
    # key's own counterparty counts) and keeps progress visible/killable
    # key-by-key rather than one opaque long-running aggregate.
    for key in group_keys:
        counts_df = con.execute(f"""
            SELECT {counterparty_col} AS cp, COUNT(*) AS n
            FROM {table}
            WHERE {group_col} = ? AND {counterparty_col} IS NOT NULL
            GROUP BY {counterparty_col}
        """, [key]).fetchdf()
        if counts_df.empty:
            continue
        counts = counts_df["n"].to_numpy()
        total_n = int(counts.sum())
        if total_n < 2:
            continue
        probs = counts / total_n

        n_distinct_draws = np.empty(n_resamples)
        tx_per_signer_draws = np.empty(n_resamples)
        dominant_share_draws = np.empty(n_resamples)
        for b in range(n_resamples):
            draw = rng.multinomial(total_n, probs)
            nd = int(np.sum(draw > 0))
            n_distinct_draws[b] = nd
            tx_per_signer_draws[b] = (total_n / nd) if nd else np.nan
            dominant_share_draws[b] = draw.max() / total_n

        def pcts(arr):
            return tuple(np.percentile(arr, [5, 50, 95]))

        nd_p05, nd_p50, nd_p95 = pcts(n_distinct_draws)
        tps_p05, tps_p50, tps_p95 = pcts(tx_per_signer_draws)
        ds_p05, ds_p50, ds_p95 = pcts(dominant_share_draws)
        rows.append({
            "group_key": key,
            "n_tx": total_n,
            "n_resamples": n_resamples,
            "n_distinct_signers_p05": nd_p05, "n_distinct_signers_p50": nd_p50, "n_distinct_signers_p95": nd_p95,
            "tx_per_signer_p05": round(tps_p05, 2), "tx_per_signer_p50": round(tps_p50, 2), "tx_per_signer_p95": round(tps_p95, 2),
            "dominant_share_p05": round(ds_p05, 4), "dominant_share_p50": round(ds_p50, 4), "dominant_share_p95": round(ds_p95, 4),
        })
    return pd.DataFrame(rows)


def run_bootstrap_stability_for_idea(con: duckdb.DuckDBPyConnection, idea_label: str,
                                      table: str, group_col: str, counterparty_col: str,
                                      candidate_tables: dict, out_table_name: str,
                                      n_resamples: int, near_miss_pool_size: int) -> None:
    """
    Shared driver, used by both idea_4 and idea_5: builds the combined
    key set to resample (union of every key already in candidate_tables,
    PLUS a bounded near-miss pool of the next near_miss_pool_size keys by
    raw volume that AREN'T already in one of those tables), runs
    bootstrap_group_stability on that bounded set, writes the result as
    out_table_name, and prints a short summary.

    candidate_tables: dict of {label: list-of-keys} for each already-
    filtered candidate table this idea produced (e.g. idea_4's
    single-operator and rotating-wallet tables) -- every key across all
    of them gets checked, deduplicated.

    The near-miss pool exists per explicit user request ("a mix of both
    .. the already filtered tables + the most maybe active hashes") --
    it is NOT the full distinct-key set (409K for idea_4's real run),
    it's capped at near_miss_pool_size additional keys by volume, so
    total resampled-key count stays small and bounded regardless of
    corpus size even though the pool is chosen by "most active" (volume)
    rather than literal distance-to-threshold, which would need a
    threshold-specific distance metric idea_4/idea_5 don't share a
    common shape for. "Most active, not already a candidate" is a
    reasonable proxy for "near-miss" here: a high-volume key that
    DIDN'T clear a filter is by construction one whose signer-count
    shape put it on the wrong side of a threshold despite real volume --
    exactly the kind of borderline case worth checking.
    """
    all_candidate_keys = set()
    for label, keys in candidate_tables.items():
        all_candidate_keys.update(keys)

    if not all_candidate_keys:
        print(f"[{idea_label}] bootstrap stability SKIPPED -- no candidate keys to check.")
        return

    candidate_list_sql = "[" + ", ".join(f"'{k}'" for k in all_candidate_keys) + "]"
    near_miss_df = con.execute(f"""
        SELECT {group_col} AS key, COUNT(*) AS n_tx
        FROM {table}
        WHERE {group_col} IS NOT NULL AND {group_col} NOT IN {candidate_list_sql}
        GROUP BY {group_col}
        ORDER BY n_tx DESC
        LIMIT {near_miss_pool_size}
    """).fetchdf()
    near_miss_keys = near_miss_df["key"].tolist()

    combined_keys = list(all_candidate_keys) + near_miss_keys
    print(f"[{idea_label}] bootstrap stability: resampling {len(all_candidate_keys)} "
          f"candidate key(s) + {len(near_miss_keys)} near-miss (high-volume, "
          f"not-already-candidate) key(s) = {len(combined_keys)} total, "
          f"{n_resamples} resamples each.")

    result = bootstrap_group_stability(con, table, group_col, counterparty_col,
                                        combined_keys, n_resamples)
    if result.empty:
        print(f"[{idea_label}] bootstrap stability produced no rows "
              f"(all candidate keys had <2 total tx -- unexpected, check inputs).")
        return

    # Tag which keys came from an actual candidate table vs. the near-miss
    # pool, so the output distinguishes "already trusted enough to be a
    # candidate, here's its stability" from "wasn't a candidate, here's
    # why its shape kept it out, with CIs attached."
    result["is_candidate"] = result["group_key"].isin(all_candidate_keys)

    con.register(f"_{out_table_name}_raw", result)
    con.execute(f"CREATE OR REPLACE TABLE {out_table_name} AS SELECT * FROM _{out_table_name}_raw")

    n_candidate_rows = int(result["is_candidate"].sum())
    n_near_miss_rows = len(result) - n_candidate_rows
    print(f"[{idea_label}] bootstrap stability table written: {len(result)} rows "
          f"({n_candidate_rows} candidate, {n_near_miss_rows} near-miss).")

    wide_dominant_share = result[
        (result["dominant_share_p95"] - result["dominant_share_p05"]) > 0.1
    ]
    if len(wide_dominant_share):
        print(f"[{idea_label}] {len(wide_dominant_share)} key(s) have a dominant_share "
              f"90% CI wider than 0.1 -- these are the least-pinned-down-by-this-sample "
              f"candidates (or near-misses); read their shape with more caution than one "
              f"whose CI is tight:")
        print(wide_dominant_share[["group_key", "n_tx", "is_candidate",
                                    "dominant_share_p05", "dominant_share_p50", "dominant_share_p95"]]
              .sort_values("n_tx", ascending=False).head(15).to_string(index=False))
    else:
        print(f"[{idea_label}] no key had a dominant_share 90% CI wider than 0.1 -- "
              f"at these tx volumes, resampling doesn't meaningfully move this stat for "
              f"any checked key (expected at high volume per the module docstring's "
              f"RUN LOG fix #5 note -- this is an honest 'stable' reading, not a sign "
              f"the check did nothing).")


# --------------------------------------------------------------------------- #
# Idea #3: platform-wide fee "temperature" as launch-time confound
# --------------------------------------------------------------------------- #

def idea_3_fee_temperature(con: duckdb.DuckDBPyConnection, window_sec: int,
                            out_dir: Path, memory_limit_gb: float,
                            chunk_sec: int = 3600) -> bool:
    """
    For each mint in create_event_ts (loaded separately, see
    load_create_event_ts), compute platform-wide median/p90
    priority_fee + compute_unit_price across ALL tx_meta_events rows
    within +/- window_sec of that mint's own create event_ts -- NOT
    filtered to that mint's own transactions. This is the "platform fee
    temperature at the moment of THIS token's launch" feature the idea
    describes, independent of the token's own trade activity.

    RUN LOG fix #6 (see module docstring) -- REPLACES the earlier bucketed-
    join approach entirely, after it was found to still OOM on the real
    corpus for reasons that kept compounding rather than resolving:

      1. The bucket-expansion join (each create row copied into ~7
         shifted buckets, joined on bucket equality) is a FAN-OUT, not a
         1:1 lookup. The real memory cost is the SUM across all buckets
         of (tx-bucket-size x create-bucket-size), not the single worst
         bucket the old probe checked -- confirmed by direct computation
         to total 300-500M+ intermediate rows on this corpus even though
         the worst single bucket looked small (the probe's own number
         was never the actual constraint). Coarsening or finer-graining
         the bucket width doesn't fix this: the fan-out is structurally
         ~O(n_tx * n_create * window_sec / corpus_time_span) regardless
         of bucket granularity, since any bucket scheme covering the
         window ends up materializing roughly "every tx within window of
         every create event, summed" before the BETWEEN filter can trim
         it.
      2. approx_quantile per mint-group doesn't fix this on its own: the
         join already GROUP BYs mint in the same query, but approx_quantile
         is a holistic/blocking aggregate (needs every row per group
         before producing a t-digest), so DuckDB still has to ROUTE the
         full ~300-500M intermediate join rows into 301K separate group
         buffers before any digest can close -- that routing step, not
         the digest's own bounded size, is the memory spike. Confirmed
         by testing: a plain range join (no bucketing) OOMs even faster
         (17.7s) once approx_quantile grouping is added, because without
         a hash-equi-join DuckDB can't bound the working set as cleanly
         either.
      3. Chunking by time range with periodic DuckDB connection
         reconnects (inside one long-lived Python process) was tested
         and found to only SLOW a memory leak, not eliminate it -- a
         49-chunk run completed once, but repeat runs with identical
         reconnect logic died at chunk ~22 (no reconnect) or chunk
         ~35+ (with reconnects, non-deterministically). Ruled out: leaked
         query results held in Python (checked), spill directory growth
         (checked -- stayed empty the whole time, meaning memory_limit was
         hit before DuckDB ever tried to spill), on-disk db file size
         (checked -- 77MB, nowhere near 2GB). This points to DuckDB
         itself retaining some per-query internal state (plan/prepared-
         statement caching, or buffer-manager pages) that neither
         CHECKPOINT nor connection close+reopen fully releases.
      4. Separately, DuckDB's range-join row-count ESTIMATE (used for
         query planning) was found to badly overestimate true matches on
         a small test chunk (2.3M estimated vs. 6,253 true rows), with
         the join's lower-bound predicate not pushed down to the Parquet
         scan filter (only applied in the join condition) -- consistent
         with the executor sizing output buffers off the inflated
         estimate, which broke specifically under COPY even though the
         identical query ran fine as a plain SELECT.

    THE ACTUAL FIX, addressing all four findings:
      - No bucket-equality key, no shifted-copy expansion. A plain
        two-sided range join (t.block_time BETWEEN c.event_ts-window AND
        c.event_ts+window, written as two >=/<= predicates). DuckDB 1.1+
        optimizes this shape into a real range-join/merge-join operator
        instead of nested-loop, as long as nothing else forces an
        equi-join -- verified against synthetic data shaped like this
        corpus before relying on it here.
      - Chunked by TIME RANGE (chunk_sec-wide chunks, default 1 hour) so
        each chunk's true in-window match count -- and therefore
        approx_quantile's per-group buffering -- is bounded by that
        chunk's own density, not the whole corpus. Each chunk loads only
        its own time slice (widened by +/-window_sec so boundary matches
        aren't missed), so no single query ever sees the full ~2M-row
        tx_meta_events table or the full ~300K-row create_event_ts table
        at once.
      - Each chunk runs in its OWN FRESH OS SUBPROCESS (idea3_chunk_worker.py),
        not an in-process loop -- per finding #3 above, this is the only
        approach verified in testing to fully reclaim memory between
        chunks rather than merely slowing its accumulation. A subprocess
        boundary guarantees OS-level teardown; nothing DuckDB retains
        internally survives the process exiting.
      - Each chunk's worker materializes its join+aggregation into a real
        table with CREATE TABLE ... AS before running COPY on it (see
        idea3_chunk_worker.py) -- per finding #4, so COPY only ever sizes
        off the materialized table's real row count, never the join's
        own inflated estimate.
      - This function (the orchestrator) spawns one worker subprocess per
        time chunk, waits for each to finish, then unions all chunk
        parquet files into the final idea3_fee_temperature table. A mint
        whose create event_ts falls near a chunk boundary is assigned to
        exactly one chunk (by its own event_ts, not duplicated across
        chunks) -- the WIDENED tx-side load in each worker is what
        guarantees that mint still sees all platform tx within its
        window even if some of those tx rows' block_time falls in an
        adjacent chunk.

    Still returns False (and prints why) rather than raising, if
    create_event_ts wasn't loaded or if tx_meta_events is missing a
    required column -- same "degrade gracefully" contract as before, so
    main() can still run #4/#5 regardless.

    Requires create_event_ts and tx_meta_events already loaded into
    `con` as DuckDB tables (same precondition as the old implementation).
    Needs its own out_dir to stage per-chunk parquet files and the
    downloaded local tx_meta_events parquet path; memory_limit_gb is
    passed through to each worker subprocess so a chunk's own connection
    respects the same budget as the parent script's --memory-limit-gb.
    """
    cols = con.execute("SELECT * FROM tx_meta_events LIMIT 0").fetchdf().columns.tolist()
    required = ["priority_fee", "compute_unit_price", "block_time"]
    missing = [c for c in required if c not in cols]
    if missing:
        print(f"[idea_3] SKIPPED -- tx_meta_events is missing column(s) {missing} "
              f"required for fee-temperature aggregation.")
        return False
    if "create_event_ts" not in [t[0] for t in con.execute("SHOW TABLES").fetchall()]:
        print("[idea_3] SKIPPED -- create_event_ts table not loaded (see "
              "load_create_event_ts warnings above).")
        return False

    chunk_dir = out_dir / "idea3_chunks"
    chunk_dir.mkdir(parents=True, exist_ok=True)
    worker_path = Path(__file__).resolve().parent / "idea3_chunk_worker.py"
    if not worker_path.exists():
        print(f"[idea_3] SKIPPED -- idea3_chunk_worker.py not found next to this "
              f"script (looked at {worker_path}). The chunked subprocess approach "
              f"needs this file; see module docstring RUN LOG fix #6.")
        return False

    # Stage both source tables to local parquet once, up front, so every
    # chunk worker subprocess reads from disk (fast, no DuckDB-to-DuckDB
    # IPC) rather than each spawning its own re-export of the same data.
    tx_stage_path = chunk_dir / "_tx_meta_events_staged.parquet"
    create_stage_path = chunk_dir / "_create_event_ts_staged.parquet"
    con.execute(f"""
        COPY (SELECT block_time, priority_fee, compute_unit_price FROM tx_meta_events)
        TO '{tx_stage_path}' (FORMAT PARQUET)
    """)
    con.execute(f"""
        COPY (SELECT mint, event_ts FROM create_event_ts)
        TO '{create_stage_path}' (FORMAT PARQUET)
    """)

    # Determine the overall time range to chunk across, from create_event_ts
    # (idea_3 only produces a row per mint that HAS a create event -- tx
    # outside any mint's +/-window never matters on its own).
    is_create_temporal = con.execute(f"""
        SELECT data_type FROM information_schema.columns
        WHERE table_name = 'create_event_ts' AND column_name = 'event_ts'
    """).fetchone()
    is_create_temporal = bool(is_create_temporal) and is_create_temporal[0].upper().startswith(("TIMESTAMP", "DATE"))
    create_time_expr = "epoch(event_ts)" if is_create_temporal else "event_ts"
    lo_ts, hi_ts = con.execute(
        f"SELECT MIN({create_time_expr}), MAX({create_time_expr}) FROM create_event_ts"
    ).fetchone()
    if lo_ts is None:
        print("[idea_3] SKIPPED -- create_event_ts has no rows.")
        return False

    n_chunks = max(1, int((hi_ts - lo_ts) // chunk_sec) + 1)
    # Chunks are independent (each reads its own time slice, writes its own
    # output file) -- run several worker subprocesses concurrently rather
    # than one at a time. Bounded by max_parallel_chunks (not unbounded
    # os.cpu_count()-style fan-out): each worker is itself memory_limit_gb
    # capped, but running too many at once would still let their COMBINED
    # RSS exceed the box's real available memory, defeating the whole
    # point of chunking in the first place. A small fixed pool (default 4)
    # overlaps each chunk's Python/DuckDB startup cost (confirmed in
    # testing to otherwise dominate runtime for chunks that are mostly
    # empty or light) against other chunks' actual query time, without
    # risking the aggregate-memory blowup a fully unbounded pool would.
    max_parallel_chunks = max(1, min(4, n_chunks))
    print(f"[idea_3] chunking time range [{lo_ts:.0f}, {hi_ts:.0f}] into "
          f"{n_chunks} chunk(s) of {chunk_sec}s each (+/-{window_sec}s widening "
          f"per chunk on the tx side), up to {max_parallel_chunks} subprocess(es) "
          f"concurrently -- see module docstring RUN LOG fix #6 for why "
          f"subprocess-per-chunk replaced the earlier bucketed-join and "
          f"in-process-reconnect approaches. Each worker is independently "
          f"capped at {memory_limit_gb}GB; aggregate peak across "
          f"{max_parallel_chunks} concurrent workers can reach roughly "
          f"{max_parallel_chunks * memory_limit_gb}GB in the worst case -- lower "
          f"max_parallel_chunks in idea_3_fee_temperature if that exceeds this "
          f"box's real available memory (check `free -h`).")

    def run_one_chunk(i: int):
        chunk_start = lo_ts + i * chunk_sec
        chunk_end = min(chunk_start + chunk_sec, hi_ts + 1)  # +1 so the last chunk's own max is inclusive
        chunk_out = chunk_dir / f"idea3_chunk_{i:05d}.parquet"
        cmd = [
            sys.executable, str(worker_path),
            "--tx-parquet", str(tx_stage_path),
            "--create-parquet", str(create_stage_path),
            "--chunk-start", str(chunk_start),
            "--chunk-end", str(chunk_end),
            "--window-sec", str(window_sec),
            "--memory-limit-gb", str(memory_limit_gb),
            "--out-parquet", str(chunk_out),
        ]
        t_chunk = time.time()
        result = subprocess.run(cmd, capture_output=True, text=True)
        return i, chunk_start, chunk_end, chunk_out, result, time.time() - t_chunk

    chunk_out_paths = []
    n_done = 0
    with ThreadPoolExecutor(max_workers=max_parallel_chunks) as pool:
        # ThreadPoolExecutor, not ProcessPoolExecutor: each task's real work
        # happens in its OWN subprocess via subprocess.run already, so the
        # pool here only needs to manage blocking wait/IO on those child
        # processes concurrently -- threads are sufficient and avoid a
        # process-pool-of-processes complication for no benefit.
        futures = {pool.submit(run_one_chunk, i): i for i in range(n_chunks)}
        for future in as_completed(futures):
            i, chunk_start, chunk_end, chunk_out, result, chunk_elapsed = future.result()
            n_done += 1
            if result.returncode != 0:
                print(f"[idea_3] WARNING: chunk {i+1}/{n_chunks} "
                      f"[{chunk_start:.0f}, {chunk_end:.0f}) failed "
                      f"(exit {result.returncode}) -- this chunk's mints will be "
                      f"MISSING from the final output, not silently wrong, but not "
                      f"complete either. stderr:\n{result.stderr[-2000:]}")
                continue
            # Relay the worker's own prints for visibility without duplicating
            # its logic -- same "show progress, don't hide it" discipline as the
            # rest of this script's per-chunk/per-file loops.
            if result.stdout.strip():
                print(f"  [chunk {i+1}/{n_chunks}, {n_done}/{n_chunks} done] "
                      f"{result.stdout.strip()}")
            chunk_out_paths.append(chunk_out)

    if not chunk_out_paths:
        print("[idea_3] SKIPPED -- no chunk completed successfully, nothing to union.")
        return False
    # Sort for deterministic ordering regardless of completion order under
    # concurrency -- doesn't affect correctness (the union below is order-
    # independent) but keeps chunk_out_paths reproducible across runs.
    chunk_out_paths.sort()

    # Union all chunk outputs into the final table. Each chunk file is
    # small (one chunk's worth of mints), so this union+read is cheap
    # compared to the per-chunk joins that produced them.
    file_list_sql = "[" + ", ".join(f"'{p}'" for p in chunk_out_paths) + "]"
    con.execute(f"""
        CREATE OR REPLACE TABLE idea3_fee_temperature AS
        SELECT * FROM read_parquet({file_list_sql})
        WHERE mint IS NOT NULL
    """)

    n = con.execute("SELECT COUNT(*) FROM idea3_fee_temperature").fetchone()[0]
    n_with_data = con.execute(
        "SELECT COUNT(*) FROM idea3_fee_temperature WHERE n_platform_tx_in_window > 0"
    ).fetchone()[0]
    n_create_total = con.execute("SELECT COUNT(*) FROM create_event_ts").fetchone()[0]
    coverage_pct = (n_with_data / n_create_total * 100) if n_create_total else 0.0
    print(f"[idea_3] {n:,} mints given a platform-fee-temperature window "
          f"(+/-{window_sec}s around their own create event_ts) across "
          f"{len(chunk_out_paths)}/{n_chunks} successful chunk(s); "
          f"{n_with_data:,} ({(n_with_data/n*100) if n else 0:.1f}% of windowed mints) "
          f"had >=1 platform tx in that window")
    print(f"[idea_3] COVERAGE: {n_with_data:,} / {n_create_total:,} "
          f"({coverage_pct:.1f}%) of ALL create_event_ts mints for this date_dir "
          f"have a non-empty fee-temperature window. If this is well under 100%, "
          f"it most likely means tx_meta_events itself doesn't cover this mint's "
          f"launch window -- check whether --union-all-txmeta-files (and dropping "
          f"--max-files, if set) is needed for full coverage; see module docstring "
          f"RUN LOG fix #2. (A coverage shortfall for a DIFFERENT reason -- a "
          f"failed chunk above -- would show as fewer total mints than "
          f"n_create_total instead of a low hit-rate within a full mint set; "
          f"check the per-chunk WARNINGs above to tell these apart.)")

    sample = con.execute("""
        SELECT mint, launch_time, n_platform_tx_in_window, median_priority_fee, median_cu_price
        FROM idea3_fee_temperature
        WHERE n_platform_tx_in_window > 0
        ORDER BY launch_time
        LIMIT 10
    """).fetchdf()
    print("[idea_3] sample rows (first 10 by launch_time):")
    print(sample.to_string(index=False))
    print("[idea_3] NOTE: this is the raw per-mint feature table, not yet joined to "
          "graduation outcome -- that correlation (does graduation odds depend on "
          "platform fee temperature at launch) is the idea's actual research question "
          "and is a separate analysis step once graduate_events is joined in.")

    # Clean up staged source parquet (chunk result files are left in place
    # under out_dir/idea3_chunks/ -- small, and useful to keep around if a
    # specific chunk needs re-inspecting after the fact).
    tx_stage_path.unlink(missing_ok=True)
    create_stage_path.unlink(missing_ok=True)

    return True



def diagnose_signer_distribution(con: duckdb.DuckDBPyConnection) -> None:
    """
    Percentile distribution of n_distinct_signers and tx_per_signer across
    idea4_instruction_fingerprint, run BEFORE the fixed 3/50 and 10/100/3
    thresholds are applied -- same discipline idea #8's diagnose_signers()
    used for --max-signers-per-mint. Print-only; doesn't change the
    thresholds itself, just makes them checkable against the real
    distribution instead of asserted as reasonable.
    """
    print("[idea_4] n_distinct_signers / tx_per_signer percentile distribution "
          "(all hashes, before threshold filtering):")
    row = con.execute("""
        SELECT
            approx_quantile(n_distinct_signers, 0.50) AS nds_p50,
            approx_quantile(n_distinct_signers, 0.90) AS nds_p90,
            approx_quantile(n_distinct_signers, 0.99) AS nds_p99,
            approx_quantile(tx_per_signer, 0.50) AS tps_p50,
            approx_quantile(tx_per_signer, 0.90) AS tps_p90,
            approx_quantile(tx_per_signer, 0.99) AS tps_p99
        FROM idea4_instruction_fingerprint
    """).fetchone()
    nds_p50, nds_p90, nds_p99, tps_p50, tps_p90, tps_p99 = row
    print(f"  n_distinct_signers: p50={nds_p50:.1f}  p90={nds_p90:.1f}  p99={nds_p99:.1f}")
    print(f"  tx_per_signer:      p50={tps_p50:.2f}  p90={tps_p90:.2f}  p99={tps_p99:.2f}")
    print("  -> Compare against the fixed cutoffs below (<=3 / >=50 for single-operator, "
          ">=10 / >=100 / >=3 for rotating-wallet). If p99 sits well below a cutoff, that "
          "cutoff is selecting an extreme tail, not a meaningful population boundary -- "
          "reconsider before trusting the candidate counts as final.")

# --------------------------------------------------------------------------- #
# Idea #4: instruction-sequence fingerprinting (Step 1 -- hash exact-match only)
# --------------------------------------------------------------------------- #

def diagnose_degenerate_signer_hashes(con: duckdb.DuckDBPyConnection, signer_col: str,
                                       top_n: int = 5) -> None:
    """
    RUN LOG fix #3 (see module docstring): the real run's top-2 hashes by
    volume (4d71f367..., 7b9ee150...) each showed n_tx=~149K with
    n_distinct_signers=1 -- flagged as worth checking whether first_signer
    is genuinely one wallet transacting at that volume, or a degenerate /
    placeholder value (e.g. a program-derived address, a null-like
    sentinel, or a value that happens to be constant for some whole
    transaction category) being miscounted as "one real signer" the same
    way is_atomic turned out to be null-for-a-whole-category rather than
    a real negative signal.

    For the top_n hashes by raw tx volume, this prints: the single most
    common first_signer value for that hash, what fraction of that hash's
    rows have that exact value, and (separately) what fraction are NULL.
    A hash that's ~100% one real-looking base58 wallet address with 0%
    null is consistent with genuine single-operator behavior. A hash
    that's ~100% a suspicious-looking constant (very short, all zeros,
    a known program ID, etc.) or has a nontrivial null rate is a sign
    first_signer isn't being populated the way idea_4's SQL assumes for
    that transaction category -- print-only, so this is a flag for
    manual follow-up, not an automatic reclassification.
    """
    print(f"[idea_4] degenerate-signer check on top {top_n} hashes by volume "
          f"(dominant first_signer value, its share of that hash's rows, and "
          f"null rate -- see diagnose_degenerate_signer_hashes docstring):")
    top_hashes = con.execute(f"""
        SELECT ix_iix_hash FROM idea4_instruction_fingerprint
        ORDER BY n_tx DESC LIMIT {top_n}
    """).fetchdf()["ix_iix_hash"].tolist()
    for h in top_hashes:
        row = con.execute(f"""
            SELECT
                {signer_col} AS dominant_signer,
                COUNT(*) AS n_with_this_signer,
                (SELECT COUNT(*) FROM tx_meta_events WHERE ix_iix_hash = ?) AS n_total,
                (SELECT COUNT(*) FROM tx_meta_events
                 WHERE ix_iix_hash = ? AND {signer_col} IS NULL) AS n_null
            FROM tx_meta_events
            WHERE ix_iix_hash = ?
            GROUP BY {signer_col}
            ORDER BY n_with_this_signer DESC
            LIMIT 1
        """, [h, h, h]).fetchone()
        if row is None:
            print(f"  {h}: no rows found (unexpected -- hash came from "
                  f"idea4_instruction_fingerprint itself)")
            continue
        dominant_signer, n_with_this_signer, n_total, n_null = row
        pct_dominant = (n_with_this_signer / n_total * 100) if n_total else 0.0
        pct_null = (n_null / n_total * 100) if n_total else 0.0
        print(f"  {h}: dominant first_signer={dominant_signer!r} covers "
              f"{n_with_this_signer:,}/{n_total:,} rows ({pct_dominant:.1f}%); "
              f"null rate {pct_null:.1f}%")
    print("  -> A dominant value that looks like a real base58 wallet address, "
          "with ~0% null, is consistent with genuine single-operator behavior. "
          "A suspicious-looking constant or a nontrivial null rate means "
          "first_signer may not be populated the way this idea's GROUP BY "
          "assumes for that hash's transaction category -- follow up manually "
          "(e.g. look up the address, check if it's a known program) before "
          "citing these as single-operator bot templates.")


def idea_4_instruction_fingerprint(con: duckdb.DuckDBPyConnection) -> bool:
    """
    GROUP BY ix_iix_hash, reporting n_tx and n_distinct_signers per hash.
    Two separate candidate categories printed, matching idea #7's
    (metadata-hosting) interpretive split in the research log, which this
    mirrors structurally:
      - LOW n_distinct_signers, HIGH n_tx: single operator running the
        same bot template repeatedly from (mostly) one or a few wallets.
      - HIGH n_distinct_signers, HIGH n_tx: same bot template, ROTATING
        wallets -- the case the backlog's #5 description calls out as
        "catches operators who rotate wallets specifically to evade
        behavioral detection", and the more interesting case for #32's
        entity-resolution goal, since it's invisible to simple
        wallet-level Jaccard.
    A hash with high n_tx AND high n_distinct_signers roughly proportional
    to n_tx (one signer per tx) is the pumpdev.io-style "shared tool many
    independent people use" pattern from idea #7's own interpretation --
    flagged the same way, not treated as a cartel signal.

    RUN LOG fix #3 (see module docstring): after the main GROUP BY, calls
    diagnose_degenerate_signer_hashes() on the top-N hashes by volume so a
    degenerate/placeholder first_signer value is distinguishable from
    genuine single-operator behavior before either gets cited.
    """
    cols = con.execute("SELECT * FROM tx_meta_events LIMIT 0").fetchdf().columns.tolist()
    if "ix_iix_hash" not in cols:
        print("[idea_4] SKIPPED -- tx_meta_events has no 'ix_iix_hash' column.")
        return False
    signer_col = "first_signer" if "first_signer" in cols else None
    if signer_col is None:
        print("[idea_4] WARNING -- no 'first_signer' column found; running hash GROUP BY "
              "without the distinct-signer breakdown (n_tx only). Check real column name.")
        con.execute("""
            CREATE OR REPLACE TABLE idea4_instruction_fingerprint AS
            SELECT ix_iix_hash, COUNT(*) AS n_tx
            FROM tx_meta_events
            WHERE ix_iix_hash IS NOT NULL
            GROUP BY ix_iix_hash
            ORDER BY n_tx DESC
        """)
    else:
        infra_list_sql = "[" + ", ".join(f"'{a}'" for a in KNOWN_PLATFORM_INFRA_SIGNERS) + "]"
        con.execute(f"""
            CREATE OR REPLACE TABLE idea4_instruction_fingerprint AS
            SELECT
                ix_iix_hash,
                COUNT(*) AS n_tx,
                COUNT(DISTINCT {signer_col}) AS n_distinct_signers,
                COUNT(*)::DOUBLE / NULLIF(COUNT(DISTINCT {signer_col}), 0) AS tx_per_signer
            FROM tx_meta_events
            WHERE ix_iix_hash IS NOT NULL
              AND ({signer_col} IS NULL OR {signer_col} NOT IN {infra_list_sql})
            GROUP BY ix_iix_hash
            ORDER BY n_tx DESC
        """)
        print(f"[idea_4] excluded {len(KNOWN_PLATFORM_INFRA_SIGNERS)} confirmed "
              f"platform-infra signer(s) from this GROUP BY before it ran -- see "
              f"KNOWN_PLATFORM_INFRA_SIGNERS. A row is dropped if its first_signer "
              f"matches one of these, which removes that infra signer's tx from "
              f"n_tx/n_distinct_signers/tx_per_signer for every hash it touched, "
              f"not just the top hashes already identified in the research log.")

    n = con.execute("SELECT COUNT(*) FROM idea4_instruction_fingerprint").fetchone()[0]
    print(f"[idea_4] {n:,} distinct ix_iix_hash values")

    top_by_volume = con.execute(
        "SELECT * FROM idea4_instruction_fingerprint ORDER BY n_tx DESC LIMIT 20"
    ).fetchdf()
    print("[idea_4] top 20 hashes by raw tx volume:")
    print(top_by_volume.to_string(index=False))

    if signer_col is not None:
        diagnose_signer_distribution(con)
        single_signer_high_vol = con.execute("""
            SELECT * FROM idea4_instruction_fingerprint
            WHERE n_distinct_signers <= 3 AND n_tx >= 50
            ORDER BY n_tx DESC LIMIT 20
        """).fetchdf()
        print(f"[idea_4] candidate single-operator templates "
              f"(<=3 distinct signers, >=50 tx): {len(single_signer_high_vol)} rows")
        if len(single_signer_high_vol):
            print(single_signer_high_vol.to_string(index=False))

        rotating_wallet = con.execute("""
            SELECT * FROM idea4_instruction_fingerprint
            WHERE n_distinct_signers >= 10 AND n_tx >= 100
              AND tx_per_signer >= 3
            ORDER BY n_tx DESC LIMIT 20
        """).fetchdf()
        print(f"[idea_4] candidate rotating-wallet-same-template "
              f"(>=10 distinct signers, >=100 tx, >=3 tx/signer average): "
              f"{len(rotating_wallet)} rows")
        if len(rotating_wallet):
            print(rotating_wallet.to_string(index=False))
            print("[idea_4] NOTE: thresholds above (3/50, 10/100/3) are first-pass, "
                  "not calibrated against this corpus's actual distribution -- same "
                  "caveat as idea #8's --max-signers-per-mint tuning history: look at "
                  "the full distribution (percentiles) before treating these cutoffs "
                  "as final, same way idea #8's diagnose_signers() function did.")

            # idea4_hash_membership: one row per (ix_iix_hash, first_signer) pair,
            # restricted to hashes that cleared EITHER candidate filter above
            # (single-operator OR rotating-wallet). This is the per-wallet
            # membership list idea4_instruction_fingerprint never persisted --
            # that table is hash-level only (n_tx/n_distinct_signers/tx_per_signer
            # per hash), with no row saying WHICH signers belong to which hash.
            # Deliberately bounded to the already-filtered candidate hashes, not
            # all n (5.99M+ at full scale) distinct hashes -- same cost discipline
            # as every other near-miss/candidate-only pattern in this script (see
            # bootstrap_group_stability's docstring for the same reasoning applied
            # to resampling). candidate_source records which filter a hash cleared
            # ('single_operator', 'rotating_wallet', or 'both' if it cleared both)
            # so a downstream comparison (idea4-vs-idea20, idea4-vs-idea21) can
            # separate or weight the two differently if it needs to, rather than
            # silently pooling two populations with different selection logic.
            candidate_hashes_sql = "[" + ", ".join(
                f"'{h}'" for h in set(single_signer_high_vol["ix_iix_hash"].tolist())
                                | set(rotating_wallet["ix_iix_hash"].tolist())
            ) + "]"
            con.execute(f"""
                CREATE OR REPLACE TABLE idea4_hash_membership AS
                SELECT
                    t.ix_iix_hash,
                    t.{signer_col} AS first_signer,
                    CASE
                        WHEN t.ix_iix_hash IN (SELECT ix_iix_hash FROM idea4_instruction_fingerprint
                                                WHERE ix_iix_hash IN {candidate_hashes_sql}
                                                  AND n_distinct_signers <= 3 AND n_tx >= 50)
                         AND t.ix_iix_hash IN (SELECT ix_iix_hash FROM idea4_instruction_fingerprint
                                                WHERE ix_iix_hash IN {candidate_hashes_sql}
                                                  AND n_distinct_signers >= 10 AND n_tx >= 100 AND tx_per_signer >= 3)
                        THEN 'both'
                        WHEN t.ix_iix_hash IN (SELECT ix_iix_hash FROM idea4_instruction_fingerprint
                                                WHERE ix_iix_hash IN {candidate_hashes_sql}
                                                  AND n_distinct_signers <= 3 AND n_tx >= 50)
                        THEN 'single_operator'
                        ELSE 'rotating_wallet'
                    END AS candidate_source,
                    COUNT(*) AS n_tx_this_pair
                FROM tx_meta_events t
                WHERE t.ix_iix_hash IN {candidate_hashes_sql}
                  AND t.{signer_col} IS NOT NULL
                  AND t.{signer_col} NOT IN {infra_list_sql}
                GROUP BY t.ix_iix_hash, t.{signer_col}
            """)
            n_membership = con.execute("SELECT COUNT(*) FROM idea4_hash_membership").fetchone()[0]
            n_membership_hashes = con.execute(
                "SELECT COUNT(DISTINCT ix_iix_hash) FROM idea4_hash_membership"
            ).fetchone()[0]
            print(f"[idea_4] idea4_hash_membership: {n_membership:,} (ix_iix_hash, first_signer) "
                  f"rows across {n_membership_hashes:,} candidate hashes -- this is the "
                  f"wallet-level membership table for idea4-vs-idea20/idea21 comparisons. "
                  f"Both KNOWN_PLATFORM_INFRA_SIGNERS entries are already excluded here, "
                  f"including the shape-only-confirmed second address -- see the WARNING "
                  f"printed above.")

            # RUN LOG fix #3: check the top hashes for a degenerate (rather than
        # genuinely single-operator) first_signer value before either this
        # print-out or the single_signer_high_vol table above gets cited.
        diagnose_degenerate_signer_hashes(con, signer_col)

        # RUN LOG fix #5: bootstrap-resample stability on both candidate
        # tables plus a bounded near-miss pool. See
        # run_bootstrap_stability_for_idea's docstring for why this is
        # safe at corpus scale (per-candidate cost, not per-row cost) and
        # bootstrap_group_stability's docstring for why it reports CIs on
        # continuous stats rather than a threshold-pass-rate.
        run_bootstrap_stability_for_idea(
            con, idea_label="idea_4",
            table="tx_meta_events", group_col="ix_iix_hash", counterparty_col=signer_col,
            candidate_tables={
                "single_operator": single_signer_high_vol["ix_iix_hash"].tolist(),
                "rotating_wallet": rotating_wallet["ix_iix_hash"].tolist(),
            },
            out_table_name="idea4_bootstrap_stability",
            n_resamples=N_BOOTSTRAP_RESAMPLES,
            near_miss_pool_size=NEAR_MISS_POOL_SIZE,
        )
    return True


# --------------------------------------------------------------------------- #
# Idea #5: tip-routing topology clustering
# --------------------------------------------------------------------------- #

def idea_5_tip_routing(con: duckdb.DuckDBPyConnection, hub_threshold: int) -> bool:
    """
    GROUP BY tip_wallet, with a TWO-STAGE exclusion pass so a public relay
    doesn't dominate the output the way unfiltered transfer_events hub
    wallets did before transfer_graph_combined.py's hub-threshold fix:

      Stage 1 (RUN LOG fix #4, new): exclude KNOWN_RELAY_TIP_ACCOUNTS by
      name -- a short, sourced allowlist of confirmed relay tip accounts
      (Jito's 8 canonical accounts, a confirmed subset of NextBlock's).
      This stage exists because fanout alone can't be trusted as a proxy
      for "is this a relay": a real run showed NextBlock's confirmed tip
      accounts sitting at fanout 28-36, comfortably BELOW the threshold=100
      default, meaning the fanout-only version of this function would
      have let a confirmed relay leak into the candidate-cartel output.

      Stage 2 (original): compute_fanout_hubs() on whatever's left,
      excluding anything else with fanout >= hub_threshold. This is the
      backstop for relays NOT in KNOWN_RELAY_TIP_ACCOUNTS (the allowlist
      is explicitly partial, see its own comment) -- it's unchanged from
      the original approach, just now applied AFTER the named exclusion
      rather than as the only exclusion.

    Run the diagnostic BEFORE excluding anything (same order as
    transfer_graph_combined.py: compute the fanout table first, print the
    threshold sweep, THEN decide/apply an exclusion) so the actual
    tip_wallet fanout distribution for this corpus is visible before any
    cutoff is chosen -- and so Stage 1's addresses are visible in the
    sweep too, which is how the fix #4 gap was originally found.
    """
    cols = con.execute("SELECT * FROM tx_meta_events LIMIT 0").fetchdf().columns.tolist()
    if "tip_wallet" not in cols:
        print("[idea_5] SKIPPED -- tx_meta_events has no 'tip_wallet' column.")
        return False
    signer_col = "first_signer" if "first_signer" in cols else None
    if signer_col is None:
        print("[idea_5] SKIPPED -- no 'first_signer' column found; tip-routing "
              "clustering needs a signer identity to cluster BY shared tip_wallet. "
              "Check real column name.")
        return False

    # Threshold sweep first, same shape as transfer_graph_combined.py's
    # printed hub-threshold diagnostic table (threshold=50/100/200/...) --
    # run before committing to a single --hub-threshold value. Includes
    # ALL tip_wallets (named-relay or not) so the sweep itself shows
    # where KNOWN_RELAY_TIP_ACCOUNTS entries actually fall.
    print("[idea_5] tip_wallet fanout threshold sweep (distinct first_signer "
          "per tip_wallet), ALL tip_wallets including known-relay addresses:")
    con.execute(f"""
        CREATE OR REPLACE TEMP TABLE _tip_fanout AS
        SELECT tip_wallet, COUNT(DISTINCT {signer_col}) AS fanout
        FROM tx_meta_events
        WHERE tip_wallet IS NOT NULL AND {signer_col} IS NOT NULL
        GROUP BY tip_wallet
    """)
    n_wallets_total = con.execute("SELECT COUNT(*) FROM _tip_fanout").fetchone()[0]
    for t in (10, 25, 50, 100, 200, 500, 1000):
        n_at = con.execute("SELECT COUNT(*) FROM _tip_fanout WHERE fanout >= ?", [t]).fetchone()[0]
        pct = (n_at / n_wallets_total * 100) if n_wallets_total else 0.0
        print(f"  threshold={t}: {n_at} tip_wallets ({pct:.2f}% of {n_wallets_total:,} total)")

    # RUN LOG fix #4, Stage 1: show exactly where the named allowlist
    # entries fall in this date_dir's own fanout distribution, so the
    # allowlist's necessity (vs. the threshold alone) stays visible and
    # checkable rather than asserted.
    known_list_sql = "[" + ", ".join(f"'{w}'" for w in KNOWN_RELAY_TIP_ACCOUNTS) + "]"
    known_in_data = con.execute(f"""
        SELECT tip_wallet, fanout FROM _tip_fanout
        WHERE tip_wallet IN {known_list_sql}
        ORDER BY fanout DESC
    """).fetchdf()
    if len(known_in_data):
        n_below_threshold = (known_in_data["fanout"] < hub_threshold).sum()
        print(f"[idea_5] {len(known_in_data)} KNOWN_RELAY_TIP_ACCOUNTS entries present "
              f"in this date_dir's tip_wallet data; {n_below_threshold} of them have "
              f"fanout BELOW the threshold={hub_threshold} cutoff (and would have "
              f"leaked into the candidate table as false positives under the "
              f"fanout-threshold-only approach):")
        print(known_in_data.to_string(index=False))
    else:
        print(f"[idea_5] none of the {len(KNOWN_RELAY_TIP_ACCOUNTS)} "
              f"KNOWN_RELAY_TIP_ACCOUNTS entries appear in this date_dir's "
              f"tip_wallet data (not necessarily a problem -- relay usage mix "
              f"can vary by date_dir).")

    # RUN LOG fix #4, Stage 2: fanout-threshold exclusion on whatever's
    # LEFT after the named exclusion -- unchanged logic from the original
    # compute_fanout_hubs() call, just computed over a table that's
    # already had the named allowlist removed, so its own threshold sweep
    # and hub list aren't dominated by addresses Stage 1 already handles.
    con.execute(f"""
        CREATE OR REPLACE TEMP TABLE _tx_meta_events_no_known_relay AS
        SELECT * FROM tx_meta_events WHERE tip_wallet NOT IN {known_list_sql}
    """)
    hub_tip_wallets = compute_fanout_hubs(con, "_tx_meta_events_no_known_relay", "tip_wallet",
                                           signer_col, hub_threshold)
    print(f"[idea_5] after excluding {len(known_in_data)} known-relay tip_wallets by name, "
          f"{len(hub_tip_wallets)} MORE tip_wallets hit fanout>={hub_threshold} -- excluded "
          f"as likely shared relay infra not yet in KNOWN_RELAY_TIP_ACCOUNTS. Cross-check "
          f"these against known public relay tip-account addresses (Jito, NextBlock, "
          f"Helius Sender, Astralane, ZeroSlot, BlockRazor, ZAN, etc.) before trusting "
          f"this exclusion, and consider adding confirmed ones to the allowlist (same "
          f"manual cross-check-against-known-programs step transfer_graph_combined.py "
          f"did for its top-20-by-fanout hub wallets).")
    if len(hub_tip_wallets):
        print("[idea_5] fanout-threshold-excluded tip_wallets (not in named allowlist):")
        for w in hub_tip_wallets[:20]:
            print(f"  {w}")

    matched_unconfirmed = [w for w in hub_tip_wallets if w in UNCONFIRMED_CANDIDATE_RELAY_ACCOUNTS]
    if matched_unconfirmed:
        print(f"[idea_5] of those {len(hub_tip_wallets)} fanout-excluded wallets, "
              f"{len(matched_unconfirmed)} match UNCONFIRMED_CANDIDATE_RELAY_ACCOUNTS "
              f"(presumed Astralane by 'astra' prefix, NOT yet source-confirmed -- "
              f"see relay_constants_patched.py docstring). These are still excluded "
              f"here purely by the fanout threshold, same as any other unnamed "
              f"high-fanout wallet -- this label does not change that. Confirm "
              f"against Astralane's own docs, then move confirmed entries into "
              f"KNOWN_RELAY_TIP_ACCOUNTS so they're excluded on the same sourced "
              f"basis as Jito/NextBlock/Helius Sender/Circular Fast, not just fanout:")
        for w in matched_unconfirmed:
            print(f"  {w}  [unconfirmed-candidate-relay]")

    all_excluded_sql = "[" + ", ".join(
        f"'{w}'" for w in (list(KNOWN_RELAY_TIP_ACCOUNTS) + list(hub_tip_wallets))
    ) + "]" if (KNOWN_RELAY_TIP_ACCOUNTS or hub_tip_wallets) else "[]"
    con.execute(f"""
        CREATE OR REPLACE TABLE idea5_tip_routing AS
        SELECT
            tip_wallet,
            COUNT(*) AS n_tx,
            COUNT(DISTINCT {signer_col}) AS n_distinct_signers,
            COUNT(*)::DOUBLE / NULLIF(COUNT(DISTINCT {signer_col}), 0) AS tx_per_signer
        FROM tx_meta_events
        WHERE tip_wallet IS NOT NULL AND {signer_col} IS NOT NULL
          AND tip_wallet NOT IN {all_excluded_sql}
        GROUP BY tip_wallet
        HAVING COUNT(DISTINCT {signer_col}) >= 2
        ORDER BY n_distinct_signers DESC
    """)
    con.execute("DROP TABLE IF EXISTS _tx_meta_events_no_known_relay")
    n = con.execute("SELECT COUNT(*) FROM idea5_tip_routing").fetchone()[0]
    print(f"[idea_5] {n:,} non-hub, non-named-relay tip_wallets shared by >=2 distinct "
          f"signers (post two-stage-exclusion candidate table)")

    top = con.execute(
        "SELECT * FROM idea5_tip_routing ORDER BY n_distinct_signers DESC LIMIT 20"
    ).fetchdf()
    print("[idea_5] top 20 tip_wallets by distinct-signer count:")
    print(top.to_string(index=False))
    print("[idea_5] a high n_distinct_signers here is the strongest single-signal "
          "'same operator, rotating wallets' candidate in this script's output -- "
          "per the backlog's own stated strength of this idea, it requires NO "
          "shared trading history between the signers, unlike Jaccard-on-trades "
          "(idea #8). Still a candidate list -- the two-stage exclusion above only "
          "removes KNOWN relays plus high-fanout ones, an unnamed lower-fanout relay "
          "could still be sitting in this table uncaught -- but as of RUN LOG fix #5 "
          "this table's own stability is now checked below, not left undone.")

    # RUN LOG fix #5: bootstrap-resample stability on idea5_tip_routing's
    # own candidates plus a bounded near-miss pool from the ORIGINAL
    # tx_meta_events table (not the known-relay-excluded temp view, which
    # no longer exists at this point -- near-misses should still be drawn
    # from the full tip_wallet population, same as idea5_tip_routing's own
    # exclusion logic already accounts for separately).
    candidate_tip_wallets = top["tip_wallet"].tolist() if len(top) else \
        con.execute("SELECT tip_wallet FROM idea5_tip_routing").fetchdf()["tip_wallet"].tolist()
    run_bootstrap_stability_for_idea(
        con, idea_label="idea_5",
        table="tx_meta_events", group_col="tip_wallet", counterparty_col=signer_col,
        candidate_tables={"tip_routing_candidate": candidate_tip_wallets},
        out_table_name="idea5_bootstrap_stability",
        n_resamples=N_BOOTSTRAP_RESAMPLES,
        near_miss_pool_size=NEAR_MISS_POOL_SIZE,
    )
    return True


# --------------------------------------------------------------------------- #
# main
# --------------------------------------------------------------------------- #

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--repo", type=str, default=DEFAULT_REPO,
                     help=f"HuggingFace dataset repo (default {DEFAULT_REPO}).")
    ap.add_argument("--date-dir", type=str, required=True,
                     help="Date partition to scan, e.g. 2026-09_d01-12.")
    ap.add_argument("--out-dir", type=str, default="./out", help="Output directory.")
    ap.add_argument("--memory-limit-gb", type=int, default=2,
                     help="DuckDB memory_limit in GB (default 2), used for the main "
                          "connection (idea_4/idea_5's GROUP BYs against the full "
                          "tx_meta_events table) AND passed through to each idea_3 "
                          "chunk's own subprocess connection (see --idea3-chunk-sec). "
                          "Earlier defaults of 3GB/4GB OOM'd on a 7.8GB-RAM/0-swap "
                          "box before approx_quantile replaced MEDIAN/quantile_cont "
                          "(module docstring RUN LOG fix #1) and before idea_3's "
                          "bucketed join was replaced with the chunked-subprocess "
                          "range join (RUN LOG fix #6) -- 2GB is appropriate post-fix "
                          "for both. With no swap, there's no cushion for a brief "
                          "spike past the limit, so this leaves headroom for the OS, "
                          "Python's own overhead, and whatever else is running. Lower "
                          "further on a smaller or more loaded box (also consider a "
                          "smaller --idea3-chunk-sec); raise it on a bigger one with "
                          "real free memory to spare -- check `free -h` first, this "
                          "default does NOT introspect your actual available memory. "
                          "NOTE: a multi-file load (--union-all-txmeta-files) hasn't "
                          "been profiled at this limit yet -- test with --max-files "
                          "on a small slice before assuming 2GB is still enough at "
                          "full 23-file scale.")
    ap.add_argument("--fee-window-sec", type=int, default=FEE_TEMPERATURE_WINDOW_SEC,
                     help=f"Idea #3's +/- window (seconds) around each mint's create "
                          f"event_ts for the platform-fee-temperature aggregation "
                          f"(default {FEE_TEMPERATURE_WINDOW_SEC}).")
    ap.add_argument("--idea3-chunk-sec", type=int, default=3600,
                     help="Idea #3's time-chunk width in seconds (default 3600 = "
                          "1 hour). Each chunk runs the fee-temperature range join "
                          "in its own subprocess -- see module docstring RUN LOG "
                          "fix #6 and idea_3_fee_temperature's own docstring for why "
                          "this replaced the earlier bucketed-join approach entirely. "
                          "Smaller chunks bound each subprocess's peak memory further "
                          "but add per-chunk startup overhead (new DuckDB connection, "
                          "new process); larger chunks are faster overall but raise "
                          "each chunk's own working set. 3600s is a reasonable "
                          "starting point for this corpus's density -- lower it if a "
                          "chunk still OOMs (the WARNING in idea_3's output will name "
                          "which chunk failed), raise it if runs are chunk-overhead-"
                          "bound rather than memory-bound.")
    ap.add_argument("--tip-hub-threshold", type=int, default=100,
                     help="Idea #5's fanout threshold (distinct signers per "
                          "tip_wallet) above which a tip_wallet NOT already in "
                          "KNOWN_RELAY_TIP_ACCOUNTS is excluded as likely shared "
                          "relay infra rather than a candidate cartel (default 100 "
                          "-- NOT derived from this corpus's actual distribution; "
                          "check the printed threshold sweep and adjust before "
                          "trusting the default). This threshold is now a BACKSTOP, "
                          "not the only exclusion mechanism -- see module docstring "
                          "RUN LOG fix #4: a confirmed-real relay (NextBlock) was "
                          "found sitting at fanout 28-36, below this default, which "
                          "is why KNOWN_RELAY_TIP_ACCOUNTS exists as a separate, "
                          "named exclusion stage that runs regardless of this value.")
    ap.add_argument("--union-all-txmeta-files", action="store_true",
                     help="Load and union txmeta files for the date_dir instead of "
                          "just the first (see load_txmeta_events's docstring for why "
                          "this isn't the default -- confirmed to leave ~94%% of "
                          "create_event_ts mints with no fee-temperature window, see "
                          "module docstring RUN LOG fix #2). Combine with --max-files "
                          "to test a smaller slice before committing to all files.")
    ap.add_argument("--max-files", type=int, default=None,
                     help="Only used with --union-all-txmeta-files: load at most this "
                          "many txmeta files (sorted order, first N) instead of all of "
                          "them. Lets the heavier multi-file path be verified at a "
                          "smaller scale (e.g. --max-files 3) before committing "
                          "memory/time to the full union, which is roughly 23x the "
                          "row count of the single-file default and hasn't itself "
                          "been memory-profiled yet. No effect without "
                          "--union-all-txmeta-files.")
    ap.add_argument("--skip-idea-3", action="store_true",
                     help="Skip idea #3 (fee temperature) -- useful if you only want "
                          "#4/#5's fingerprinting output and don't need create_events "
                          "downloaded/joined.")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.time()

    # File-backed connection + spill dir, same reasoning as
    # transfer_graph_combined.py's main(): tx_meta_events is a heavy table
    # and idea_3's windowed join can have a large intermediate working set
    # (every tx_meta_events row within window_sec of ANY mint's launch,
    # potentially many mints' windows overlapping on a busy period) --
    # an in-memory connection has nowhere to spill to under pressure.
    db_path = out_dir / "fee_fingerprint.duckdb"
    spill_dir = out_dir / "duckdb_spill"
    spill_dir.mkdir(parents=True, exist_ok=True)
    con = connect(str(db_path))
    con.execute("INSTALL httpfs; LOAD httpfs;")
    con.execute(f"SET memory_limit='{args.memory_limit_gb}GB'")
    con.execute(f"SET temp_directory='{spill_dir}'")
    print(f"[main] DuckDB file-backed at {db_path}, memory_limit={args.memory_limit_gb}GB, "
          f"spill dir {spill_dir}")

    print(f"[main] listing files for {args.repo} / {args.date_dir} ...")
    groups = list_day_files(args.repo, args.date_dir)
    for et, files in groups.items():
        print(f"  {et}: {len(files)} file(s)")

    print("[main] downloading txmeta file(s)...")
    _t_load_start = time.time()
    if args.union_all_txmeta_files:
        load_all_txmeta_files(con, args.repo, groups, max_files=args.max_files)
    else:
        if args.max_files is not None:
            print("[main] NOTE: --max-files has no effect without "
                  "--union-all-txmeta-files (single-file default already loads just 1).")
        load_txmeta_events(con, args.repo, groups)
    print(f"[main] TIMING: txmeta load took {time.time() - _t_load_start:.1f}s")

    if "tx_meta_events" not in [t[0] for t in con.execute("SHOW TABLES").fetchall()]:
        sys.exit("[main] ERROR: tx_meta_events did not load (see WARNING above) -- "
                  "nothing to run for #3/#4/#5, exiting.")

    print("[main] diagnosing column population rates before any GROUP BY...")
    _t_diag_start = time.time()
    diagnose_column_population(con)
    print(f"[main] TIMING: column population diagnostic took {time.time() - _t_diag_start:.1f}s")

    ran_idea_3 = False
    if not args.skip_idea_3:
        print("[main] loading create_events (mint -> event_ts) for idea_3's launch-time join...")
        _t_idea3_start = time.time()
        create_ts_df = load_create_event_ts(args.repo, groups)
        if create_ts_df is not None:
            con.register("create_event_ts_raw", create_ts_df)
            con.execute("CREATE OR REPLACE TABLE create_event_ts AS SELECT * FROM create_event_ts_raw")
        ran_idea_3 = idea_3_fee_temperature(
            con, args.fee_window_sec, out_dir=out_dir,
            memory_limit_gb=args.memory_limit_gb, chunk_sec=args.idea3_chunk_sec,
        )
        print(f"[main] TIMING: idea_3 (create_events load + bucketed join + aggregation) "
              f"took {time.time() - _t_idea3_start:.1f}s")
    else:
        print("[main] --skip-idea-3 passed, skipping fee-temperature idea")

    _t_idea4_start = time.time()
    ran_idea_4 = idea_4_instruction_fingerprint(con)
    print(f"[main] TIMING: idea_4 (incl. bootstrap stability) took {time.time() - _t_idea4_start:.1f}s")

    _t_idea5_start = time.time()
    ran_idea_5 = idea_5_tip_routing(con, args.tip_hub_threshold)
    print(f"[main] TIMING: idea_5 (incl. bootstrap stability) took {time.time() - _t_idea5_start:.1f}s")

    written = []
    if ran_idea_3:
        written.append("idea3_fee_temperature")
    if ran_idea_4:
        written.append("idea4_instruction_fingerprint")
        # RUN LOG fix #5: only written if the bootstrap step actually
        # produced a table (it's skipped with a print, not an exception,
        # if idea_4 found no candidates at all -- e.g. no first_signer
        # column -- so check existence rather than assume).
        if "idea4_bootstrap_stability" in [t[0] for t in con.execute("SHOW TABLES").fetchall()]:
            written.append("idea4_bootstrap_stability")
    if ran_idea_5:
        written.append("idea5_tip_routing")
        if "idea5_bootstrap_stability" in [t[0] for t in con.execute("SHOW TABLES").fetchall()]:
            written.append("idea5_bootstrap_stability")

    for table in written:
        con.execute(f"COPY {table} TO '{out_dir / (table + '.parquet')}' (FORMAT PARQUET)")

    print(f"[main] done in {time.time() - t0:.1f}s. Wrote: {written if written else '(nothing -- see SKIPPED warnings above)'}")
    print(f"[main] outputs in {out_dir}")


if __name__ == "__main__":
    main()
