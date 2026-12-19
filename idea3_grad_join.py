#!/usr/bin/env python3
"""
idea3_graduation_join.py

Backlog idea #3's ACTUAL research question (not yet answered by
fee_fingerprint_combined.py's idea_3_fee_temperature output, which is
only the per-mint feature table -- see that module's own docstring and
RUN LOG, and idea_3's own printed NOTE: "this is the raw per-mint
feature table, not yet joined to graduation outcome -- that correlation
... is a separate analysis step").

QUESTION: does a token's graduation odds depend on platform-wide fee
"temperature" at the moment it launched, independent of the token's own
features? i.e. is launching into a high-congestion/high-fee moment on
the platform itself predictive of (or correlated with) whether a token
later graduates -- a confound the old corpus had no way to measure.

WHY A SEPARATE SCRIPT, not a new flag on fee_fingerprint_combined.py:
this join needs graduate_events, which fee_fingerprint_combined.py
deliberately does NOT load (its docstring explains the combined script
only reads tx_meta_events, plus create_events for idea_3's own launch-
time window -- see "Why these three combine cleanly"). Loading
graduate_events there would break that script's own stated scope
discipline. This script instead reads idea_3's ALREADY-WRITTEN output
parquet (out/idea3_fee_temperature.parquet) as its input -- cheap,
since that table is already a small per-mint aggregate (one row per
mint, not per-transaction), not a re-scan of tx_meta_events.

DATA ACCESS: graduate_events is a small reference table (one row per
graduated mint), same tier as create_events -- loaded via
HfFileSystem + pyarrow column-pruned read, same pattern
load_create_event_ts already uses in fee_fingerprint_combined.py, and
unioned across ALL files for the date_dir (not just the first) for the
exact same reason create_events needed that fix (RUN LOG fix #2 in that
script) -- a single-file default would silently undercount graduations
the same way it undercounted mints.

METHODOLOGY NOTES (apply the backlog's own stated discipline, per
pumpfun_research_ideas.md's "General discipline" section):
  1. This is an OBSERVATIONAL correlation, not a causal claim. Idea #3's
     own description frames this as a CONFOUND to control for, not a
     standalone causal finding -- report it as "associated with," never
     "causes."
  2. Idea #11's own resolved-negative finding (tx_index vs
     compute_unit_price correlation ~0.001) calibrates how much weight
     fee-based features deserve generally in this corpus -- that result
     doesn't invalidate idea #3 (a different claim: platform-wide
     congestion at launch, not within-slot ordering), but it's a reason
     to report any correlation found here with real skepticism rather
     than treating a positive result as automatically meaningful.
  3. Per the backlog's Benjamini-Hochberg note: if this script's output
     is used alongside other regime/fee-related comparisons (idea #9,
     the regime-break scan), correct across them before citing
     significance -- this script reports raw correlation/comparison
     statistics only, it does NOT do multiple-comparison correction
     itself (nothing here currently tests more than one hypothesis, so
     there is nothing to correct for YET -- but don't bolt on more
     sub-comparisons later without adding that correction).

Usage:
    python3 idea3_graduation_join.py \\
        --date-dir 2026-09_d01-12 \\
        --fee-temp-parquet out/idea3_fee_temperature.parquet \\
        --out-dir out

Outputs:
    out/idea3_graduation_join.parquet -- one row per mint in the
      fee-temperature table, with an added is_graduated boolean and
      (if graduated) time_to_graduation_sec.
    Printed: group-level comparison (graduated vs not) on
      median_priority_fee / median_cu_price / n_platform_tx_in_window,
      plus a point-biserial correlation between is_graduated and each
      fee-temperature stat.
"""

import argparse
import sys

import duckdb


GRADUATE_COLUMNS = ["mint", "event_ts"]  # launch-time join only needs mint + when-graduated


def load_graduate_event_ts(repo_id: str, date_dir: str) -> "pd.DataFrame | None":
    """
    Small reference table, same pattern as fee_fingerprint_combined.py's
    load_create_event_ts: unions ALL graduate files for the date_dir (not
    just the first), for the same reason that function gives -- a
    single-file default silently undercounts.
    """
    import pandas as pd
    import pyarrow.parquet as pq
    from huggingface_hub import HfApi, HfFileSystem

    api = HfApi()
    all_files = api.list_repo_files(repo_id, repo_type="dataset")
    matched = [f for f in all_files if f"/{date_dir}/" in f]
    graduate_files = sorted(
        f for f in matched if f.rsplit("/", 1)[-1].startswith("graduate_")
    )
    if not graduate_files:
        print(f"[load_graduate_event_ts] WARNING: no graduate_*.parquet file for "
              f"{date_dir} -- cannot run the graduation join.")
        return None

    fs = HfFileSystem()
    dfs = []
    for rep in graduate_files:
        with fs.open(f"datasets/{repo_id}/{rep}", "rb") as f:
            pf = pq.ParquetFile(f)
            available = set(pf.schema_arrow.names)
            use_cols = [c for c in GRADUATE_COLUMNS if c in available]
            if not use_cols:
                print(f"[load_graduate_event_ts] WARNING: none of {GRADUATE_COLUMNS} "
                      f"found in {rep}; available: {sorted(available)}")
                continue
            table = pf.read(columns=use_cols)
        dfs.append(table.to_pandas())

    if not dfs:
        return None

    full_df = pd.concat(dfs, ignore_index=True)
    full_df = full_df.dropna(subset=["mint"]).drop_duplicates(subset=["mint"])
    full_df = full_df.rename(columns={"event_ts": "graduate_event_ts"})
    print(f"[load_graduate_event_ts] {len(full_df):,} mint->graduate_event_ts rows "
          f"loaded from {len(dfs)} graduate file(s)")
    return full_df


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                  formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--date-dir", required=True)
    ap.add_argument("--repo-id", default="Slinky21/Pumpfun_v2_dataset")
    ap.add_argument("--fee-temp-parquet", required=True,
                     help="Path to idea_3_fee_temperature's already-written output "
                          "(e.g. out/idea3_fee_temperature.parquet).")
    ap.add_argument("--out-dir", default="out")
    args = ap.parse_args()

    graduate_df = load_graduate_event_ts(args.repo_id, args.date_dir)
    if graduate_df is None:
        sys.exit("Cannot proceed without graduate_events -- see warning above.")

    con = duckdb.connect()
    con.register("graduate_events_small", graduate_df)
    con.execute(f"""
        CREATE OR REPLACE TABLE fee_temp AS
        SELECT * FROM read_parquet('{args.fee_temp_parquet}')
    """)

    n_fee_temp = con.execute("SELECT COUNT(*) FROM fee_temp").fetchone()[0]
    print(f"[idea3_graduation_join] {n_fee_temp:,} mints in the fee-temperature table")

    # LEFT JOIN: every mint from the fee-temperature table is kept;
    # is_graduated is TRUE only if a matching graduate_events row exists.
    # This is the correct direction -- most launched tokens never
    # graduate, and that's the comparison group idea_3 actually needs
    # (graduated vs never-graduated), not an inner join that would
    # silently drop every non-graduating mint.
    con.execute("""
        CREATE OR REPLACE TABLE idea3_graduation_join AS
        SELECT
            f.*,
            g.graduate_event_ts IS NOT NULL AS is_graduated,
            CASE WHEN g.graduate_event_ts IS NOT NULL
                 THEN epoch(g.graduate_event_ts) - epoch(f.launch_time)
                 ELSE NULL
            END AS time_to_graduation_sec
        FROM fee_temp f
        LEFT JOIN graduate_events_small g USING (mint)
    """)

    n_graduated = con.execute(
        "SELECT COUNT(*) FROM idea3_graduation_join WHERE is_graduated"
    ).fetchone()[0]
    grad_rate = n_graduated / n_fee_temp * 100 if n_fee_temp else 0
    print(f"[idea3_graduation_join] {n_graduated:,} / {n_fee_temp:,} mints "
          f"({grad_rate:.2f}%) graduated, among mints that HAD a fee-temperature "
          f"window (i.e. this rate is conditional on idea_3's own ~95% coverage -- "
          f"see fee_fingerprint_combined.py's idea_3 COVERAGE line for that caveat).")

    # Negative control / sanity check before trusting any comparison:
    # time_to_graduation_sec should be >= 0 for every graduated row (a
    # mint can't graduate before it launches). A negative value here
    # would mean a mint/launch_time mismatch somewhere upstream, not a
    # real finding -- check before trusting anything else.
    n_negative_ttg = con.execute("""
        SELECT COUNT(*) FROM idea3_graduation_join
        WHERE is_graduated AND time_to_graduation_sec < 0
    """).fetchone()[0]
    if n_negative_ttg:
        print(f"[idea3_graduation_join] WARNING: {n_negative_ttg} graduated mints show "
              f"NEGATIVE time_to_graduation_sec -- this indicates a mint/launch_time "
              f"mismatch upstream (duplicate mint across date_dirs? a bad join key?). "
              f"Investigate before trusting the comparison below; these rows are NOT "
              f"excluded automatically, so the stats below may be contaminated until "
              f"this is resolved.")

    print("\n[idea3_graduation_join] group comparison (graduated vs not), per fee-temp stat:")
    comparison = con.execute("""
        SELECT
            is_graduated,
            COUNT(*) AS n_mints,
            approx_quantile(median_priority_fee, 0.5) AS median_of_median_priority_fee,
            approx_quantile(median_cu_price, 0.5) AS median_of_median_cu_price,
            approx_quantile(n_platform_tx_in_window, 0.5) AS median_n_platform_tx_in_window
        FROM idea3_graduation_join
        GROUP BY is_graduated
    """).fetchdf()
    print(comparison.to_string(index=False))

    # Point-biserial correlation (equivalent to Pearson with a 0/1
    # variable) between is_graduated and each fee-temperature stat --
    # same cheap/robust approach idea #11 already used for its own
    # calibration check (tx_index vs compute_unit_price), applied here
    # to the actual research question instead of a calibration input.
    print("\n[idea3_graduation_join] point-biserial correlation (is_graduated vs. fee-temp stats):")
    for col in ["median_priority_fee", "median_cu_price", "n_platform_tx_in_window"]:
        corr = con.execute(f"""
            SELECT corr(CAST(is_graduated AS DOUBLE), {col})
            FROM idea3_graduation_join
            WHERE {col} IS NOT NULL
        """).fetchone()[0]
        print(f"  corr(is_graduated, {col}) = {corr:.6f}" if corr is not None
              else f"  corr(is_graduated, {col}) = NULL (insufficient data)")

    print("\n[idea3_graduation_join] REMINDER: these are observational associations, not "
          "causal claims. Idea #3 frames platform-wide fee temperature as a CONFOUND to "
          "control for, not a standalone causal story -- and idea #11's own resolved-"
          "negative calibration (tx_index vs fee correlation ~0.001) is a reason to treat "
          "any small correlation found here with real skepticism before citing it.")

    out_path = f"{args.out_dir}/idea3_graduation_join.parquet"
    con.execute(f"COPY idea3_graduation_join TO '{out_path}' (FORMAT PARQUET)")
    print(f"\n[idea3_graduation_join] wrote {out_path}")


if __name__ == "__main__":
    main()
