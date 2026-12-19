#!/bin/bash
# setup_clean_room.sh -- creates a NEW, EMPTY directory for a blind rebuild of 13 claims (40 values).
# Usage, from the repository root:  bash replication_kit/setup_clean_room.sh /path/to/new_directory
# It links the downloaded raw files as data/<date_dir>/<table>/*.parquet and copies README.md and CLAIM_SPECS.md.  No code and no results are copied.
set -euo pipefail
KIT="$(cd "$(dirname "$0")" && pwd)"; DEST="${1:?give a new directory}"; ROOT="$(cd "$KIT/.." && pwd)"
[ -e "$DEST" ] && { echo "ERROR: $DEST already exists; choose a new directory" >&2; exit 1; }
mkdir -p "$DEST/data" "$DEST/code"; n=0
for base in "$ROOT"/hf_cache/datasets--*/snapshots/*/p01_2026-08_to_2026-11; do
  for t in create graduate trade txmeta swap; do
    for f in "$base"/*/"$t"/*.parquet; do
      [ -e "$f" ] || continue; dd="$(basename "$(dirname "$(dirname "$f")")")"
      if [ "$t" = swap ] && [ "$dd" != 2026-09_d01-12 ]; then continue; fi
      mkdir -p "$DEST/data/$dd/$t"; ln -s "$f" "$DEST/data/$dd/$t/"; n=$((n+1))
    done
  done
done
cp "$KIT/README.md" "$KIT/CLAIM_SPECS.md" "$DEST/"
echo "created $DEST with $n raw-file links.  Follow README.md there."
