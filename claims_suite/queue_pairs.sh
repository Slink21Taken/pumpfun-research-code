#!/bin/bash
# Pair mode: scripts with hard-coded SEP/AUG/OCT columns, 6 runs each (AUG := odd block, OCT := next block) covering B01..B12.
cd .
for s in "$@"; do
  for pr in B01,B02 B03,B04 B05,B06 B07,B08 B09,B10 B11,B12; do
    t0=$(date +%s); nice -n 10 venv/bin/python -I claims_suite/run_blocks.py validation_diag/$s.py --pair $pr > out/suite/pair_${s}_${pr/,/_}.log 2>&1; rc=$?
    echo "=== $s $pr exit $rc after $(( $(date +%s) - t0 )) s; warnings: $(grep -c 'Traceback\|Error' out/suite/pair_${s}_${pr/,/_}.log)"
  done
done
echo "=== pairs finished $(date -u +%H:%M:%S)"
