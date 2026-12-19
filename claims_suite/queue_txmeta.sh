#!/bin/bash
# Round 5 Part 2: txmeta-dependent original scripts on SEP + the blocks that have txmeta (B06..B12 = 2026-09-03 -> 10-08), nice, 4 GB / 3 threads.
cd .
for s in val13_priority_fee val14_fingerprints; do
  t0=$(date +%s); echo "=== $s start $(date -u +%H:%M:%S)"
  nice -n 10 venv/bin/python -I claims_suite/run_blocks.py validation_diag/$s.py --blocks SEP,B06,B07,B08,B09,B10,B11,B12 > out/suite/blocks_$s.log 2>&1; rc=$?
  echo "=== $s exit $rc after $(( $(date +%s) - t0 )) s; warnings: $(grep -c 'Traceback\|Error\|WARNING' out/suite/blocks_$s.log)"
done
echo "=== queue finished $(date -u +%H:%M:%S)"
