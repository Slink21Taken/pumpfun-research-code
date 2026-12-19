#!/bin/bash
# val13 / val14 hard-code the labels AUG / OCT: run once per txmeta block X with AUG := X and OCT := X (pair mode X,X); blocks with txmeta: B06..B12.
cd .
for s in val14_fingerprints; do
  for b in B06 B07 B08 B09 B10 B11 B12; do
    t0=$(date +%s); nice -n 10 venv/bin/python -I claims_suite/run_blocks.py validation_diag/$s.py --pair $b,$b > out/suite/pair_${s}_${b}_${b}.log 2>&1; rc=$?
    echo "=== $s $b exit $rc after $(( $(date +%s) - t0 )) s; warnings: $(grep -c 'Traceback\|Error' out/suite/pair_${s}_${b}_${b}.log)"
  done
done
echo "=== txmeta pairs finished $(date -u +%H:%M:%S)"
