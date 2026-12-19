#!/bin/bash
# 21.2 S1: val13 / val14 unmodified on the masked copies, pair mode X,X, blocks B07..B12
cd .; nice -n 15 venv/bin/python -W ignore mv/s1_stage.py > out/mv/run_s1_stage.log 2>&1 || { echo "stage failed"; exit 1; }
export SUITE_STAGE=$PWD/out/coverage/masked_stage SUITE_STAGE_TX=$PWD/out/coverage/masked_stage/txmeta SUITE_OUT_ROOT=$PWD/out/suite_masked_tx; mkdir -p $SUITE_OUT_ROOT
for s in val13_priority_fee val14_fingerprints; do for b in B07 B08 B09 B10 B11 B12; do t0=$(date +%s); nice -n 15 venv/bin/python -I claims_suite/run_blocks.py validation_diag/$s.py --pair $b,$b > $SUITE_OUT_ROOT/pair_${s}_$b.log 2>&1; echo "$s $b exit $? $(( $(date +%s)-t0 ))s"; done; done; echo QUEUE_DONE
