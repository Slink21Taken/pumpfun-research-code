#!/bin/bash
# A1 / A2: frozen suite on creator := signer (extended_validation.txt 23.1); sequential, nice; scripts unmodified
cd .; export SUITE_STAGE=$PWD/out/recheck/flat SUITE_OUT_ROOT=$PWD/out/suite_launcher; mkdir -p $SUITE_OUT_ROOT
run() { t0=$(date +%s); "$@" ; echo "$? $(( $(date +%s)-t0 ))s :: $*" >> $SUITE_OUT_ROOT/queue.log; }
: > $SUITE_OUT_ROOT/queue.log
for s in val06_operator_decay_and_fees val10_timing_grad_nonswap; do run nice -n 10 venv/bin/python -I claims_suite/run_blocks.py validation_diag/$s.py > $SUITE_OUT_ROOT/blocks_$s.log 2>&1; done
for b in B07 B08 B09 B10 B11 B12; do run nice -n 10 venv/bin/python -I claims_suite/run_blocks.py validation_diag/val14_fingerprints.py --pair $b,$b > $SUITE_OUT_ROOT/pair_val14_$b.log 2>&1; done
echo SUITE_DONE >> $SUITE_OUT_ROOT/queue.log
# 12-h panel, #14 only
V=$(cat out/suite_panel12/valid_bins.txt); VC=$(echo $V | tr ' ' ','); mkdir -p out/suite_panel12_launcher
export SUITE_GRID=12h SUITE_OUT_ROOT=$PWD/out/suite_panel12_launcher
t0=$(date +%s); nice -n 10 venv/bin/python -I claims_suite/run_blocks.py validation_diag/val10_timing_grad_nonswap.py --blocks $VC > $SUITE_OUT_ROOT/blocks_val10.log 2>&1; echo "$? $(( $(date +%s)-t0 ))s panel" >> $PWD/out/suite_launcher/queue.log; echo ALL_DONE >> $PWD/out/suite_launcher/queue.log
