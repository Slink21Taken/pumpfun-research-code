#!/bin/bash
# step 4 (continued after D59): 12-h panel on the 111 manifest-valid bins only, then val12 on B08..B12
cd .
run() { t0=$(date +%s); "$@"; echo "$* -> exit $? $(( $(date +%s)-t0 ))s"; }
V=$(cat out/suite_panel12/valid_bins.txt); VC=$(echo $V | tr ' ' ',')
export SUITE_GRID=12h SUITE_OUT_ROOT=./out/suite_panel12
run nice -n 10 venv/bin/python -I claims_suite/run_blocks.py validation_diag/val10_timing_grad_nonswap.py --blocks $VC > $SUITE_OUT_ROOT/blocks_val10.log 2>&1
set -- $V
while [ $# -gt 0 ]; do a=$1; b=${2:-$1}; run nice -n 10 venv/bin/python -I claims_suite/run_blocks.py validation_diag/val01_base_rates.py --pair $a,$b > $SUITE_OUT_ROOT/pair_val01_${a}_${b}.log 2>&1; shift; [ $# -gt 0 ] && shift; done
unset SUITE_GRID SUITE_OUT_ROOT
echo PANEL_DONE
mkdir -p out/suite/blocks_val12
for b in B08 B09 B10 B11 B12; do run nice -n 10 venv/bin/python -I claims_suite/val12_blocks.py $b > out/suite/blocks_val12/run_$b.log 2>&1; done
echo QUEUE_DONE
