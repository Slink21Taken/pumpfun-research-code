#!/bin/bash
# section 15 step 4 + masked extension (extended_validation.txt 2026-12-09 07:28 declaration); sequential, nice; ONE DuckDB job at a time in this queue
cd .
run() { t0=$(date +%s); "$@"; echo "$* -> exit $? $(( $(date +%s)-t0 ))s"; }
# (a) masked extension
export SUITE_STAGE=./out/coverage/masked_stage SUITE_OUT_ROOT=./out/suite_masked
for s in val04_concentration_agent val05_simpson_strata; do run nice -n 10 venv/bin/python -I claims_suite/run_blocks.py validation_diag/$s.py --blocks B04,B07,B08,B09 > $SUITE_OUT_ROOT/blocks_$s.log 2>&1; done
for s in val02_winrate_edge val07_pair_persistence; do for p in B07,B08 B09,B04; do run nice -n 10 venv/bin/python -I claims_suite/run_blocks.py validation_diag/$s.py --pair $p > $SUITE_OUT_ROOT/pair_${s}_${p/,/_}.log 2>&1; done; done
unset SUITE_STAGE
echo MASKED_EXT_DONE
# (d) 12-h panel
export SUITE_GRID=12h SUITE_OUT_ROOT=./out/suite_panel12; mkdir -p $SUITE_OUT_ROOT
run nice -n 10 venv/bin/python -I claims_suite/run_blocks.py validation_diag/val10_timing_grad_nonswap.py > $SUITE_OUT_ROOT/blocks_val10.log 2>&1
for i in $(seq 1 2 119); do a=$(printf "H%03d" $i); b=$(printf "H%03d" $((i+1))); run nice -n 10 venv/bin/python -I claims_suite/run_blocks.py validation_diag/val01_base_rates.py --pair $a,$b > $SUITE_OUT_ROOT/pair_val01_${a}_${b}.log 2>&1; done
unset SUITE_GRID SUITE_OUT_ROOT
echo PANEL_DONE
# (c) val12 on B08..B12
mkdir -p out/suite/blocks_val12
for b in B08 B09 B10 B11 B12; do run nice -n 10 venv/bin/python -I claims_suite/val12_blocks.py $b > out/suite/blocks_val12/run_$b.log 2>&1; done
echo QUEUE_DONE
