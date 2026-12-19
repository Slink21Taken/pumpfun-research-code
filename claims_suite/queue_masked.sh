#!/bin/bash
# step 1D masked sensitivity reruns (extended_validation.txt section 12, 2026-12-09 07:19 declaration); sequential, nice, launcher env overrides only
cd .
export SUITE_STAGE=./out/coverage/masked_stage SUITE_OUT_ROOT=./out/suite_masked
mkdir -p $SUITE_OUT_ROOT
for s in val10_timing_grad_nonswap val08_mayhem_seed_cranks val06_operator_decay_and_fees; do
  t0=$(date +%s); nice -n 10 venv/bin/python -I claims_suite/run_blocks.py validation_diag/$s.py --blocks B04,B07,B08,B09 > $SUITE_OUT_ROOT/blocks_$s.log 2>&1; echo "$s exit $? $(( $(date +%s)-t0 ))s"
done
for p in B07,B08 B09,B04; do
  t0=$(date +%s); nice -n 10 venv/bin/python -I claims_suite/run_blocks.py validation_diag/val01_base_rates.py --pair $p > $SUITE_OUT_ROOT/pair_val01_${p/,/_}.log 2>&1; echo "val01 $p exit $? $(( $(date +%s)-t0 ))s"
done
echo QUEUE_DONE
