#!/bin/bash
# Round 5 Part 2: original light-table validation scripts on SEP + 12 five-day blocks, sequential inside this queue (4 GB / 3 threads each), nice.
cd .
for s in val10_timing_grad_nonswap val01_base_rates val06_operator_decay_and_fees val08_mayhem_seed_cranks val04_concentration_agent val07_pair_persistence val05_simpson_strata val02_winrate_edge; do
  t0=$(date +%s); echo "=== $s start $(date -u +%H:%M:%S)"
  nice -n 10 venv/bin/python -I claims_suite/run_blocks.py validation_diag/$s.py > out/suite/blocks_$s.log 2>&1; rc=$?
  echo "=== $s exit $rc after $(( $(date +%s) - t0 )) s; warnings: $(grep -c 'Traceback\|Error\|WARNING' out/suite/blocks_$s.log)"
done
echo "=== queue finished $(date -u +%H:%M:%S)"
