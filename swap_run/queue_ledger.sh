#!/bin/bash
# waits for the swap suite queue, then builds the curve side of the ledger (one heavy job beside the extract)
cd .; until grep -qE "QUEUE FINISHED|^[0-9:]+ exit [1-9]" out/swap_suite/queue.log; do sleep 15; done; mkdir -p out/swap_extract/ledger
nice -n 10 venv/bin/python -I swap_run/f1_ledger.py curve > out/swap_extract/ledger/run_curve.log 2>&1; echo "curve ledger exit $?"
