#!/bin/bash
cd .; until grep -q A4_DONE out/recheck/a4.log; do sleep 5; done
for b in B08 B09 B10 B11 B12; do t0=$(date +%s); nice -n 10 venv/bin/python -W ignore recheck/a5_val12.py $b > out/recheck/a5_val12_$b.log 2>&1; echo "$? $(( $(date +%s)-t0 ))s $b"; done; echo A5_DONE
