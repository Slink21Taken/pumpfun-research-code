#!/bin/bash
# after the win-rate runs: label them, then S3, C14/C29 and the txmeta to-dos, one at a time
cd .; while ! grep -q "^exit B08 " out/mv/run_mv2.log; do sleep 5; done
r() { t0=$(date +%s); nice -n 15 venv/bin/python -W ignore "$@" > out/mv/run_$(basename $1 .py)_${2:-x}.log 2>&1; echo "$* exit $? $(( $(date +%s)-t0 ))s"; }
r mv/mv3_report.py; r mv/s3_meteora.py; for p in c11 c17 c18 c19 c34; do r mv/td3_rest.py $p; done
while ! grep -q "QUEUE_DONE" out/mv/queue_s1.log; do sleep 5; done; echo ALL_DONE
