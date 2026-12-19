#!/bin/bash
# remaining jobs of section 23, one at a time, after the suite
cd .; until grep -q ALL_DONE out/suite_launcher/queue.log; do sleep 5; done
run() { t0=$(date +%s); nice -n 10 venv/bin/python -W ignore "$@" > out/recheck/run_$(basename $1 .py)_${2:-all}.log 2>&1; echo "$? $(( $(date +%s)-t0 ))s $*"; }
for p in mv0 td1 c14 c17 td2 y2; do run recheck/a3_older.py $p; done
run recheck/b0_noboost.py; run recheck/b1_sw1_sw2.py; for p in y2 f g h; do run recheck/b2_older.py $p; done
echo QUEUE_DONE
