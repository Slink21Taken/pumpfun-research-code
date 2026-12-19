#!/bin/bash
# queue_master.sh -- section 20: runs the 19.3 items when their inputs exist; every job logs start, exit and error words to out/swap_run/master.log
cd .; O=out/swap_run; mkdir -p $O; M=$O/master.log
w() { until grep -qE "$2" "$1" 2>/dev/null; do sleep 10; done; }
j() { n=$1; shift; s=$(date -u +%T); nice -n 10 venv/bin/python -I "$@" > $O/run_$n.log 2>&1; r=$?; echo "$s -> $(date -u +%T) exit $r $n (error words $(grep -cE 'Traceback|OutOfMemory|Error:' $O/run_$n.log))" | tee -a $M; }
w out/swap_extract/x1_run.log "^FINISHED|Traceback"; j ie_if_ig swap_run/i_c_rest.py e f g; j ia swap_run/i_a_p1.py; j ih swap_run/i_c_rest.py h; j ledger_pool swap_run/f1_ledger.py pool
w out/swap_suite/queue.log "exit [0-9]+ sw2_megabuy.py"; j ic_ij swap_run/i_c_rest.py c j
j ib swap_run/i_b_winrate.py
w out/swap_extract/ledger/f1_ledger_curve.txt "^FINISHED"; echo "MASTER FINISHED" | tee -a $M
