#!/bin/bash
# queue_swap.sh -- section 19: waits for the download, checks all 121 files, then SW0 -> SW1 -> SW2 -> SW3 -> labels, one job at a time
cd .; O=out/swap_suite
until [ "$(grep -c '^exit' $O/download.log)" -ge 6 ]; do sleep 20; done
grep '^exit' $O/download.log; grep VERIFY $O/download.log; n=$(ls hf_cache/datasets--*/snapshots/*/p01*/*/swap/*.parquet | wc -l); echo "swap files $n"; if grep -q '^exit [1-9]' $O/download.log || [ "$n" -ne 121 ]; then echo "DOWNLOAD INCOMPLETE: stop"; exit 1; fi
for j in "sw0_manifest.py" "val11_blocks.py" "sw2_megabuy.py" "sw3_x4_blocks.py" "sw4_labels.py"; do echo "$(date -u +%T) start $j"; nice -n 10 venv/bin/python -I claims_suite/$j > $O/run_${j%.py}.log 2>&1; r=$?; echo "$(date -u +%T) exit $r $j"; [ $r -ne 0 ] && { tail -5 $O/run_${j%.py}.log; exit 1; }; done; echo QUEUE FINISHED
