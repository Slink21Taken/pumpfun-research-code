#!/bin/sh
# Part IV confirmation, one job at a time
cd .; nice -n 10 venv/bin/python -W ignore newideas/i4_base.py B08 B09 B10 B11 B12 > out/newideas4/run_i4_conf.log 2>&1; echo "i4_base exit $?"
for s in s4_p6 s4_i2 s4_p12; do nice -n 10 venv/bin/python -W ignore newideas/$s.py conf > out/newideas4/run_$s.conf.log 2>&1; echo "$s exit $?"; done; echo CONF4 DONE
