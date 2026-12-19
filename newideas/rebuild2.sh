#!/bin/sh
# rebuild after the mask correction (labels onward), then the discovery runs
cd .; PY="nice -n 10 venv/bin/python -W ignore"; A="B01 B02 B03 B04 B05 B07 B08 B09 B10 B11 B12"
$PY newideas/b2_labels.py $A && $PY newideas/b7_roles.py B02 B03 B04 B05 B07 B08 B09 B10 B11 B12 && $PY newideas/b8_exit.py $A && $PY newideas/b9_pool.py $A && echo REBUILD DONE && newideas/run_disc.sh > out/newideas/run_disc.log 2>&1; echo ALL DONE
