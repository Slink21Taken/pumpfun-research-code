#!/bin/sh
# rebuild of all derived tables after the boost-vault correction; one job at a time
cd .; PY="nice -n 10 venv/bin/python -W ignore"; A="B01 B02 B03 B04 B05 B07 B08 B09 B10 B11 B12"
$PY newideas/b1_pos.py $A && $PY newideas/b2_labels.py $A && $PY newideas/b6_follow.py B08 B09 B10 B11 B12 && $PY newideas/b7_roles.py B02 B03 B04 B05 B07 B08 B09 B10 B11 B12 && $PY newideas/b8_exit.py $A && $PY newideas/b10_swarm.py $A && echo REBUILD DONE
