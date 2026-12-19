#!/bin/sh
# all studies on the discovery blocks (B01-B05, B07), one at a time
cd .; for s in s_p11 s_i10 s_p14 s_p15 s_p7 s_p1 s_p2 s_p8 s_p13 s_i6; do nice -n 10 venv/bin/python -W ignore newideas/$s.py disc > out/newideas/run_$s.disc.log 2>&1; echo "$s exit $?"; done; echo DISC DONE
