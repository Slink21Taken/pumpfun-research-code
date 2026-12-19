#!/bin/bash
# A4: #30, #31v (S0, tokens, event), prediction model with creator := signer.  ORIGINAL scripts, run from out/recheck/root (their paths are relative); hyper-parameters of the logged run (chosen_*.json copied).
P=.; until grep -q QUEUE_DONE $P/out/recheck/queue.log; do sleep 5; done
cd $P/out/recheck/root; S=$(ls -d $PWD/hf_cache/datasets--Slinky21--Pumpfun_v2_dataset/snapshots/*/p01_2026-08_to_2026-11); L=$P/out/recheck
run() { n=$1; shift; t0=$(date +%s); nice -n 10 $P/venv/bin/python -W ignore "$@" > $L/a4_$n.log 2>&1; echo "$? $(( $(date +%s)-t0 ))s $n"; }
run panel30 $P/idea30_panel.py --root $S; run fit30 $P/idea30_fit.py --root $S; run surv30 $P/idea30_survival.py
run s0_31 $P/idea31v_s0.py --root $S; run tokens31 $P/idea31v_tokens.py --root $S; run event31 $P/idea31v_event.py
run feat_pred $P/idea_pred_features.py --run; for c in primary mayhem; do run final_$c $P/idea_pred_run.py --stage final --cell $c --nboot 400; done
echo A4_DONE
