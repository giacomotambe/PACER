#!/bin/bash
# v48b (rev. 2026-11-23): controllo sui contatti in moto sotto stress. Come v48 stress "none" ma senza
# l'uscita dal livelock (PACER_ESTOP_ESCAPE=0); restano criterio d_stay e rotazione sul posto.
PY=${PY:-C:/Users/Giacomo/.venvs/pacer/Scripts/python}; [ -x "$PY" ] || PY=python   # fuori dal PC Windows: attivare prima il venv
export PACER_ROBOT_A=2 PACER_ROBOT_B=3 PACER_GROUP=dist PACER_ESTOP=cv PACER_ACCEL=1 PACER_MPC=v2 PACER_VLIM=0 PACER_ESTOP_APED=0.0 PACER_SOCIAL=0 PACER_SOFT=1 PACER_W_SLACK=1000 PACER_PREV_FALLBACK=1 PACER_N_MPC=6 PACER_W_HEAD=0.3 PACER_ALPHA_LONG=0.1 PACER_SCORE_LOG=1
export PACER_ALPHA_FAR=0.1 PACER_ESTOP_AWAY=1 PACER_ESTOP_ESCAPE=0
for S in crossing sidewalk open; do
  if [ $S = open ]; then DT=shyB; L=1; else DT=shyB_$S; L=4; fi
  PACER_ERRATIC=0.05 PACER_COLL_LOG=1 PACER_SCENE=$S PACER_LAPS=$L PACER_DCAL=$DT \
     $PY run_benchmark.py --methods mfbet --episodes 20 --densities 20 --evasive --workers 4 \
     --out results/episodes_v48b_noesc_${S}.jsonl > results/demo/run_v48b_noesc_${S}.log 2>&1
done
echo v48b done
