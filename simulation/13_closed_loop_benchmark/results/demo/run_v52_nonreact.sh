#!/bin/bash
# v52 (rev. 2026-11-25): pedoni NON reattivi al robot e senza svolte casuali (ERRATIC 0): il caso
# "il pedone non cambia comportamento quando passa il robot". Nuovo standard, stessi seed di v51.
PY=${PY:-C:/Users/Giacomo/.venvs/pacer/Scripts/python}; [ -x "$PY" ] || PY=python   # fuori dal PC Windows: attivare prima il venv
W=${W:-10}
export PACER_ROBOT_A=2 PACER_ROBOT_B=3 PACER_GROUP=dist PACER_ESTOP=cv PACER_ACCEL=1 PACER_MPC=v2 PACER_VLIM=0 PACER_ESTOP_APED=0.0 PACER_SOCIAL=0 PACER_SOFT=1 PACER_W_SLACK=1000 PACER_PREV_FALLBACK=1 PACER_N_MPC=6 PACER_W_HEAD=0.3 PACER_ALPHA_LONG=0.1 PACER_SCORE_LOG=1
export PACER_ESTOP_AWAY=1 PACER_ESTOP_ESCAPE=0 PACER_NEAR_FULL_DELTA=0 PACER_ALPHA_FAR=0.1 PACER_LONG_CAL=static PACER_COLL_LOG=1 PACER_ERRATIC=0
for S in ${SCENES:-crossing sidewalk open}; do
  if [ $S = open ]; then DT=shyB; L=1; DN="10 20"; else DT=shyB_$S; L=4; DN="12 20"; fi
  PACER_SCENE=$S PACER_LAPS=$L PACER_DCAL=$DT $PY run_benchmark.py --methods mxbet --episodes 20 --densities $DN \
     --evasive --workers $W --out results/episodes_v52_nonreact_$S.jsonl > results/demo/run_v52_$S.log 2>&1
done
echo v52 done
