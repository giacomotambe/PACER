#!/bin/bash
# v53 (rev. 2026-11-25): standard v52 + costo di occupazione W_OCC (liberare la strada), pedoni
# non reattivi (nonreact) e reattivi (norm), stessi seed di v52/v51.
PY=${PY:-C:/Users/Giacomo/.venvs/pacer/Scripts/python}; [ -x "$PY" ] || PY=python   # fuori dal PC Windows: attivare prima il venv
W=${W:-10}
export PACER_ROBOT_A=2 PACER_ROBOT_B=3 PACER_GROUP=dist PACER_ESTOP=cv PACER_ACCEL=1 PACER_MPC=v2 PACER_VLIM=0 PACER_ESTOP_APED=0.0 PACER_SOCIAL=0 PACER_SOFT=1 PACER_W_SLACK=1000 PACER_PREV_FALLBACK=1 PACER_N_MPC=6 PACER_W_HEAD=0.3 PACER_ALPHA_LONG=0.1 PACER_SCORE_LOG=1
export PACER_ESTOP_AWAY=1 PACER_ESTOP_ESCAPE=0 PACER_NEAR_FULL_DELTA=0 PACER_ALPHA_FAR=0.1 PACER_LONG_CAL=static PACER_COLL_LOG=1
export PACER_W_OCC=${W_OCC:-60} PACER_OCC_INFL=${OCC_INFL:-1.3}
TAG=${TAG:-v53_occ60}
for MODE in ${MODES:-nonreact norm}; do
 for S in ${SCENES:-crossing sidewalk open}; do
  DB=${DCALBASE:-shyB}; if [ $S = open ]; then DT=$DB; L=1; DN="10 20"; else DT=${DB}_$S; L=4; DN="12 20"; fi
  if [ $MODE = nonreact ]; then EXTRA=""; export PACER_ERRATIC=${ERRATIC:-0}; else EXTRA="--reactive"; unset PACER_ERRATIC; fi
  PACER_SCENE=$S PACER_LAPS=$L PACER_DCAL=$DT $PY run_benchmark.py --methods ${METHODS_B:-mxbet} --episodes ${EPIS:-20} --densities $DN \
     --evasive $EXTRA --workers $W --out results/episodes_${TAG}_${MODE}_$S.jsonl > results/demo/run_${TAG}_${MODE}_$S.log 2>&1
 done
done
echo $TAG done
