#!/bin/bash
# v45 (rev. 2026-11-22, nota §3s): A+B sotto stress (persone non reattive, PACER_ERRATIC=0.05, 20 persone),
# mbet e mfbet, base contro AB (A non cambia le traiettorie, B = AB nelle traiettorie). Controllore come v44.
PY=${PY:-C:/Users/Giacomo/.venvs/pacer/Scripts/python}; [ -x "$PY" ] || PY=python   # fuori dal PC Windows: attivare prima il venv
G=${G:-0.5}
export PACER_ROBOT_A=2 PACER_ROBOT_B=3 PACER_GROUP=dist PACER_ESTOP=cv PACER_ACCEL=1 PACER_MPC=v2 PACER_VLIM=0 PACER_ESTOP_APED=0.0 PACER_SOCIAL=0 PACER_SOFT=1 PACER_W_SLACK=1000 PACER_PREV_FALLBACK=1 PACER_N_MPC=6 PACER_W_HEAD=0.3 PACER_ALPHA_LONG=0.1 PACER_ERRATIC=0.05 PACER_COLL_LOG=1 PACER_SCORE_LOG=1
run() {
  V=$1; S=$2
  case $V in base) AF=""; SP=1.0; T=shyB;; AB) AF=0.1; SP=$G; T=shyBp;; esac
  if [ $S = open ]; then DT=$T; L=1; else DT=${T}_$S; L=4; fi
  PACER_ALPHA_FAR=$AF PACER_SIGMA_POW=$SP PACER_SCENE=$S PACER_LAPS=$L PACER_DCAL=$DT $PY run_benchmark.py --methods mbet mfbet \
     --episodes 20 --densities 20 --evasive --workers 5 \
     --out results/episodes_v45_${V}_${S}.jsonl > results/demo/run_v45_${V}_${S}.log 2>&1
}
for S in crossing sidewalk open; do for V in base AB; do run $V $S; done; done
echo v45 done
