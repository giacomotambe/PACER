#!/bin/bash
# MPC v2 (rev. 2026-11-17, nota §3r): CasADi/IPOPT, limiti di accelerazione (anche nel robot
# simulato), vincoli fra i campioni, arresto terminale con passive safety, multi-start.
# Varianti: v2_cv0 / v2_cv05 = MPC v2 + stop sulla traiettoria (a_ped 0 / 0.5);
# v1acc_gcv0 = MPC v1 (SLSQP) con lo stesso robot ad accelerazione limitata + governatore +
# stop a_ped 0 (confronto equo con v17). Stessi seed di v13/v14.
PY=${PY:-C:/Users/Giacomo/.venvs/pacer/Scripts/python}; [ -x "$PY" ] || PY=python   # fuori dal PC Windows: attivare prima il venv
export PACER_ROBOT_A=2 PACER_ROBOT_B=3 PACER_GROUP=dist PACER_SCORE_LOG=1 PACER_ESTOP=cv PACER_ACCEL=1
for V in "v2_cv0 v2 0 0.0" "v1acc_gcv0 v1 pred 0.0" "v2_cv05 v2 0 0.5"; do
  set -- $V
  export PACER_MPC=$2 PACER_VLIM=$3 PACER_ESTOP_APED=$4
  for S in crossing sidewalk; do
    PACER_SCENE=$S PACER_LAPS=4 PACER_DCAL=shy_${S} $PY run_benchmark.py --methods static bet mbet --episodes 20 \
       --densities 12 20 --evasive --reactive --workers 6 --out results/episodes_v18_$1_${S}.jsonl > results/run_v18_$1_${S}.log 2>&1
  done
  PACER_SCENE=open PACER_DCAL=shy $PY run_benchmark.py --methods static bet mbet --episodes 20 \
     --densities 10 20 --evasive --reactive --workers 6 --out results/episodes_v18_$1_open.jsonl > results/run_v18_$1_open.log 2>&1
done
echo done
