#!/bin/bash
# Governatore sulle predizioni + stop sulla traiettoria (rev. 2026-11-17, nota §3q). Stessi seed
# di v13/v14. Varianti: gov = solo governatore; gov_cv0 = + stop con persone a velocita'
# costante (a_ped = 0); gov_cv05 = + stop con deviazione a_ped = 0.5 m/s^2.
PY=${PY:-C:/Users/Giacomo/.venvs/pacer/Scripts/python}; [ -x "$PY" ] || PY=python   # fuori dal PC Windows: attivare prima il venv
export PACER_ROBOT_A=2 PACER_ROBOT_B=3 PACER_GROUP=dist PACER_SCORE_LOG=1 PACER_VLIM=pred
for V in "gov 0 1.0" "gov_cv0 cv 0.0" "gov_cv05 cv 0.5"; do
  set -- $V
  export PACER_ESTOP=$2 PACER_ESTOP_APED=$3
  for S in crossing sidewalk; do
    PACER_SCENE=$S PACER_LAPS=4 PACER_DCAL=shy_${S} $PY run_benchmark.py --methods static bet mbet --episodes 20 \
       --densities 12 20 --evasive --reactive --workers 6 --out results/episodes_v17_$1_${S}.jsonl > results/run_v17_$1_${S}.log 2>&1
  done
  PACER_SCENE=open PACER_DCAL=shy $PY run_benchmark.py --methods static bet mbet --episodes 20 \
     --densities 10 20 --evasive --reactive --workers 6 --out results/episodes_v17_$1_open.jsonl > results/run_v17_$1_open.log 2>&1
done
echo done
