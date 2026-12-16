#!/bin/bash
# Demo Mondrian su scene strutturate (rev. 2026-11-13, nota §3o): D_cal per scena con
# robot in movimento (seed 500+), poi test v14 (seed 0..19), persone timide verso il robot.
PY=${PY:-C:/Users/Giacomo/.venvs/pacer/Scripts/python}; [ -x "$PY" ] || PY=python   # fuori dal PC Windows: attivare prima il venv
export PACER_ROBOT_A=2 PACER_ROBOT_B=3 PACER_LAPS=4
for S in crossing sidewalk; do
  export PACER_SCENE=$S
  PACER_SCORE_LOG=1 $PY run_benchmark.py --methods static --first-episode 500 --episodes 40 --densities 12 20 \
     --evasive --reactive --workers 6 --out results/dcal_shy_${S}_episodes.jsonl > results/demo/dcal_shy_${S}.log 2>&1
  $PY build_dcal_robot.py shy_${S} > results/demo/build_dcal_shy_${S}.log 2>&1
  PACER_SCORE_LOG=1 PACER_GROUP=dist PACER_DCAL=shy_${S} $PY run_benchmark.py --methods static mstatic bet mbet --episodes 20 --densities 12 20 \
     --evasive --reactive --workers 6 --out results/episodes_v14_mondrian_${S}.jsonl > results/run_v14_${S}.log 2>&1
  $PY results/demo/pilot_stats.py results/episodes_v14_mondrian_${S}.jsonl
done
