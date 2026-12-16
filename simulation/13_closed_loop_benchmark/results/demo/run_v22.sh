#!/bin/bash
# v22 (rev. 2026-11-18, nota §3s): come v21 (potatura, avvio precedente + rettilineo) con max_iter 50. Solo sidewalk.
PY=${PY:-C:/Users/Giacomo/.venvs/pacer/Scripts/python}; [ -x "$PY" ] || PY=python   # fuori dal PC Windows: attivare prima il venv
export PACER_ROBOT_A=2 PACER_ROBOT_B=3 PACER_GROUP=dist PACER_ESTOP=cv PACER_ACCEL=1 PACER_MPC=v2 PACER_VLIM=0 PACER_ESTOP_APED=0.0 PACER_SOCIAL=0 PACER_MAX_ITER=50
PACER_SCENE=sidewalk PACER_LAPS=4 PACER_DCAL=shy_sidewalk $PY run_benchmark.py --methods mbet --episodes 20 \
   --densities 12 20 --evasive --reactive --workers 6 --out results/episodes_v22_sidewalk.jsonl > results/run_v22_sidewalk.log 2>&1
echo done
