#!/bin/bash
# Copertura per offset con ALPHA_LONG 0.05/0.1/0.2 (rev. 2026-11-19, nota §3s): sidewalk 20 persone,
# 10 episodi, log degli score (PACER_SCORE_LOG=1), configurazione finale.
PY=${PY:-C:/Users/Giacomo/.venvs/pacer/Scripts/python}; [ -x "$PY" ] || PY=python   # fuori dal PC Windows: attivare prima il venv
export PACER_ROBOT_A=2 PACER_ROBOT_B=3 PACER_GROUP=dist PACER_ESTOP=cv PACER_ACCEL=1 PACER_MPC=v2 PACER_VLIM=0 PACER_ESTOP_APED=0.0 PACER_SOCIAL=0 PACER_SOFT=1 PACER_W_SLACK=1000 PACER_PREV_FALLBACK=1 PACER_N_MPC=6 PACER_W_HEAD=0.3 PACER_SCORE_LOG=1
for A in 0.05 0.1 0.2; do
  PACER_ALPHA_LONG=$A PACER_SCENE=sidewalk PACER_LAPS=4 PACER_DCAL=shy_sidewalk $PY run_benchmark.py --methods mbet --episodes 10 \
     --densities 20 --evasive --reactive --workers 6 --out results/episodes_cov_al${A#0.}_sidewalk.jsonl > results/run_cov_al${A#0.}.log 2>&1
done
echo done
