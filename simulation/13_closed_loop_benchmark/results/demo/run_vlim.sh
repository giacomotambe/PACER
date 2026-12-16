#!/bin/bash
# Stop d'emergenza (rev. 2026-11-16, nota §3q), con limite di velocita' nell'MPC: stessi seed e impostazioni di v13 (open) e
# v14 (crossing, sidewalk) piu' PACER_ESTOP=1 PACER_VLIM=1; metodi static, bet, mbet.
PY=${PY:-C:/Users/Giacomo/.venvs/pacer/Scripts/python}; [ -x "$PY" ] || PY=python   # fuori dal PC Windows: attivare prima il venv
export PACER_ROBOT_A=2 PACER_ROBOT_B=3 PACER_ESTOP=1 PACER_VLIM=1 PACER_GROUP=dist PACER_SCORE_LOG=1
for S in crossing sidewalk; do
  PACER_SCENE=$S PACER_LAPS=4 PACER_DCAL=shy_${S} $PY run_benchmark.py --methods static bet mbet --episodes 20 \
     --densities 12 20 --evasive --reactive --workers 6 --out results/episodes_v16_vlim_${S}.jsonl > results/run_v16_${S}.log 2>&1
done
PACER_SCENE=open PACER_DCAL=shy $PY run_benchmark.py --methods static bet mbet --episodes 20 \
   --densities 10 20 --evasive --reactive --workers 6 --out results/episodes_v16_vlim_open.jsonl > results/run_v16_open.log 2>&1
echo done
