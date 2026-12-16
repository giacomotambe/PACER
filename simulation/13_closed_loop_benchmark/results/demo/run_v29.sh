#!/bin/bash
# MPC v2 veloce (rev. 2026-11-18, nota §3s): potatura esatta, max_iter 50, multi-start lazy, niente nuovi avvii dopo 0.25 s + vincoli a penalita esatta W_SLACK 1000, stop anticipato; scadenza simulata 0.15 s con piano precedente come riserva (PACER_DEADLINE).
# Stessa configurazione e stessi seed di v19 soc0, per il confronto.
PY=${PY:-C:/Users/Giacomo/.venvs/pacer/Scripts/python}; [ -x "$PY" ] || PY=python   # fuori dal PC Windows: attivare prima il venv
export PACER_ROBOT_A=2 PACER_ROBOT_B=3 PACER_GROUP=dist PACER_ESTOP=cv PACER_ACCEL=1 PACER_MPC=v2 PACER_VLIM=0 PACER_ESTOP_APED=0.0 PACER_SOCIAL=0 PACER_SOFT=1 PACER_W_SLACK=1000 PACER_DEADLINE=0.15
for S in crossing sidewalk; do
  PACER_SCENE=$S PACER_LAPS=4 PACER_DCAL=shy_${S} $PY run_benchmark.py --methods mbet --episodes 20 \
     --densities 12 20 --evasive --reactive --workers 6 --out results/episodes_v29_${S}.jsonl > results/run_v29_${S}.log 2>&1
done
PACER_SCENE=open PACER_DCAL=shy $PY run_benchmark.py --methods mbet --episodes 20 \
   --densities 10 20 --evasive --reactive --workers 6 --out results/episodes_v29_open.jsonl > results/run_v29_open.log 2>&1
echo done
