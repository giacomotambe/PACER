#!/bin/bash
# D_cal normale con residuo e Sigma per la prova B (forma dell'ellisse), rev. 2026-11-20, nota §3s.
# Stessa ricetta di run_scenes.sh (static, seed 500+, persone reattive).
PY=${PY:-C:/Users/Giacomo/.venvs/pacer/Scripts/python}; [ -x "$PY" ] || PY=python   # fuori dal PC Windows: attivare prima il venv
export PACER_ROBOT_A=2 PACER_ROBOT_B=3 PACER_LAPS=4 PACER_SCORE_LOG=1
for S in crossing sidewalk; do
  PACER_SCENE=$S $PY run_benchmark.py --methods static --first-episode 500 --episodes 40 --densities 12 20 \
     --evasive --reactive --workers 5 --out results/dcal_shyB_${S}_episodes.jsonl > results/demo/dcal_shyB_${S}.log 2>&1
done
PACER_SCENE=open $PY run_benchmark.py --methods static --first-episode 500 --episodes 60 --densities 5 10 20 \
   --evasive --reactive --workers 5 --out results/dcal_shyB_episodes.jsonl > results/demo/dcal_shyB.log 2>&1
echo shyB done
