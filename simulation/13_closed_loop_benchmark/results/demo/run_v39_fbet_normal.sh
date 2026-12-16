#!/bin/bash
# v39: fbet e mfbet in condizioni normali (si aggiungono ai file di v36). Tutti i metodi di calibrazione con il controllore finale (rev. 2026-11-19, nota §3s): MPC v2 con
# vincoli a penalita' esatta, piano precedente come riserva, N=6, W_HEAD 0.3, ALPHA_LONG 0.1, stop cv.
# mbet con la stessa configurazione e' gia' in episodes_v34_al1_*. Stessi seed.
PY=${PY:-C:/Users/Giacomo/.venvs/pacer/Scripts/python}; [ -x "$PY" ] || PY=python   # fuori dal PC Windows: attivare prima il venv
export PACER_ROBOT_A=2 PACER_ROBOT_B=3 PACER_GROUP=dist PACER_ESTOP=cv PACER_ACCEL=1 PACER_MPC=v2 PACER_VLIM=0 PACER_ESTOP_APED=0.0 PACER_SOCIAL=0 PACER_SOFT=1 PACER_W_SLACK=1000 PACER_PREV_FALLBACK=1 PACER_N_MPC=6 PACER_W_HEAD=0.3 PACER_ALPHA_LONG=0.1
M="fbet mfbet"
for S in crossing sidewalk; do
  PACER_SCENE=$S PACER_LAPS=4 PACER_DCAL=shy_${S} $PY run_benchmark.py --methods $M --episodes 20 \
     --densities 12 20 --evasive --reactive --workers 6 --out results/episodes_v36_${S}.jsonl > results/run_v36_${S}.log 2>&1
done
PACER_SCENE=open PACER_DCAL=shy $PY run_benchmark.py --methods $M --episodes 20 \
   --densities 10 20 --evasive --reactive --workers 6 --out results/episodes_v36_open.jsonl > results/run_v36_open.log 2>&1
echo done
