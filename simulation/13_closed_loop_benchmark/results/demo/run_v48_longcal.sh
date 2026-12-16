#!/bin/bash
# v48 (rev. 2026-11-23, nota §3s): BET (mfbet) a k=1, quantile Mondrian a k >= 2.
# Varianti LONG_CAL: none (mfbet a tutti gli offset), static (quantile del D_cal del gruppo), aci (adattivo).
# Configurazione finale per il resto: mfbet + A (ALPHA_FAR 0.1) + nuovo stop (ESTOP_AWAY), D_cal shyB.
# Parte 1: normale (persone reattive, come v44). Parte 2: stress (come v45). Stessi seed fra le varianti.
PY=${PY:-C:/Users/Giacomo/.venvs/pacer/Scripts/python}; [ -x "$PY" ] || PY=python   # fuori dal PC Windows: attivare prima il venv
export PACER_ROBOT_A=2 PACER_ROBOT_B=3 PACER_GROUP=dist PACER_ESTOP=cv PACER_ACCEL=1 PACER_MPC=v2 PACER_VLIM=0 PACER_ESTOP_APED=0.0 PACER_SOCIAL=0 PACER_SOFT=1 PACER_W_SLACK=1000 PACER_PREV_FALLBACK=1 PACER_N_MPC=6 PACER_W_HEAD=0.3 PACER_ALPHA_LONG=0.1 PACER_SCORE_LOG=1
export PACER_ALPHA_FAR=0.1 PACER_ESTOP_AWAY=1
for S in crossing sidewalk open; do
  if [ $S = open ]; then DT=shyB; L=1; D="10 20"; else DT=shyB_$S; L=4; D="12 20"; fi
  for LC in none static aci; do
    PACER_LONG_CAL=${LC/none/} PACER_SCENE=$S PACER_LAPS=$L PACER_DCAL=$DT $PY run_benchmark.py --methods mfbet \
       --episodes 20 --densities $D --evasive --reactive --workers 5 \
       --out results/episodes_v48_norm_${LC}_${S}.jsonl > results/demo/run_v48_norm_${LC}_${S}.log 2>&1
  done
done
for S in crossing sidewalk open; do
  if [ $S = open ]; then DT=shyB; L=1; else DT=shyB_$S; L=4; fi
  for LC in none static aci; do
    PACER_LONG_CAL=${LC/none/} PACER_ERRATIC=0.05 PACER_COLL_LOG=1 PACER_SCENE=$S PACER_LAPS=$L PACER_DCAL=$DT \
       $PY run_benchmark.py --methods mfbet --episodes 20 --densities 20 --evasive --workers 5 \
       --out results/episodes_v48_stress_${LC}_${S}.jsonl > results/demo/run_v48_stress_${LC}_${S}.log 2>&1
  done
done
echo v48 done
