#!/bin/bash
# v48c (rev. 2026-11-23): come v48 norm static ma senza uscita dal livelock (PACER_ESTOP_ESCAPE=0).
# Verifica che senza escape non tornino episodi bloccati (es. open seed 1010006).
PY=${PY:-C:/Users/Giacomo/.venvs/pacer/Scripts/python}; [ -x "$PY" ] || PY=python   # fuori dal PC Windows: attivare prima il venv
export PACER_ROBOT_A=2 PACER_ROBOT_B=3 PACER_GROUP=dist PACER_ESTOP=cv PACER_ACCEL=1 PACER_MPC=v2 PACER_VLIM=0 PACER_ESTOP_APED=0.0 PACER_SOCIAL=0 PACER_SOFT=1 PACER_W_SLACK=1000 PACER_PREV_FALLBACK=1 PACER_N_MPC=6 PACER_W_HEAD=0.3 PACER_ALPHA_LONG=0.1 PACER_SCORE_LOG=1
export PACER_ALPHA_FAR=0.1 PACER_ESTOP_AWAY=1 PACER_ESTOP_ESCAPE=0 PACER_LONG_CAL=static
for S in open crossing sidewalk; do
  if [ $S = open ]; then DT=shyB; L=1; D="10 20"; else DT=shyB_$S; L=4; D="12 20"; fi
  PACER_SCENE=$S PACER_LAPS=$L PACER_DCAL=$DT $PY run_benchmark.py --methods mfbet \
     --episodes 20 --densities $D --evasive --reactive --workers 3 \
     --out results/episodes_v48c_noesc_${S}.jsonl > results/demo/run_v48c_noesc_${S}.log 2>&1
done
echo v48c done
