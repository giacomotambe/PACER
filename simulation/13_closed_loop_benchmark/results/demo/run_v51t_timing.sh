#!/bin/bash
# v51t (rev. 2026-11-24, resoconto): tempi online senza contesa della CPU. Un processo alla volta (1 worker),
# 5 episodi per metodo, sidewalk e open con 20 persone, condizioni normali, stesso controllore di v51.
PY=${PY:-C:/Users/Giacomo/.venvs/pacer/Scripts/python}; [ -x "$PY" ] || PY=python   # fuori dal PC Windows: attivare prima il venv
export PACER_ROBOT_A=2 PACER_ROBOT_B=3 PACER_GROUP=dist PACER_ESTOP=cv PACER_ACCEL=1 PACER_MPC=v2 PACER_VLIM=0 PACER_ESTOP_APED=0.0 PACER_SOCIAL=0 PACER_SOFT=1 PACER_W_SLACK=1000 PACER_PREV_FALLBACK=1 PACER_N_MPC=6 PACER_W_HEAD=0.3 PACER_ALPHA_LONG=0.1
export PACER_ESTOP_AWAY=1 PACER_ESTOP_ESCAPE=0 PACER_NEAR_FULL_DELTA=0
for S in sidewalk open; do
  if [ $S = open ]; then DT=shyB; else DT=shyB_$S; fi
  for M in none static aci pid kl mstatic mbet; do
    PACER_SCENE=$S PACER_LAPS=1 PACER_DCAL=$DT $PY run_benchmark.py --methods $M --episodes 5 --densities 20 --reactive --evasive --workers 1 \
      --out results/episodes_v51t_base_$S.jsonl > results/demo/run_v51t_${M}_$S.log 2>&1
  done
  PACER_ALPHA_FAR=0.1 PACER_LONG_CAL=static PACER_SCENE=$S PACER_LAPS=1 PACER_DCAL=$DT $PY run_benchmark.py --methods mxbet --episodes 5 --densities 20 --reactive --evasive --workers 1 \
    --out results/episodes_v51t_std_$S.jsonl > results/demo/run_v51t_mxbet_$S.log 2>&1
done
echo v51t done
