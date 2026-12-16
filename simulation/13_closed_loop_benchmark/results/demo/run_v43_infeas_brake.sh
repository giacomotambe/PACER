#!/bin/bash
# v43 (rev. 2026-11-20, nota §3s): come v42 (stress, mbet mfbet aci) ma con PACER_INFEAS_BRAKE=1: se il
# problema e' irrisolvibile il robot frena al massimo invece di scegliere il comando con violazione minima.
PY=${PY:-C:/Users/Giacomo/.venvs/pacer/Scripts/python}; [ -x "$PY" ] || PY=python   # fuori dal PC Windows: attivare prima il venv
export PACER_ROBOT_A=2 PACER_ROBOT_B=3 PACER_GROUP=dist PACER_ESTOP=cv PACER_ACCEL=1 PACER_MPC=v2 PACER_VLIM=0 PACER_ESTOP_APED=0.0 PACER_SOCIAL=0 PACER_N_MPC=6 PACER_ALPHA_LONG=0.1 PACER_ERRATIC=0.05
export PACER_COLL_LOG=1 PACER_INFEAS_BRAKE=1
M="mbet mfbet aci"
for S in sidewalk crossing; do
  PACER_SCENE=$S PACER_LAPS=4 PACER_DCAL=shy_${S} $PY run_benchmark.py --methods $M --episodes 20 \
     --densities 20 --evasive --workers 6 --out results/episodes_v43_ib_${S}.jsonl > results/run_v43_ib_${S}.log 2>&1
done
PACER_SCENE=open PACER_DCAL=shy $PY run_benchmark.py --methods $M --episodes 20 \
   --densities 20 --evasive --workers 6 --out results/episodes_v43_ib_open.jsonl > results/run_v43_ib_open.log 2>&1
echo v43 done
