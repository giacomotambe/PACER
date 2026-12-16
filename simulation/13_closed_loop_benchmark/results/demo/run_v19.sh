#!/bin/bash
# Costo sociale (rev. 2026-11-17, nota §3r): MPC v2 + stop sulla traiettoria (a_ped 0), robot ad
# accelerazione limitata, BET Mondrian; PACER_SOCIAL=0/1 (comfort 1.2 m, destra, non tagliare
# davanti, percorso globale A->B). Metriche sociali nel benchmark (soc_*). Stessi seed di v18.
PY=${PY:-C:/Users/Giacomo/.venvs/pacer/Scripts/python}; [ -x "$PY" ] || PY=python   # fuori dal PC Windows: attivare prima il venv
export PACER_ROBOT_A=2 PACER_ROBOT_B=3 PACER_GROUP=dist PACER_ESTOP=cv PACER_ACCEL=1 PACER_MPC=v2 PACER_VLIM=0 PACER_ESTOP_APED=0.0
for SOC in 0 1; do
  export PACER_SOCIAL=$SOC
  for S in crossing sidewalk; do
    PACER_SCENE=$S PACER_LAPS=4 PACER_DCAL=shy_${S} $PY run_benchmark.py --methods mbet --episodes 20 \
       --densities 12 20 --evasive --reactive --workers 6 --out results/episodes_v19_soc${SOC}_${S}.jsonl > results/run_v19_soc${SOC}_${S}.log 2>&1
  done
  PACER_SCENE=open PACER_DCAL=shy $PY run_benchmark.py --methods mbet --episodes 20 \
     --densities 10 20 --evasive --reactive --workers 6 --out results/episodes_v19_soc${SOC}_open.jsonl > results/run_v19_soc${SOC}_open.log 2>&1
done
echo done
