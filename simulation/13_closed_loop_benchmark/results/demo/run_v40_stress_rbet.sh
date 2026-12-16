#!/bin/bash
# v40: rbet e mrbet (fbet + e-detector: ripartenze e spinte) (BET a capitale limitato) nello stress di v37; stessi file di output, si aggiungono ai metodi di v37.
# Stress (rev. 2026-11-20, nota §3s): persone NON reattive al robot e cambi improvvisi di obiettivo
# (PACER_ERRATIC=0.05 per ciclo, ~1 ogni 8 s). Controllore finale, tutti gli 8 metodi, 20 persone,
# stessi seed. D_cal invariato (raccolto con persone normali): e' un cambio di comportamento.
PY=${PY:-C:/Users/Giacomo/.venvs/pacer/Scripts/python}; [ -x "$PY" ] || PY=python   # fuori dal PC Windows: attivare prima il venv
export PACER_ROBOT_A=2 PACER_ROBOT_B=3 PACER_GROUP=dist PACER_ESTOP=cv PACER_ACCEL=1 PACER_MPC=v2 PACER_VLIM=0 PACER_ESTOP_APED=0.0 PACER_SOCIAL=0 PACER_N_MPC=6 PACER_ALPHA_LONG=0.1 PACER_ERRATIC=0.05
M="rbet mrbet"
for S in sidewalk crossing; do
  PACER_SCENE=$S PACER_LAPS=4 PACER_DCAL=shy_${S} $PY run_benchmark.py --methods $M --episodes 20 \
     --densities 20 --evasive --workers 6 --out results/episodes_v37_stress_${S}.jsonl > results/run_v37_stress_${S}.log 2>&1
done
PACER_SCENE=open PACER_DCAL=shy $PY run_benchmark.py --methods $M --episodes 20 \
   --densities 20 --evasive --workers 6 --out results/episodes_v37_stress_open.jsonl > results/run_v37_stress_open.log 2>&1
echo done
