#!/bin/bash
# D_cal "shyF" (rev. 2026-11-23, nota §3s): raccolto con il controllore FINALE invece che con "static" (shyB):
# mxbet (BET a miscela) + delta intero ai vicini + A (ALPHA_FAR 0.1) + nuovo stop (ESTOP_AWAY), calibrato su shyB.
# Motivo: il q necessario in ciclo chiuso e' piu' basso del quantile di shyB (fattore 1.2-1.3 in area), perche' il
# robot finale si comporta diversamente; e i vicini in shyB sono pochi (870-4100 righe). Doppio degli episodi di
# shyB nelle scene strutturate, densita' del test. Seed 500+ (disgiunti dal test, episodi 0-19).
PY=${PY:-C:/Users/Giacomo/.venvs/pacer/Scripts/python}; [ -x "$PY" ] || PY=python   # fuori dal PC Windows: attivare prima il venv
export PACER_ROBOT_A=2 PACER_ROBOT_B=3 PACER_GROUP=dist PACER_ESTOP=cv PACER_ACCEL=1 PACER_MPC=v2 PACER_VLIM=0 PACER_ESTOP_APED=0.0 PACER_SOCIAL=0 PACER_SOFT=1 PACER_W_SLACK=1000 PACER_PREV_FALLBACK=1 PACER_N_MPC=6 PACER_W_HEAD=0.3 PACER_ALPHA_LONG=0.1 PACER_SCORE_LOG=1
export PACER_ALPHA_FAR=0.1 PACER_ESTOP_AWAY=1 PACER_NEAR_FULL_DELTA=1 PACER_LAPS=4
for S in crossing sidewalk; do
  PACER_SCENE=$S PACER_DCAL=shyB_$S $PY run_benchmark.py --methods mxbet --first-episode 500 --episodes 80 --densities 12 20 \
     --evasive --reactive --workers 5 --out results/dcal_shyF_${S}_episodes.jsonl > results/demo/dcal_shyF_${S}.log 2>&1
done
PACER_SCENE=open PACER_DCAL=shyB $PY run_benchmark.py --methods mxbet --first-episode 500 --episodes 80 --densities 10 20 \
   --evasive --reactive --workers 5 --out results/dcal_shyF_episodes.jsonl > results/demo/dcal_shyF.log 2>&1
for T in shyF_crossing shyF_sidewalk shyF; do $PY build_dcal_robot.py $T > results/demo/build_$T.log 2>&1; done
echo shyF done
