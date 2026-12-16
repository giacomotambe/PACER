#!/bin/bash
# v42 (rev. 2026-11-20, nota §3s): (B) diagnosi dei contatti in moto nello stress di v37 per mbet, mfbet, aci
# con registro dettagliato dei contatti (PACER_COLL_LOG) e score con feature per persona (PACER_SCORE_LOG);
# (A) D_cal rigenerato con le nuove feature (stessa ricetta di run_scenes.sh) per lo score normalizzato.
PY=${PY:-C:/Users/Giacomo/.venvs/pacer/Scripts/python}; [ -x "$PY" ] || PY=python   # fuori dal PC Windows: attivare prima il venv
(
export PACER_ROBOT_A=2 PACER_ROBOT_B=3 PACER_GROUP=dist PACER_ESTOP=cv PACER_ACCEL=1 PACER_MPC=v2 PACER_VLIM=0 PACER_ESTOP_APED=0.0 PACER_SOCIAL=0 PACER_N_MPC=6 PACER_ALPHA_LONG=0.1 PACER_ERRATIC=0.05
export PACER_COLL_LOG=1 PACER_SCORE_LOG=1
M="mbet mfbet aci"
for S in crossing sidewalk; do
  PACER_SCENE=$S PACER_LAPS=4 PACER_DCAL=shy_${S} $PY run_benchmark.py --methods $M --episodes 20 \
     --densities 20 --evasive --workers 6 --out results/episodes_v42_diag_${S}.jsonl > results/run_v42_diag_${S}.log 2>&1
done
PACER_SCENE=open PACER_DCAL=shy $PY run_benchmark.py --methods $M --episodes 20 \
   --densities 20 --evasive --workers 6 --out results/episodes_v42_diag_open.jsonl > results/run_v42_diag_open.log 2>&1
)
echo diag done
(
export PACER_ROBOT_A=2 PACER_ROBOT_B=3 PACER_LAPS=4 PACER_SCORE_LOG=1
for S in crossing sidewalk; do
  PACER_SCENE=$S $PY run_benchmark.py --methods static --first-episode 500 --episodes 40 --densities 12 20 \
     --evasive --reactive --workers 6 --out results/dcal_shyN_${S}_episodes.jsonl > results/demo/dcal_shyN_${S}.log 2>&1
done
PACER_SCENE=open $PY run_benchmark.py --methods static --first-episode 500 --episodes 60 --densities 5 10 20 \
   --evasive --reactive --workers 6 --out results/dcal_shyN_episodes.jsonl > results/demo/dcal_shyN.log 2>&1
)
echo dcal done
