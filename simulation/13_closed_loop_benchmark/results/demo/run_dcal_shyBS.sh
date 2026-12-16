#!/bin/bash
# D_cal con stress (rev. 2026-11-30): stessa ricetta di run_dcal_shyB.sh (static, seed 500+, disgiunti dai
# test) ma con pedoni NON reattivi e cambi d'obiettivo (ERRATIC 0.05). Il D_cal "shyBS" = episodi normali
# di shyB + episodi di stress (meta' e meta'), poi build_dcal_robot.py.
# Poi v65: versione candidata (occupazione + limite mirato), mxbet, D_cal shyBS, stress e normali, 40 episodi.
cd "$(dirname "$0")/../.."
PY=${PY:-C:/Users/Giacomo/.venvs/pacer/Scripts/python}; [ -x "$PY" ] || PY=python   # fuori dal PC Windows: attivare prima il venv
export PACER_ROBOT_A=2 PACER_ROBOT_B=3 PACER_LAPS=4 PACER_SCORE_LOG=1 PACER_ERRATIC=0.05
for S in crossing sidewalk; do
  PACER_SCENE=$S $PY run_benchmark.py --methods static --first-episode 500 --episodes 40 --densities 12 20 \
     --evasive --workers 10 --out results/dcal_shyS_${S}_episodes.jsonl > results/demo/dcal_shyS_${S}.log 2>&1
  cat results/dcal_shyB_${S}_episodes.jsonl results/dcal_shyS_${S}_episodes.jsonl > results/dcal_shyBS_${S}_episodes.jsonl
  $PY build_dcal_robot.py shyBS_${S} > results/demo/build_shyBS_${S}.log 2>&1
done
PACER_SCENE=open $PY run_benchmark.py --methods static --first-episode 500 --episodes 60 --densities 5 10 20 \
   --evasive --workers 10 --out results/dcal_shyS_episodes.jsonl > results/demo/dcal_shyS.log 2>&1
cat results/dcal_shyB_episodes.jsonl results/dcal_shyS_episodes.jsonl > results/dcal_shyBS_episodes.jsonl
PACER_SCENE=open $PY build_dcal_robot.py shyBS > results/demo/build_shyBS.log 2>&1
unset PACER_ERRATIC PACER_SCORE_LOG PACER_LAPS
# v65: run con D_cal shyBS (run_v53_occ.sh usa PACER_DCAL=shyB_<scena>: qui DCALBASE=shyBS)
NEW="PACER_W_OCC=60 PACER_OCC_APPROACH=1 PACER_OCC_GOAL_R=1.5 PACER_V_NEAR=0.6 PACER_V_NEAR_R=1.5 PACER_V_NEAR_MODE=front"
env $NEW DCALBASE=shyBS MODES=nonreact ERRATIC=0.05 TAG=v65stress_bs bash results/demo/run_v53_occ.sh
env $NEW DCALBASE=shyBS MODES=norm TAG=v65bs bash results/demo/run_v53_occ.sh
echo done > results/demo/v65.done
