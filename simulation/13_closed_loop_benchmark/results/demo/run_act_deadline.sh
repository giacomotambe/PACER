#!/bin/bash
# knn vs reach con scadenza del solver 0.25 s (PACER_DEADLINE), rev. 2026-12-21. Da 13_closed_loop_benchmark/.
source /home/giacomo/Progetti/ANCORA/.venv/bin/activate
export PY=python OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PACER_DEADLINE=0.25
NEW="PACER_W_OCC=60 PACER_OCC_APPROACH=1 PACER_OCC_GOAL_R=1.5 PACER_V_NEAR=0.6 PACER_V_NEAR_R=1.5 PACER_V_NEAR_MODE=front"
for A in knn reach; do
  env $NEW PACER_ACTIVE=$A EPIS=10 METHODS_B=mxbet MODES=norm TAG=actdl_$A bash results/demo/run_v53_occ.sh
  env $NEW PACER_ACTIVE=$A EPIS=10 METHODS_B=mxbet MODES=nonreact ERRATIC=0.05 TAG=actdl_${A}_stress bash results/demo/run_v53_occ.sh
done
