#!/bin/bash
# Catena dopo prepare.py + prepare_groups.py: D_cal shyB (robot reattivo), pool, poi knn vs reach.
set -e
source /home/giacomo/Progetti/ANCORA/.venv/bin/activate
B=/home/giacomo/Progetti/ANCORA/simulazione/simulation/13_closed_loop_benchmark
cd $B
LOG=$B/results/demo
export PY=python OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1

if [ ! -f results/dcal_pools_shyB.npz ]; then
  bash results/demo/run_dcal_shyB.sh
  python build_dcal_robot.py shyB > $LOG/build_shyB.log 2>&1
  python build_dcal_robot.py shyB_crossing > $LOG/build_shyB_crossing.log 2>&1
  python build_dcal_robot.py shyB_sidewalk > $LOG/build_shyB_sidewalk.log 2>&1
fi
echo "D_cal pronto $(date)"

NEW="PACER_W_OCC=60 PACER_OCC_APPROACH=1 PACER_OCC_GOAL_R=1.5 PACER_V_NEAR=0.6 PACER_V_NEAR_R=1.5 PACER_V_NEAR_MODE=front"
for A in knn reach; do
  env $NEW PACER_ACTIVE=$A EPIS=10 METHODS_B=mxbet MODES=norm TAG=act_$A bash results/demo/run_v53_occ.sh
  env $NEW PACER_ACTIVE=$A EPIS=10 METHODS_B=mxbet MODES=nonreact ERRATIC=0.05 TAG=act_${A}_stress bash results/demo/run_v53_occ.sh
  echo "$A fatto $(date)"
done
echo TUTTO FATTO
