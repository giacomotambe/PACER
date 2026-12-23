#!/bin/bash
# Run finali (rev. 2026-12-21): come run_final_paper.sh, parti 1-2, con insieme attivo knn (configurazione del paper)
# e scadenza del solver 0.25 s (PACER_DEADLINE): confronto con run_final_reach.sh.
# Predittore e D_cal shyB rigenerati sul PC Linux. Da 13_closed_loop_benchmark/: bash results/demo/run_final_knn.sh
cd "$(dirname "$0")/../.."
source /home/giacomo/Progetti/ANCORA/.venv/bin/activate
export PY=python OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export PACER_ACTIVE=knn PACER_DEADLINE=0.25 EPIS=20
NEW="PACER_W_OCC=60 PACER_OCC_APPROACH=1 PACER_OCC_GOAL_R=1.5 PACER_V_NEAR=0.6 PACER_V_NEAR_R=1.5 PACER_V_NEAR_MODE=front"
M_ALL="none static aci pid kl bet mstatic mxbet xbet mfbet"
env $NEW METHODS_B="$M_ALL" MODES=norm TAG=fknn bash results/demo/run_v53_occ.sh
env $NEW METHODS_B="$M_ALL" MODES=nonreact ERRATIC=0.05 TAG=fknn_stress bash results/demo/run_v53_occ.sh
echo main > results/demo/fknn_main.done
W_OCC=0 METHODS_B=mxbet MODES=norm TAG=fknn_nomotion bash results/demo/run_v53_occ.sh
W_OCC=0 METHODS_B=mxbet MODES=nonreact ERRATIC=0.05 TAG=fknn_nomotion_stress bash results/demo/run_v53_occ.sh
echo done > results/demo/fknn.done
