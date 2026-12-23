#!/bin/bash
# Run finali (rev. 2026-12-21): come run_final_paper.sh, parti 1-2, con insieme attivo per
# raggiungibilita' (PACER_ACTIVE=reach) e scadenza del solver 0.25 s (PACER_DEADLINE).
# Predittore e D_cal shyB rigenerati sul PC Linux. Da 13_closed_loop_benchmark/: bash results/demo/run_final_reach.sh
cd "$(dirname "$0")/../.."
source /home/giacomo/Progetti/ANCORA/.venv/bin/activate
export PY=python OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export PACER_ACTIVE=reach PACER_DEADLINE=0.25 EPIS=20
NEW="PACER_W_OCC=60 PACER_OCC_APPROACH=1 PACER_OCC_GOAL_R=1.5 PACER_V_NEAR=0.6 PACER_V_NEAR_R=1.5 PACER_V_NEAR_MODE=front"
M_ALL="none static aci pid kl bet mstatic mxbet xbet mfbet"
env $NEW METHODS_B="$M_ALL" MODES=norm TAG=freach bash results/demo/run_v53_occ.sh
env $NEW METHODS_B="$M_ALL" MODES=nonreact ERRATIC=0.05 TAG=freach_stress bash results/demo/run_v53_occ.sh
echo main > results/demo/freach_main.done
W_OCC=0 METHODS_B=mxbet MODES=norm TAG=freach_nomotion bash results/demo/run_v53_occ.sh
W_OCC=0 METHODS_B=mxbet MODES=nonreact ERRATIC=0.05 TAG=freach_nomotion_stress bash results/demo/run_v53_occ.sh
echo done > results/demo/freach.done
