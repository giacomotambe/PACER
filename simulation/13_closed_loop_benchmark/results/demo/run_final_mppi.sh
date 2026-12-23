#!/bin/bash
# Tabella principale con MPPI f05 (rev. 2026-12-22): come run_final_reach.sh, parte 1 (tutti i metodi),
# con MPPI di alto livello in modo track, W_TRACK 0.5, K=256, solo avvio MPPI. Confronto: tag freach*.
# Da 13_closed_loop_benchmark/: bash results/demo/run_final_mppi.sh
cd "$(dirname "$0")/../.."
source /home/giacomo/Progetti/ANCORA/.venv/bin/activate
export PY=python OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export PACER_ACTIVE=reach PACER_DEADLINE=0.25 EPIS=20
NEW="PACER_W_OCC=60 PACER_OCC_APPROACH=1 PACER_OCC_GOAL_R=1.5 PACER_V_NEAR=0.6 PACER_V_NEAR_R=1.5 PACER_V_NEAR_MODE=front"
PL="PACER_PLANNER=mppi PACER_MPPI_MODE=track PACER_W_TRACK=0.5 PACER_MPPI_K=256 PACER_MPPI_ONLY=1 $EXTRA"
# rev. 2026-12-22: TAGF ed EXTRA per le varianti; prova 4 (g05):
#   TAGF=fmppig EXTRA="PACER_MPPI_W_IDLE=1.0 PACER_MPPI_W_TERM=4.0" bash results/demo/run_final_mppi.sh
TAGF=${TAGF:-fmppi}
M_ALL="none static aci pid kl bet mstatic mxbet xbet mfbet"
env $NEW $PL METHODS_B="$M_ALL" MODES=norm TAG=$TAGF bash results/demo/run_v53_occ.sh
env $NEW $PL METHODS_B="$M_ALL" MODES=nonreact ERRATIC=0.05 TAG=${TAGF}_stress bash results/demo/run_v53_occ.sh
echo done > results/demo/$TAGF.done
