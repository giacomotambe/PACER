#!/bin/bash
# v61 (rev. 2026-11-26): stress test (pedoni che ignorano il robot + cambi d'obiettivo improvvisi,
# ERRATIC 0.05), simulatore con muri corretti. Standard rifatto, solo occupazione (candidato), v60 + selettore.
cd "$(dirname "$0")/../.."
export MODES=nonreact ERRATIC=0.05
W_OCC=0 TAG=v61stress_std bash results/demo/run_v53_occ.sh
PACER_OCC_APPROACH=1 PACER_OCC_GOAL_R=1.5 TAG=v61stress_occ bash results/demo/run_v53_occ.sh
PACER_OCC_APPROACH=1 PACER_OCC_GOAL_R=1.5 PACER_STRATEGY=1 PACER_STRAT_FAST=1 PACER_STRAT_TAU=2.5 PACER_STRAT_R_FAR=1.2 \
  PACER_STRAT_ACT=0.3 PACER_STRAT_TSUB=7.2 PACER_STRAT_LANES=1 TAG=v61stress_v60 bash results/demo/run_v53_occ.sh
echo stress done
