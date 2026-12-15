#!/bin/bash
# v62 (rev. 2026-11-26): solo occupazione + limite di velocita' vicino alle persone (0.6 m/s entro
# 2.2 m). Stress (come v61) e condizioni normali (pedoni reattivi, come v60), stessi seed.
cd "$(dirname "$0")/../.."
export PACER_OCC_APPROACH=1 PACER_OCC_GOAL_R=1.5 PACER_V_NEAR=0.6 PACER_V_NEAR_R=2.2
MODES=nonreact ERRATIC=0.05 TAG=v62stress_occvn bash results/demo/run_v53_occ.sh
MODES=norm TAG=v62occvn bash results/demo/run_v53_occ.sh
echo v62 done
