#!/bin/bash
# v63 (rev. 2026-11-26): solo occupazione + limite di velocita' MIRATO: 0.6 m/s solo con qualcuno entro
# 1.5 m davanti al robot o che si avvicina. Stress (come v61/v62) e normali (come v60/v62).
cd "$(dirname "$0")/../.."
export PACER_OCC_APPROACH=1 PACER_OCC_GOAL_R=1.5 PACER_V_NEAR=0.6 PACER_V_NEAR_R=1.5 PACER_V_NEAR_MODE=front
MODES=nonreact ERRATIC=0.05 TAG=v63stress_occvf bash results/demo/run_v53_occ.sh
MODES=norm TAG=v63occvf bash results/demo/run_v53_occ.sh
echo v63 done
