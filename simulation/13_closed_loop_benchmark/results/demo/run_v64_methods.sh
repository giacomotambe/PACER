#!/bin/bash
# v64 (rev. 2026-11-30): confronto fra metodi del paper (none, aci, pid, mxbet) con lo standard e con la
# versione candidata (solo occupazione + limite di velocita' mirato), condizioni normali (pedoni reattivi)
# e stress (non reattivi + ERRATIC 0.05), tre scene, 20 episodi per caso, stessi seed.
cd "$(dirname "$0")/../.."
export METHODS_B="none aci pid mxbet" EPIS=10
NEW="PACER_W_OCC=60 PACER_OCC_APPROACH=1 PACER_OCC_GOAL_R=1.5 PACER_V_NEAR=0.6 PACER_V_NEAR_R=1.5 PACER_V_NEAR_MODE=front"
W_OCC=0 MODES=norm TAG=v64std bash results/demo/run_v53_occ.sh
env $NEW MODES=norm TAG=v64new bash results/demo/run_v53_occ.sh
W_OCC=0 MODES=nonreact ERRATIC=0.05 TAG=v64stress_std bash results/demo/run_v53_occ.sh
env $NEW MODES=nonreact ERRATIC=0.05 TAG=v64stress_new bash results/demo/run_v53_occ.sh
echo v64 done > results/demo/v64.done
