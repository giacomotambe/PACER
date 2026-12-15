#!/bin/bash
# v55 (rev. 2026-11-25 sera): taratura del selettore veloce per la folla. Marciapiede e area aperta,
# pedoni reattivi e non reattivi, 10 episodi per densita' (seed come v53/v54, primi 10).
cd "$(dirname "$0")/../.."
export PACER_STRATEGY=1 PACER_STRAT_FAST=1 SCENES="sidewalk open"
run() { TAG=$1 PACER_STRAT_TAU=$2 PACER_STRAT_R_FAR=$3 PACER_STRAT_ACT=$4 EPIS=10 bash results/demo/run_v53_occ.sh; }
run v55f 1e9 1e9 1e-9        # selettore veloce senza taratura (= v54 veloce)
run v55B 1.5 0.9 0.3
run v55D 2.5 1.2 0.3
run v55C 1.0 0.9 1.0
echo sweep done
