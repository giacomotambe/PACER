#!/bin/bash
# Ripresa v44 dopo la pausa (2026-11-21): mancano A, B, AB in open (run_benchmark salta gli episodi gia' fatti).
source <(sed -n '/^PY=/,/^}/p' results/demo/run_v44_AB.sh)
for V in A B AB; do run $V open; done
echo v44 done
