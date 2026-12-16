#!/bin/bash
# v46 (rev. 2026-11-22, nota §3s): come v44 (base e AB) con PACER_ESTOP_AWAY=1 (stop solo se il moto avvicina la persona, rotazione a robot fermo; deadlock open seed 1010006).
#   base : mbet come v34/v39 (D_cal shyB)
#   A    : PACER_ALPHA_FAR=0.1 (lontani alpha 0.1 a k=1, vicini alpha1)
#   B    : PACER_SIGMA_POW=$G (Sigma^g, D_cal shyBp ricalcolato con lo stesso g)
#   AB   : A + B
# Controllore finale (MPC v2, come v39). Stessi seed per tutte le varianti.
PY=${PY:-C:/Users/Giacomo/.venvs/pacer/Scripts/python}; [ -x "$PY" ] || PY=python   # fuori dal PC Windows: attivare prima il venv
G=${G:-0.5}
export PACER_ROBOT_A=2 PACER_ROBOT_B=3 PACER_GROUP=dist PACER_ESTOP=cv PACER_ACCEL=1 PACER_MPC=v2 PACER_VLIM=0 PACER_ESTOP_APED=0.0 PACER_SOCIAL=0 PACER_SOFT=1 PACER_W_SLACK=1000 PACER_PREV_FALLBACK=1 PACER_N_MPC=6 PACER_W_HEAD=0.3 PACER_ALPHA_LONG=0.1 PACER_SCORE_LOG=1 PACER_ESTOP_AWAY=1
run() {   # variante scena
  V=$1; S=$2
  case $V in base) AF=""; SP=1.0; T=shyB;; A) AF=0.1; SP=1.0; T=shyB;; B) AF=""; SP=$G; T=shyBp;; AB) AF=0.1; SP=$G; T=shyBp;; esac
  if [ $S = open ]; then D="10 20"; DT=$T; L=1; else D="12 20"; DT=${T}_$S; L=4; fi
  PACER_ALPHA_FAR=$AF PACER_SIGMA_POW=$SP PACER_SCENE=$S PACER_LAPS=$L PACER_DCAL=$DT $PY run_benchmark.py --methods mbet \
     --episodes 20 --densities $D --evasive --reactive --workers 5 \
     --out results/episodes_v46_${V}_${S}.jsonl > results/demo/run_v46_${V}_${S}.log 2>&1
}
for S in crossing sidewalk open; do for V in base AB; do run $V $S; done; done
echo v46 done
