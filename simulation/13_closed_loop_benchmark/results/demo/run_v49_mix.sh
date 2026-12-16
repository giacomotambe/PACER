#!/bin/bash
# v49 (rev. 2026-11-23, nota §3s): BET a miscela (mxbet) con delta intero ai vicini e D_cal del controllore finale.
# Riferimento: v48 "none" = mfbet + A + ESTOP_AWAY su shyB (stessi seed). Varianti:
#   mxbet_B : mxbet + NEAR_FULL_DELTA su shyB       (effetto del calibratore)
#   mfbet_F : mfbet su shyF                         (effetto del D_cal)
#   mxbet_F : mxbet + NEAR_FULL_DELTA su shyF       (insieme)
PY=${PY:-C:/Users/Giacomo/.venvs/pacer/Scripts/python}; [ -x "$PY" ] || PY=python   # fuori dal PC Windows: attivare prima il venv
export PACER_ROBOT_A=2 PACER_ROBOT_B=3 PACER_GROUP=dist PACER_ESTOP=cv PACER_ACCEL=1 PACER_MPC=v2 PACER_VLIM=0 PACER_ESTOP_APED=0.0 PACER_SOCIAL=0 PACER_SOFT=1 PACER_W_SLACK=1000 PACER_PREV_FALLBACK=1 PACER_N_MPC=6 PACER_W_HEAD=0.3 PACER_ALPHA_LONG=0.1 PACER_SCORE_LOG=1
export PACER_ALPHA_FAR=0.1 PACER_ESTOP_AWAY=1
run() {   # parte variante scena
  P=$1; V=$2; S=$3
  case $V in mxbet_B) M=mxbet; T=shyB; NF=1;; mfbet_F) M=mfbet; T=shyF; NF=0;; mxbet_F) M=mxbet; T=shyF; NF=1;; esac
  if [ $S = open ]; then DT=$T; L=1; DN="10 20"; else DT=${T}_$S; L=4; DN="12 20"; fi
  if [ $P = norm ]; then EX="--densities $DN --reactive"; ENV=""; else EX="--densities 20"; ENV="PACER_ERRATIC=0.05 PACER_COLL_LOG=1"; fi
  env $ENV PACER_NEAR_FULL_DELTA=$NF PACER_SCENE=$S PACER_LAPS=$L PACER_DCAL=$DT $PY run_benchmark.py --methods $M \
     --episodes 20 $EX --evasive --workers 5 --out results/episodes_v49_${P}_${V}_${S}.jsonl > results/demo/run_v49_${P}_${V}_${S}.log 2>&1
}
for P in norm stress; do for S in crossing sidewalk open; do for V in mxbet_B mfbet_F mxbet_F; do run $P $V $S; done; done; done
echo v49 done
