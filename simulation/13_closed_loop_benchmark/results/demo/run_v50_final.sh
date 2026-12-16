#!/bin/bash
# v50 (rev. 2026-11-23, nota §3s): configurazione finale (LONG_CAL static a k>=2, A, AWAY senza escape),
# calibratore a k=1 separato: mfbet / mxbet con delta/G (g) / mxbet con delta intero ai vicini (f), su D_cal shyB e shyF.
# Normale (persone reattive) e stress (ERRATIC 0.05). Stessi seed di v48/v49.
# mfbet_B normale = v48c (stessa configurazione), non viene rieseguito.
PY=${PY:-C:/Users/Giacomo/.venvs/pacer/Scripts/python}; [ -x "$PY" ] || PY=python   # fuori dal PC Windows: attivare prima il venv
W=${W:-4}
export PACER_ROBOT_A=2 PACER_ROBOT_B=3 PACER_GROUP=dist PACER_ESTOP=cv PACER_ACCEL=1 PACER_MPC=v2 PACER_VLIM=0 PACER_ESTOP_APED=0.0 PACER_SOCIAL=0 PACER_SOFT=1 PACER_W_SLACK=1000 PACER_PREV_FALLBACK=1 PACER_N_MPC=6 PACER_W_HEAD=0.3 PACER_ALPHA_LONG=0.1 PACER_SCORE_LOG=1
export PACER_ALPHA_FAR=0.1 PACER_ESTOP_AWAY=1 PACER_ESTOP_ESCAPE=0 PACER_LONG_CAL=static
run() {   # parte variante scena
  P=$1; V=$2; S=$3
  case $V in
    mfbet_B) M=mfbet; T=shyB; NF=0;;  mfbet_F) M=mfbet; T=shyF; NF=0;;
    mxg_B)   M=mxbet; T=shyB; NF=0;;  mxg_F)   M=mxbet; T=shyF; NF=0;;
    mxf_B)   M=mxbet; T=shyB; NF=1;;  mxf_F)   M=mxbet; T=shyF; NF=1;;
  esac
  if [ $S = open ]; then DT=$T; L=1; DN="10 20"; else DT=${T}_$S; L=4; DN="12 20"; fi
  if [ $P = norm ]; then EX="--densities $DN --reactive"; ENV=""; else EX="--densities 20"; ENV="PACER_ERRATIC=0.05 PACER_COLL_LOG=1"; fi
  env $ENV PACER_NEAR_FULL_DELTA=$NF PACER_SCENE=$S PACER_LAPS=$L PACER_DCAL=$DT $PY run_benchmark.py --methods $M \
     --episodes 20 $EX --evasive --workers $W --out results/episodes_v50_${P}_${V}_${S}.jsonl > results/demo/run_v50_${P}_${V}_${S}.log 2>&1
}
for S in crossing sidewalk open; do
  [ -s results/episodes_v50_norm_mfbet_B_$S.jsonl ] || cp results/episodes_v48c_noesc_$S.jsonl results/episodes_v50_norm_mfbet_B_$S.jsonl
done
# prima lo stress (decide la scelta), poi il normale
for P in stress norm; do for S in crossing sidewalk open; do for V in mfbet_B mxg_B mxf_B mfbet_F mxg_F mxf_F; do
  [ $P = norm ] && [ $V = mfbet_B ] && continue
  run $P $V $S
done; done; done
echo v50 done
