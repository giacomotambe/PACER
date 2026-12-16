#!/bin/bash
# v51 (rev. 2026-11-24, resoconto): confronto equo fra metodi col controllore finale (MPC v2, stop AWAY senza
# escape), stessi seed di v48-v50, con tempi online (predittore, calibrazione, MPC).
#   base : none static aci pid kl mstatic mbet  (nessun A, nessun LONG_CAL: ogni metodo nella sua forma)
#   std  : mxbet con A + LONG_CAL static (= standard nuovo, v50 mxg_B) rieseguito per avere i tempi
PY=${PY:-C:/Users/Giacomo/.venvs/pacer/Scripts/python}; [ -x "$PY" ] || PY=python   # fuori dal PC Windows: attivare prima il venv
W=${W:-8}
export PACER_ROBOT_A=2 PACER_ROBOT_B=3 PACER_GROUP=dist PACER_ESTOP=cv PACER_ACCEL=1 PACER_MPC=v2 PACER_VLIM=0 PACER_ESTOP_APED=0.0 PACER_SOCIAL=0 PACER_SOFT=1 PACER_W_SLACK=1000 PACER_PREV_FALLBACK=1 PACER_N_MPC=6 PACER_W_HEAD=0.3 PACER_ALPHA_LONG=0.1 PACER_SCORE_LOG=1
export PACER_ESTOP_AWAY=1 PACER_ESTOP_ESCAPE=0 PACER_NEAR_FULL_DELTA=0
run() {   # parte gruppo scena
  P=$1; V=$2; S=$3
  case $V in base) M="none static aci pid kl mstatic mbet"; AF=""; LC="";; std) M="mxbet"; AF=0.1; LC=static;; esac
  if [ $S = open ]; then DT=shyB; L=1; DN="10 20"; else DT=shyB_$S; L=4; DN="12 20"; fi
  if [ $P = norm ]; then EX="--densities $DN --reactive"; ENV=""; else EX="--densities 20"; ENV="PACER_ERRATIC=0.05 PACER_COLL_LOG=1"; fi
  env $ENV PACER_ALPHA_FAR=$AF PACER_LONG_CAL=$LC PACER_SCENE=$S PACER_LAPS=$L PACER_DCAL=$DT $PY run_benchmark.py --methods $M \
     --episodes 20 $EX --evasive --workers $W --out results/episodes_v51_${P}_${V}_${S}.jsonl > results/demo/run_v51_${P}_${V}_${S}.log 2>&1
}
for P in stress norm; do for S in crossing sidewalk open; do for V in std base; do run $P $V $S; done; done; done
echo v51 done
