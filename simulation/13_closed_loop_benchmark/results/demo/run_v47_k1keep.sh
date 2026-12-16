#!/bin/bash
# v47 (rev. 2026-11-22, nota §3s): A + Sigma^g solo per k>=2 (g = 1 a k=1, 0.5 per k>=2; D_cal shyBq).
# Motivo: in v45 (stress) Sigma^0.5 anche a k=1 alza il miss k=1 sui vicini sopra alpha1 (mbet 1.65 -> 3.78%).
# k=1 e' l'offset della garanzia (Teorema 3); il guadagno di tempo viene soprattutto dall'orizzonte lungo.
# Parte 1: stress come v45 (mbet, mfbet). Parte 2: normale come v44 (mbet). Senza ESTOP_AWAY, per il confronto
# a coppie con v44/v45.
PY=${PY:-C:/Users/Giacomo/.venvs/pacer/Scripts/python}; [ -x "$PY" ] || PY=python   # fuori dal PC Windows: attivare prima il venv
export PACER_ROBOT_A=2 PACER_ROBOT_B=3 PACER_GROUP=dist PACER_ESTOP=cv PACER_ACCEL=1 PACER_MPC=v2 PACER_VLIM=0 PACER_ESTOP_APED=0.0 PACER_SOCIAL=0 PACER_SOFT=1 PACER_W_SLACK=1000 PACER_PREV_FALLBACK=1 PACER_N_MPC=6 PACER_W_HEAD=0.3 PACER_ALPHA_LONG=0.1 PACER_SCORE_LOG=1
export PACER_ALPHA_FAR=0.1 PACER_SIGMA_POW=1,0.5
for S in crossing sidewalk open; do
  if [ $S = open ]; then DT=shyBq; L=1; else DT=shyBq_$S; L=4; fi
  PACER_ERRATIC=0.05 PACER_COLL_LOG=1 PACER_SCENE=$S PACER_LAPS=$L PACER_DCAL=$DT $PY run_benchmark.py --methods mbet mfbet \
     --episodes 20 --densities 20 --evasive --workers 5 \
     --out results/episodes_v45_ABq_${S}.jsonl > results/demo/run_v45_ABq_${S}.log 2>&1
done
for S in crossing sidewalk open; do
  if [ $S = open ]; then DT=shyBq; L=1; D="10 20"; else DT=shyBq_$S; L=4; D="12 20"; fi
  PACER_SCENE=$S PACER_LAPS=$L PACER_DCAL=$DT $PY run_benchmark.py --methods mbet \
     --episodes 20 --densities $D --evasive --reactive --workers 5 \
     --out results/episodes_v44_ABq_${S}.jsonl > results/demo/run_v44_ABq_${S}.log 2>&1
done
echo v47 done
