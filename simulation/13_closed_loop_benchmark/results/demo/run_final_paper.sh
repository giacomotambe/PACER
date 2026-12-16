#!/bin/bash
# Run finali del paper (rev. 2026-11-30), configurazione congelata (nota Obsidian
# "Paper PACER - configurazione congelata"): MPC v2 + filtro AWAY senza escape + strato di movimento
# (occupazione + limite mirato), Mondrian per distanza, alfa lontani 0.1, statico a k>=2, D_cal shyB.
# 40 episodi per scena (20 seed x 2 densita'), stessi seed per tutti i metodi.
#   1. tabella principale: 8 metodi + 2 di ablazione (xbet = PACER senza Mondrian, mfbet = BET a capitale
#      limitato), normali (reattivi) e stress (non reattivi + ERRATIC 0.05);
#   2. ablazione strato di movimento: PACER (mxbet) senza occupazione e limite, normali e stress;
#   3. tempi online: un processo, 20 persone, sidewalk e open, con lo strato di movimento.
# Ablazione D_cal: v65/v66 (stessa configurazione, 40 episodi), non rifatta.
cd "$(dirname "$0")/../.."
PY=${PY:-C:/Users/Giacomo/.venvs/pacer/Scripts/python}; [ -x "$PY" ] || PY=python   # fuori dal PC Windows: attivare prima il venv
export EPIS=20
NEW="PACER_W_OCC=60 PACER_OCC_APPROACH=1 PACER_OCC_GOAL_R=1.5 PACER_V_NEAR=0.6 PACER_V_NEAR_R=1.5 PACER_V_NEAR_MODE=front"
M_ALL="none static aci pid kl bet mstatic mxbet xbet mfbet"

# 1. tabella principale
env $NEW METHODS_B="$M_ALL" MODES=norm TAG=final bash results/demo/run_v53_occ.sh
env $NEW METHODS_B="$M_ALL" MODES=nonreact ERRATIC=0.05 TAG=final_stress bash results/demo/run_v53_occ.sh
echo main > results/demo/final_main.done

# 2. ablazione strato di movimento (PACER senza occupazione e senza limite)
W_OCC=0 METHODS_B=mxbet MODES=norm TAG=final_nomotion bash results/demo/run_v53_occ.sh
W_OCC=0 METHODS_B=mxbet MODES=nonreact ERRATIC=0.05 TAG=final_nomotion_stress bash results/demo/run_v53_occ.sh

# 3. tempi online (un processo alla volta)
export PACER_ROBOT_A=2 PACER_ROBOT_B=3 PACER_GROUP=dist PACER_ESTOP=cv PACER_ACCEL=1 PACER_MPC=v2 PACER_VLIM=0 PACER_ESTOP_APED=0.0 PACER_SOCIAL=0 PACER_SOFT=1 PACER_W_SLACK=1000 PACER_PREV_FALLBACK=1 PACER_N_MPC=6 PACER_W_HEAD=0.3 PACER_ALPHA_LONG=0.1
export PACER_ESTOP_AWAY=1 PACER_ESTOP_ESCAPE=0 PACER_NEAR_FULL_DELTA=0 PACER_ALPHA_FAR=0.1 PACER_LONG_CAL=static PACER_OCC_INFL=1.3
for S in sidewalk open; do
  if [ $S = open ]; then DT=shyB; else DT=shyB_$S; fi
  for M in none static aci pid kl bet mstatic mxbet; do
    env $NEW PACER_SCENE=$S PACER_LAPS=1 PACER_DCAL=$DT $PY run_benchmark.py --methods $M --episodes 5 --densities 20 --reactive --evasive --workers 1 \
      --out results/episodes_final_timing_$S.jsonl > results/demo/run_final_timing_${M}_$S.log 2>&1
  done
done
echo done > results/demo/final.done
