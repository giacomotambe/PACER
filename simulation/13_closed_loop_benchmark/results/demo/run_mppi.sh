#!/bin/bash
# Prova MPPI (alto livello) + MPC (basso livello), rev. 2026-12-22. Configurazione dei run freach
# (insieme attivo reach, scadenza 0.25 s, strato di movimento) con il solo metodo mxbet (ANCORA);
# VARIANTS: base (nessun pianificatore), warm (MPPI come soluzione iniziale), track (anche riferimento),
# filter (MPPI + filtro di sicurezza a un passo al posto dell NMPC).
# Da 13_closed_loop_benchmark/: bash results/demo/run_mppi.sh
cd "$(dirname "$0")/../.."
source /home/giacomo/Progetti/ANCORA/.venv/bin/activate
export PY=python OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export PACER_ACTIVE=reach PACER_DEADLINE=0.25 EPIS=${EPIS:-20} W=${W:-20}
NEW="PACER_W_OCC=60 PACER_OCC_APPROACH=1 PACER_OCC_GOAL_R=1.5 PACER_V_NEAR=0.6 PACER_V_NEAR_R=1.5 PACER_V_NEAR_MODE=front"
F05="PACER_PLANNER=mppi PACER_MPPI_MODE=track PACER_W_TRACK=0.5 PACER_MPPI_K=256 PACER_MPPI_ONLY=1"
for V in ${VARIANTS:-base warm track}; do
  case $V in
    base) PL="PACER_PLANNER=" ;;
    warm) PL="PACER_PLANNER=mppi PACER_MPPI_MODE=warm" ;;
    track) PL="PACER_PLANNER=mppi PACER_MPPI_MODE=track" ;;
    filter) PL="PACER_PLANNER=mppi PACER_MPPI_MODE=filter" ;;
    only) PL="PACER_PLANNER= PACER_MPPI_ONLY=1" ;;   # controllo: avvii ridotti come f*, senza MPPI
    # sweep track (rev. 2026-12-22): tW = peso W_TRACK x100 con K=512 e tutti gli avvii; fW = K=256 e solo avvio MPPI
    t[0-9]*) PL="PACER_PLANNER=mppi PACER_MPPI_MODE=track PACER_W_TRACK=$(echo ${V#t} | sed 's/^\(.\)/\1./')" ;;
    f[0-9]*) PL="PACER_PLANNER=mppi PACER_MPPI_MODE=track PACER_W_TRACK=$(echo ${V#f} | sed 's/^\(.\)/\1./') PACER_MPPI_K=256 PACER_MPPI_ONLY=1" ;;
    # piani fermi (rev. 2026-12-22), tutte come f05: p = prova 3 (rischio come probabilita' oltre 0.8 s),
    # g = prova 4 (costo del fermo 1 s/s, cost-to-go terminale 4), pg = entrambe
    p05) PL="$F05 PACER_MPPI_RISK=prob" ;;
    g05) PL="$F05 PACER_MPPI_W_IDLE=1.0 PACER_MPPI_W_TERM=4.0" ;;
    pl05) PL="$F05 PACER_MPPI_RISK=prob PACER_MPPI_W_PROB=10" ;;   # peso della probabilita piu basso
    gi05) PL="$F05 PACER_MPPI_W_IDLE=2.0 PACER_MPPI_W_TERM=4.0" ;;
    gt05) PL="$F05 PACER_MPPI_W_IDLE=1.0 PACER_MPPI_W_TERM=6.0" ;;
    git05) PL="$F05 PACER_MPPI_W_IDLE=2.0 PACER_MPPI_W_TERM=6.0" ;;
    # NMPC leggero (rev. 2026-12-22, prova 1): come g05, costo NMPC solo inseguimento (+ goal con lg05)
    l05) PL="$F05 PACER_MPPI_W_IDLE=1.0 PACER_MPPI_W_TERM=4.0 PACER_NMPC_LITE=1" ;;
    lg05) PL="$F05 PACER_MPPI_W_IDLE=1.0 PACER_MPPI_W_TERM=4.0 PACER_NMPC_LITE=1 PACER_LITE_GOAL=6.0" ;;
    l10) PL="$F05 PACER_MPPI_W_IDLE=1.0 PACER_MPPI_W_TERM=4.0 PACER_NMPC_LITE=1 PACER_W_TRACK=1.0" ;;
    # vincoli convessificati attorno al piano MPPI (rev. 2026-12-22, prova 3), base g05; PLX aggiunge opzioni
    # (es. PLX="PACER_NMPC_LITE=1 PACER_LITE_GOAL=6.0" per il costo scelto con la prova 1)
    cx1) PL="$F05 PACER_MPPI_W_IDLE=1.0 PACER_MPPI_W_TERM=4.0 PACER_NMPC_CONVEX=1" ;;
    cx2) PL="$F05 PACER_MPPI_W_IDLE=1.0 PACER_MPPI_W_TERM=4.0 PACER_NMPC_CONVEX=2" ;;
    cx2s) PL="$F05 PACER_MPPI_W_IDLE=1.0 PACER_MPPI_W_TERM=4.0 PACER_NMPC_CONVEX=2 PACER_CONVEX_SOLVER=sqp" ;;
    cx1s) PL="$F05 PACER_MPPI_W_IDLE=1.0 PACER_MPPI_W_TERM=4.0 PACER_NMPC_CONVEX=1 PACER_CONVEX_SOLVER=sqp" ;;
    pg05) PL="$F05 PACER_MPPI_RISK=prob PACER_MPPI_W_IDLE=1.0 PACER_MPPI_W_TERM=4.0" ;;
  esac
  T=${TAGP:-mppi}_$V
  PL="$PL $PLX"
  env $NEW $PL METHODS_B=mxbet MODES=norm TAG=$T bash results/demo/run_v53_occ.sh
  env $NEW $PL METHODS_B=mxbet MODES=nonreact ERRATIC=0.05 TAG=${T}_stress bash results/demo/run_v53_occ.sh
done
echo done > results/demo/${TAGP:-mppi}.done
