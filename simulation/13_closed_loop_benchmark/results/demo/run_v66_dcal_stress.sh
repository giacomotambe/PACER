#!/bin/bash
# v66 (rev. 2026-11-30): D_cal di SOLO stress (shyS, episodi gia' generati per shyBS) e stress test con la
# versione candidata (occupazione + limite mirato), mxbet, 40 episodi: D_cal e prove dalle stesse condizioni.
cd "$(dirname "$0")/../.."
PY=${PY:-C:/Users/Giacomo/.venvs/pacer/Scripts/python}; [ -x "$PY" ] || PY=python   # fuori dal PC Windows: attivare prima il venv
for S in crossing sidewalk; do PACER_SCENE=$S $PY build_dcal_robot.py shyS_${S} > results/demo/build_shyS_${S}.log 2>&1; done
PACER_SCENE=open $PY build_dcal_robot.py shyS > results/demo/build_shyS.log 2>&1
NEW="PACER_W_OCC=60 PACER_OCC_APPROACH=1 PACER_OCC_GOAL_R=1.5 PACER_V_NEAR=0.6 PACER_V_NEAR_R=1.5 PACER_V_NEAR_MODE=front"
env $NEW DCALBASE=shyS MODES=nonreact ERRATIC=0.05 TAG=v66stress_s bash results/demo/run_v53_occ.sh
echo done > results/demo/v66.done
