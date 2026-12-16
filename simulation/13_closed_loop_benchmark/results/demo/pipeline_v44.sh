#!/bin/bash
# Catena (rev. 2026-11-20, §3s): attende il D_cal shyB, costruisce i pool base e pow, prova B completa, v44.
PY=${PY:-C:/Users/Giacomo/.venvs/pacer/Scripts/python}; [ -x "$PY" ] || PY=python   # fuori dal PC Windows: attivare prima il venv
OUT="$1"
while ! grep -q "shyB done" "$OUT" 2>/dev/null; do sleep 60; done
for T in shyB_crossing shyB_sidewalk shyB; do
  $PY build_dcal_robot.py $T > /dev/null
  PACER_SIGMA_POW=${G:-0.5} $PY build_dcal_robot.py $T ${T/shyB/shyBp} > /dev/null
done
$PY results/demo/shape_offline_B.py > results/demo/shape_offline_B.txt 2>&1
bash results/demo/run_v44_AB.sh
