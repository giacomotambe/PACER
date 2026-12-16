#!/bin/bash
# Baseline conformal PID (alpha=0.1) + sweep di alpha (rev. 2026-11-10).
# Stessi flag e seed accoppiati della v4 (evasivo + pedoni reattivi, 100 episodi).
set -e
PY=${PY:-C:/Users/Giacomo/.venvs/pacer/Scripts/python}; [ -x "$PY" ] || PY=python   # fuori dal PC Windows: attivare prima il venv
cd "$(dirname "$0")"
PACER_ALPHA_TOT=0.1 $PY run_benchmark.py --episodes 100 --densities 5 10 20 --methods pid \
  --evasive --reactive --workers 10 --out results/episodes_v4_pid.jsonl
for A in 0.05 0.2; do
  PACER_ALPHA_TOT=$A $PY run_benchmark.py --episodes 100 --densities 5 10 20 --methods static pid kl bet \
    --evasive --reactive --workers 10 --out results/episodes_v5_alpha${A}.jsonl
done
echo DONE
