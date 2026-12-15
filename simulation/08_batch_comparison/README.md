# Batch comparison — hard vs soft over many independent pedestrian scenes

Runs both MPC controllers (06_mpc_hard, 07_mpc_soft) over many independent
A->B missions with the same start/goal, the same TUPAC calibration (built
once, as the method intends — calibrate offline, apply online to many
streams), but a different pedestrian-generation seed per mission. For each
seed, hard and soft start from the same pedestrian scene and the same
initial calibration state (an independent copy of the online pool, so runs
never influence each other) — a paired, not just aggregate, comparison.

- `mpc_batch_compare.py` — runs N missions per controller (default 40),
  reusing `predict_all`/`schedule_calibration`/`resolve_maturations` from
  06_mpc_hard's mission script and `build_obstacles`/`build_obstacles_soft`
  from each controller's own module; writes `results/mpc_batch_compare.json`.
- `plot_batch_compare.py` — builds the comparison tables (aggregate stats,
  per-cycle outcome breakdown, paired per-scene table) and plots (box
  plots, paired scatter, outcome stacked bars, ECDF).

This script imports directly from `06_mpc_hard/experiment/` and
`07_mpc_soft/`, so to run it standalone those two folders' contents need to
be on the same Python path (they are siblings in the original project
tree — see the top-level README for how the folders map to one source
tree).
