# Unicycle MPC — rigid constraint

NMPC controller (mpc/unicycle_nmpc.py) using the TUPAC-calibrated
confidence ellipses as hard inequality constraints (SLSQP solver), with an
explicit stop fallback when the moving trajectory is infeasible. Canonical
mission script: experiment/mpc_ab_mission_threaded.py, with the online
TUPAC quantile update running on a separate thread
(mpc/calibration_worker.py) to decouple it from the control loop. Live
visualizations in visualization/. Full spec in spec_mpc_unicycle.md.
