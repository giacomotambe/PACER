# Unicycle MPC — soft cost (constant-area Gaussians)

Alternative NMPC controller (mpc/unicycle_nmpc_soft.py,
mpc/pedestrian_cost.py) with no inequality constraints: each pedestrian
enters the cost as a constant-area 2D Gaussian term instead. Always
solvable, no notion of infeasibility. Unit tests in
experiment/verify_pedestrian_cost.py (constant area, C(gamma)=2 at
gamma=2, always solvable where the rigid constraint fails, monotonicity in
lambda, the robot can actually stop, the real-distance clearance term
below). Canonical mission script: experiment/mpc_ab_mission_soft.py.
experiment/fixture_crowd_scenario.npz is a frozen snapshot of one real
mission cycle, used by test 6 to reproduce the crowd scenario exactly.

Extra safety term (mpc/unicycle_nmpc_soft.py::clearance_cost_term): the
constant-area Gaussian cost is a normalized density, so at a few sigma
(which can be as little as ~1.5 m in real distance when the near-term
prediction is tight and confident) its value is numerically negligible by
construction — a crowded but "outside the ellipse" encounter can produce
almost no gradient to slow down. A separate quadratic penalty in real
Euclidean distance (d_safe=2.0 m, restricted to the first k_near=2 MPC
steps so a distant, non-threatening pedestrian's noisier far-horizon
prediction near the goal can never stall the robot) fixes this without
changing mission duration.

archive_prefix_reference/: FROZEN copies of the code as it was BEFORE the
"the robot can stop" fix — kept only to regenerate the historical
before/after comparison, not part of the current pipeline.
