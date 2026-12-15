"""Copia CONGELATA della versione di unicycle_nmpc_soft.solve_step_soft PRIMA
della correzione "il robot si può fermare" (§8.1 nota vault) — mantenuta
SOLO per rigenerare il confronto storico "prima/dopo" su richiesta esplicita
("nella nota lascia anche i grafici precedenti"). NON usata nella pipeline
corrente (mpc_ab_mission_soft.py importa la versione corretta in
unicycle_nmpc_soft.py). Bug qui riprodotto deliberatamente: un'unica
ottimizzazione L-BFGS-B dal warm start, nessun confronto con l'arresto."""
import numpy as np
from scipy.optimize import minimize

import unicycle_nmpc as hard_mpc
from unicycle_nmpc_soft import cost_fn_soft, pedestrian_cost_term, _unpack, set_dt   # noqa: F401,E402


def solve_step_soft_prefix(x0, goal, obstacles_soft, N, v_max, omega_max, lam, u_warm=None,
                              weights=(6.0, 0.15, 0.02, 0.05)):
    if u_warm is not None and len(u_warm) == N:
        x_init = u_warm.copy()
    else:
        x_init = np.tile([0.3 * v_max, 0.0], (N, 1))
    bounds = [(0.0, v_max), (-omega_max, omega_max)] * N
    res = minimize(cost_fn_soft, x_init.ravel(), args=(x0, N, goal, weights, obstacles_soft, lam),
                    method="L-BFGS-B", bounds=bounds, options={"maxiter": 100, "ftol": 1e-9})
    u_full = _unpack(res.x, N)
    pos = hard_mpc.rollout(x0, u_full)
    cost_ped = float(pedestrian_cost_term(pos, obstacles_soft))
    status = "optimal" if res.success else "suboptimal"
    return u_full[0].copy(), u_full, cost_ped, status
