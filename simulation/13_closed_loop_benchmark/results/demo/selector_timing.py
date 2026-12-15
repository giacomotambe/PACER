"""Tempo di calcolo del selettore aspettare/aggirare (rev. 2026-11-25): originale (select_strategy)
contro veloce (select_strategy_fast, simulazione senza ciclo), in ms di CPU, e tempo di solve_step
completo con il selettore veloce. Scene: persone a caso in 20x10 m attorno al robot (non tutte
rilevanti), con o senza una persona frontale in conflitto. Uso: python selector_timing.py"""
import os, sys, time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import clear_path_check as C   # noqa: E402
M = C.M
x0 = np.array([0., 0, 0]); g = np.array([12., 0])
rng = np.random.default_rng(1)


def crowd(J, conflict):
    obs = []
    if conflict:
        obs += C.obstacles(np.array([6.0, 0.1]), np.array([-1.2, 0.0]))
    while len(obs) < J:
        obs += C.obstacles(rng.uniform([-6, -5], [14, 5]), rng.normal(0, 0.8, 2))
    return obs


def cpu(f, n):
    t0 = time.perf_counter()
    for _ in range(n):
        M._STRAT_PREV["c"] = (0.0, 0); f()
    return 1e3 * (time.perf_counter() - t0) / n


print("persone conflitto | sel. originale | sel. veloce | rilevanti strategie | MPC solo | MPC + sel. veloce   [ms]")
for J in (1, 5, 10, 20, 40):
    for cf in (False, True):
        a = b = c0 = c1 = 0.0; rel = []
        for sc in range(8):
            obs = crowd(J, cf)
            a += cpu(lambda: M.select_strategy(x0, 0.8, 0.0, g, obs, 6, 1.0, 2.0), 20)
            b += cpu(lambda: M.select_strategy_fast(x0, 0.8, 0.0, g, obs, 6, 1.0, 2.0), 50)
            rel.append((M.select_strategy.last["n_peds"], M.select_strategy.last["n_cands"]))
            for strat in (False, True):
                M.configure(W_OCC=60.0, OCC_INFL=1.3, W_AHEAD=0.0, STRATEGY=strat, STRAT_FAST=True)
                M.solve_step(x0, 0.8, 0.0, g, obs, 6, 1.0, 2.0)
                t = cpu(lambda: M.solve_step(x0, 0.8, 0.0, g, obs, 6, 1.0, 2.0), 5)
                if strat:
                    c1 += t
                else:
                    c0 += t
        rel = np.array(rel)
        print(f"{J:7d} {str(cf):>9s} | {a / 8:10.1f}     | {b / 8:8.2f}    | {rel[:, 0].mean():6.1f} {rel[:, 1].mean():8.1f}   | "
              f"{c0 / 8:7.0f}  | {c1 / 8:7.0f}", flush=True)
