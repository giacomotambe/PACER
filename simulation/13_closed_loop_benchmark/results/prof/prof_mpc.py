"""Profilazione offline di MPC v2: stessi problemi (dump dal benchmark) per varianti diverse.
uso: python prof_mpc.py variante [max_problemi_per_scena]"""
import importlib.util
import json
import os
import pickle
import sys
import time

import numpy as np

SP = os.path.dirname(os.path.abspath(__file__))
PROF = r"C:\Users\Giacomo\Desktop\phd_obsidian\phd\Claude outputs\pacer-tupac-code\13_closed_loop_benchmark\results\prof"
os.environ.pop("PACER_DUMP", None)


def load_mod(name):
    spec = importlib.util.spec_from_file_location(name, os.path.join(SP, name + ".py"))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def problems(scene, nmax):
    out = []
    with open(os.path.join(PROF, f"dump_{scene}.pkl"), "rb") as fh:
        while True:
            try:
                out.append(pickle.load(fh))
            except EOFError:
                break
    idx = np.linspace(0, len(out) - 1, min(nmax, len(out))).astype(int)
    return [out[i] for i in idx]


def cost(m, pr, u):
    x = m.rollout(pr["x0"], u)
    wg, ws, wu, wdu = m.WEIGHTS
    g = pr["goal"]
    return float(wg * np.sum((x[-1] - g) ** 2) + ws * np.sum((x - g) ** 2) + wu * np.sum(u ** 2)
                 + wdu * np.sum(np.diff(u, axis=0) ** 2))


SCENES = os.environ.get("SCENES", "crossing,sidewalk,open").split(",")
VARIANTS = {
    "old": ("nmpc_old", {}),
    "prune": ("nmpc_fast", {}),
    "noprune": ("nmpc_fast", {"PRUNE": False}),
    "prune_it25": ("nmpc_fast", {"IPOPT_EXTRA": {"max_iter": 25}}),
    "prune_adapt": ("nmpc_fast", {"IPOPT_EXTRA": {"mu_strategy": "adaptive"}}),
    "prune_ws": ("nmpc_fast", {"IPOPT_EXTRA": {"warm_start_init_point": "yes", "mu_init": 1e-3}}),
    "prune_budget": ("nmpc_fast", {"T_BUDGET": 0.2}),
    "p50lazy": ("nmpc_cur", {"MAX_ITER": 50, "MULTISTART": "lazy", "_rebuild": 1}),
    "p50lazy_b25": ("nmpc_cur", {"MAX_ITER": 50, "MULTISTART": "lazy", "T_BUDGET": 0.25}),
    "final": ("nmpc_fast", {"IPOPT_EXTRA": {"max_iter": 30}, "T_BUDGET": 0.1}),
    "final_1s": ("nmpc_fast", {"IPOPT_EXTRA": {"max_iter": 30}, "MULTISTART": "0"}),
    "final_ws": ("nmpc_fast", {"IPOPT_EXTRA": {"max_iter": 30, "warm_start_init_point": "yes", "mu_init": 1e-3}, "T_BUDGET": 0.1}),
}

if __name__ == "__main__":
    var = sys.argv[1]
    nmax = int(sys.argv[2]) if len(sys.argv) > 2 else 150
    modname, cfg = VARIANTS[var]
    m = load_mod(modname)
    for k, v in cfg.items():
        setattr(m, k, v)
    res = []
    for scene in SCENES:
        prs = problems(scene, nmax)
        # riscalda la cache dei solutori (la costruzione non conta)
        for pr in prs[:3]:
            m.solve_step(pr["x0"], pr["v_mis"], pr["w_mis"], pr["goal"], pr["obstacles"], pr["N"], pr["v_max"],
                         pr["omega_max"], u_warm=pr["u_warm"], path_dir=pr["path_dir"], path_org=pr["path_org"],
                         halfplanes=pr["halfplanes"], statics=pr["statics"])
        for i, pr in enumerate(prs):
            args = (pr["x0"], pr["v_mis"], pr["w_mis"], pr["goal"], pr["obstacles"], pr["N"], pr["v_max"],
                    pr["omega_max"])
            kw = dict(u_warm=pr["u_warm"], path_dir=pr["path_dir"], path_org=pr["path_org"],
                      halfplanes=pr["halfplanes"], statics=pr["statics"])
            m.solve_step(*args, **kw)          # una volta per compilare la taglia se nuova
            t0 = time.perf_counter()
            u0, ok, uf, mg, st = m.solve_step(*args, **kw)
            dt = time.perf_counter() - t0
            n_act = len(m._prune(pr["x0"], pr["v_mis"], pr["v_max"], pr["obstacles"], pr["N"])) \
                if hasattr(m, "_prune") else len(pr["obstacles"])
            res.append(dict(scene=scene, i=i, t=dt, status=st, u0=[float(a) for a in u0], cost=cost(m, pr, uf),
                            n_obs=len(pr["obstacles"]), n_act=n_act))
    with open(os.path.join(PROF, f"prof_{var}.json"), "w") as fh:
        json.dump(res, fh)
    for scene in SCENES:
        r = [x for x in res if x["scene"] == scene]
        t = np.array([x["t"] for x in r]) * 1e3
        print(f"{var:12s} {scene:9s} n={len(r)} mean {t.mean():6.1f} ms  p95 {np.percentile(t, 95):6.1f}  "
              f"max {t.max():6.1f}  opt {np.mean([x['status'] == 'optimal' for x in r]) * 100:5.1f}%  "
              f"obs {np.mean([x['n_obs'] for x in r]):.1f} -> {np.mean([x['n_act'] for x in r]):.1f}")
