"""Per i problemi non risolti: stato IPOPT, iterazioni e tempo per ciascun avvio del multi-start."""
import collections
import time

import numpy as np

import prof_mpc as P

m = P.load_mod("nmpc_fast")
stats = collections.Counter()
rows = []
for scene in P.SCENES:
    for pr in P.problems(scene, 150):
        u0, ok, uf, mg, st = m.solve_step(pr["x0"], pr["v_mis"], pr["w_mis"], pr["goal"], pr["obstacles"], pr["N"],
                                          pr["v_max"], pr["omega_max"], u_warm=pr["u_warm"],
                                          halfplanes=pr["halfplanes"], statics=pr["statics"])
        if st == "optimal":
            # quale avvio ha vinto e quante iterazioni
            continue
        obs = m._prune(pr["x0"], pr["v_mis"], pr["v_max"], pr["obstacles"], pr["N"])
        N = pr["N"]
        (solver, gfun, lbg, ubg, n_rate), Jb, Hb, Sb = m._get(N, len(obs), len(pr["halfplanes"]), 0)
        d = pr["goal"] - pr["x0"][:2]
        Pv = m._params(pr["x0"], (pr["v_mis"], pr["w_mis"]), pr["goal"], obs, N, Jb, d / np.linalg.norm(d),
                       pr["x0"][:2], pr["halfplanes"], [], Hb, Sb)
        lbx = np.tile([0.0, -pr["omega_max"]], N); ubx = np.tile([pr["v_max"], pr["omega_max"]], N)
        ubx[2 * (N - 1)] = 0
        line = [scene, len(obs)]
        for ui in m._inits(pr["x0"], (pr["v_mis"], pr["w_mis"]), pr["goal"], N, pr["v_max"], pr["omega_max"],
                           pr["u_warm"]):
            t0 = time.perf_counter()
            solver(x0=np.clip(ui.ravel(), lbx, ubx), p=Pv, lbx=lbx, ubx=ubx, lbg=lbg, ubg=ubg)
            s = solver.stats()
            line.append((s["return_status"][:22], s["iter_count"], round((time.perf_counter() - t0) * 1e3)))
            stats[s["return_status"]] += 1
        rows.append(line)
for r in rows[:25]:
    print(r)
print(stats)
