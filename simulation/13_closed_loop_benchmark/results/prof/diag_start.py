import collections, numpy as np, prof_mpc as P
m = P.load_mod("nmpc_fast")
c = collections.Counter(); its = []
for scene in P.SCENES:
    for pr in P.problems(scene, 150):
        m.solve_step.last_start = None
        u0, ok, uf, mg, st = m.solve_step(pr["x0"], pr["v_mis"], pr["w_mis"], pr["goal"], pr["obstacles"], pr["N"],
                                          pr["v_max"], pr["omega_max"], u_warm=pr["u_warm"], halfplanes=pr["halfplanes"])
        if st == "optimal":
            c[m.solve_step.last_start[0]] += 1; its.append(m.solve_step.last_start[1])
print("start vincente", c); its = np.array(its)
print("iter: mediana", np.median(its), "p90", np.percentile(its, 90), "p99", np.percentile(its, 99), ">25:", np.mean(its > 25), ">15:", np.mean(its > 15))
