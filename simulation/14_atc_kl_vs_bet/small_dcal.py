"""Variante con D_cal ridotto (n0 finestre estratte a caso, 20 ripetizioni):
caso hardware con poca shadow mode. Stesse metriche di atc_kl_vs_bet.py."""
import json, math, os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from atc_kl_vs_bet import run
d = np.load(os.path.join(HERE, "..", "data_raw_atc", "scores.npz"))
Rc, Rt, St = d["R_cal"], d["R_test"], d["S_test"]
out = []
for alpha in (0.1, 0.05):
    k = 1
    rc_all = Rc[:, 0][np.isfinite(Rc[:, 0])]; rt = Rt[:, 0]
    sq = np.sqrt(np.abs(np.linalg.det(St[:, 0]))); rstar = float(np.quantile(rt, 1 - alpha))
    for n0 in (100, 300, 1000):
        for m in ("static", "kl", "bet"):
            M, A, Q0, INF, BEL, QE = [], [], [], [], [], []
            for rep in range(20):
                rc = np.random.default_rng(rep).choice(rc_all, n0, replace=False)
                qs = run(m, rc, rt, alpha)
                fin = np.isfinite(qs)
                M.append(np.mean(rt > qs)); INF.append(np.mean(~fin))
                A.append(np.mean(math.pi * qs[fin] ** 2 * sq[fin]) if fin.any() else np.nan)
                Q0.append(qs[0]); QE.append(qs[-1]); BEL.append(np.mean(qs < rstar))
            r = dict(alpha=alpha, n0=n0, method=m, miscov=float(np.mean(M)), frac_inf=float(np.mean(INF)),
                     area=float(np.nanmean(A)), q_start=float(np.median(Q0)), q_end=float(np.mean(QE)),
                     frac_below_rstar=float(np.mean(BEL)))
            out.append(r)
            print(f"a={alpha} n0={n0:4d} {m:6s} miss={r['miscov']:.3f} q_start={r['q_start']:.2f} "
                  f"q_end={r['q_end']:.2f} %inf={100*r['frac_inf']:.0f} area={r['area']:.3f} below_r*={r['frac_below_rstar']:.3f}", flush=True)
json.dump(out, open(os.path.join(HERE, "results_small_dcal.json"), "w"), indent=1)
