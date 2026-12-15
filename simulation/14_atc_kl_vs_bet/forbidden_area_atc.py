"""Area della regione VIETATA al robot su ATC (rev. 2026-11-11).

Per ogni finestra di test e metodo, con il q usato in quell'istante:
  A_mink = area(ellisse di coverage (+) disco di raggio L)
         = pi q^2 sqrt(det S) + L * perimetro(ellisse) + pi L^2   (formula di Steiner, esatta)
  A_mpc  = area dell'ellisse allargata usata come vincolo dall'MPC,
           c = q + L / sqrt(lambda_min):  pi c^2 sqrt(det S)  (sovrainsieme di A_mink)
Per "none" (q = 0): A_mink = pi L^2, A_mpc = pi L^2 sqrt(lambda_max / lambda_min).
"""
import json, math, os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from atc_kl_vs_bet import run

L = 0.6


def areas(S, q):
    lam = np.linalg.eigvalsh(S)                      # (n,2) crescenti
    lam = np.maximum(lam, 1e-9)
    a, b = q * np.sqrt(lam[:, 1]), q * np.sqrt(lam[:, 0])
    h = ((a - b) / np.maximum(a + b, 1e-12)) ** 2
    per = math.pi * (a + b) * (1 + 3 * h / (10 + np.sqrt(4 - 3 * h)))   # Ramanujan II
    sq = np.sqrt(lam[:, 0] * lam[:, 1])
    a_cov = math.pi * q ** 2 * sq
    a_mink = a_cov + L * per + math.pi * L ** 2
    c = q + L / np.sqrt(lam[:, 0])
    a_mpc = math.pi * c ** 2 * sq
    return a_cov, a_mink, a_mpc


def main():
    d = np.load(os.path.join(HERE, "..", "data_raw_atc", "scores.npz"))
    Rc, Rt, St = d["R_cal"], d["R_test"], d["S_test"]
    out = []
    for alpha in (0.1, 0.05):
        for k in (1, 4, 8):
            rc = Rc[:, k - 1][np.isfinite(Rc[:, k - 1])]; rt = Rt[:, k - 1]; S = St[:, k - 1]
            for m in ("none", "static", "aci", "pid", "kl", "bet"):
                qs = np.zeros(len(rt)) if m == "none" else run(m, rc, rt, alpha)
                ok = np.isfinite(qs)
                ac, am, ap = areas(S[ok], qs[ok])
                r = dict(alpha=alpha, k=k, method=m, cov=float(ac.mean()), mink=float(am.mean()),
                         mpc=float(ap.mean()), mpc_median=float(np.median(ap)))
                out.append(r)
                print(f"a={alpha} k={k} {m:6s} cov={r['cov']:.3f} vietata(Mink)={r['mink']:.3f} "
                      f"vincolo MPC={r['mpc']:.3f} (mediana {r['mpc_median']:.3f})", flush=True)
    json.dump(out, open(os.path.join(HERE, "results_forbidden_area_atc.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
