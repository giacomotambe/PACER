"""
Fase B: aggiornamento online (§4 spec / §12.5 nota), a partire dagli score
gia' calcolati da compute_scores.py. Eseguita una volta per ciascuna
variante di h(t) (punto 4 §5 spec). Confronta TUPAC (Teorema 2.3, KL),
TUC (Teorema 2.2, Hoeffding — baseline approssimata, vedi
calibration/quantile_tupac.py) e split-conformal statico (baseline §5).
"""
import os
import sys
import bisect
import time
import argparse
import numpy as np
import yaml

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")))
import percorsi  # noqa: E402  (librerie condivise, configurazione, modelli)
from quantile_tupac import HFunction, quantile_from_sorted_pool, static_split_conformal_quantile  # noqa: E402
from nonconformity import ellipse_area   # noqa: E402

ROOT = percorsi.COMMON


def run(h_kind, cfg):
    H = cfg["H"]
    alpha, delta = cfg["alpha"], cfg["delta"]
    alpha_win = alpha / H
    h = HFunction(h_kind, mode=cfg.get("h_peaked_mode", 150))

    data = np.load(percorsi.SCORES_ATC)
    R_cal, S_cal = data["R_cal"], data["S_cal"]
    R_test, S_test = data["R_test"], data["S_test"]
    n0 = int(data["n0"])
    n_test = int(data["n_test"])

    out = {k: {"t": [], "r": [], "q_tupac": [], "cov_tupac": [], "q_tuc": [], "cov_tuc": [],
                "q_static": None, "cov_static": [], "area_tupac": [], "area_static": []}
           for k in range(1, H + 1)}

    t0 = time.time()
    for k in range(1, H + 1):
        pool = sorted(R_cal[:, k - 1].tolist())
        q_static = static_split_conformal_quantile(np.array(pool), alpha_win)
        out[k]["q_static"] = q_static
        s = n0
        for t_glob in range(n_test):
            r = float(R_test[t_glob, k - 1])
            bisect.insort(pool, r)
            s += 1
            pool_arr = np.array(pool)
            q_tupac = quantile_from_sorted_pool(pool_arr, s, alpha_win, delta, h, t0=0, bound="kl")
            q_tuc = quantile_from_sorted_pool(pool_arr, s, alpha_win, delta, h, t0=0, bound="hoeffding")
            Sigma_k = S_test[t_glob, k - 1]
            out[k]["t"].append(t_glob + k)
            out[k]["r"].append(r)
            out[k]["q_tupac"].append(q_tupac)
            out[k]["cov_tupac"].append(bool(r <= q_tupac))
            out[k]["q_tuc"].append(q_tuc)
            out[k]["cov_tuc"].append(bool(r <= q_tuc))
            out[k]["cov_static"].append(bool(r <= q_static))
            out[k]["area_tupac"].append(ellipse_area(Sigma_k, q_tupac))
            out[k]["area_static"].append(ellipse_area(Sigma_k, q_static))
        print(f"  h={h_kind} k={k:2d}/{H}  ({time.time()-t0:.0f}s)")

    return out, n0, n_test


def save(out, H, path):
    arrs = {}
    for k in range(1, H + 1):
        for key in ["t", "r", "q_tupac", "cov_tupac", "q_tuc", "cov_tuc", "cov_static",
                     "area_tupac", "area_static"]:
            arrs[f"k{k}_{key}"] = np.array(out[k][key])
        arrs[f"k{k}_q_static"] = np.array(out[k]["q_static"])
    np.savez_compressed(path, **arrs, H=H)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--h", required=True, choices=["heavy_tail", "peaked"])
    args = ap.parse_args()
    cfg = yaml.safe_load(open(percorsi.CONFIG_ATC))
    os.makedirs(os.path.join(ROOT, "results"), exist_ok=True)
    out, n0, n_test = run(args.h, cfg)
    save(out, cfg["H"], os.path.join(ROOT, f"results/calib_{args.h}.npz"))
    print(f"salvato results/calib_{args.h}.npz  (n0={n0}, n_test={n_test})")
