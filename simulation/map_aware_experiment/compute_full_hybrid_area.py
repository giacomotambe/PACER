"""Calcola l'area reale (flood-fill) del metodo ibrido (BET-TUPAC, cap=1.0)
per TUTTE le 2700 finestre x 12 k del test set (32400 query) invece che su
un campione, ora che fast_geodesic.py rende ogni query ~29x piu' veloce
(~4-5 ms invece di ~137 ms) grazie al precompute offline della griglia
mappa."""
import os
import time
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
from fast_geodesic import precompute_map_grid, hybrid_reachable_mask_fast  # noqa: E402

H = 12
CAP = 1.0
OUT = os.path.join(HERE, "hybrid_area_full.npz")

xs_g, ys_g, free_g = precompute_map_grid()

hyb = np.load(os.path.join(HERE, "hybrid_calibration.npz"))
scores = np.load(os.path.join(HERE, "scores_compare.npz"))
sigma_all = scores["sigma"]
mu_all = scores["mu"]
test_idx = hyb[f"C{CAP}_bet_test_idx"]
q_all = hyb[f"C{CAP}_bet_q"]
n_test = len(test_idx)

print(f"calcolo area reale map-aware per TUTTE le {n_test} finestre x {H} k = {n_test*H} query...")
t0 = time.time()
areas = np.full((n_test, H), np.nan)
for t in range(n_test):
    gi = int(test_idx[t])
    for k in range(1, H + 1):
        q = float(q_all[t, k - 1])
        if not np.isfinite(q) or q <= 0:
            areas[t, k - 1] = 0.0 if q == 0 else np.inf
            continue
        mu = mu_all[gi, k - 1]
        Sigma = sigma_all[gi, k - 1]
        _, _, _, a = hybrid_reachable_mask_fast(mu, Sigma, q, CAP, xs_g, ys_g, free_g)
        areas[t, k - 1] = a
    if (t + 1) % 300 == 0:
        elapsed = time.time() - t0
        eta = elapsed / (t + 1) * (n_test - t - 1)
        print(f"  {t+1}/{n_test}  elapsed={elapsed:.1f}s  eta={eta:.1f}s")

print(f"fatto, elapsed totale={time.time()-t0:.1f}s")
np.savez_compressed(OUT, areas=areas, test_idx=test_idx)
print("saved", OUT)
fin = np.isfinite(areas)
print("area mediana per k:")
for k in range(H):
    col = areas[:, k][fin[:, k]]
    print(f"  k={k+1:2d}  mediana={np.median(col):7.3f} m^2  n_finite={len(col)}/{n_test}")
