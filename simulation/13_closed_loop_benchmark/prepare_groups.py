"""D_cal per Mondrian (rev. 2026-11-12): rigenera le STESSE finestre di prepare.py
(stessi seed, simulazione deterministica) e salva, per ogni finestra, gli score
k=1..N_MPC e la feature di gruppo calcolata solo dall'input del predittore:

  n_vicini = altri pedoni della finestra entro R_NEAR all'ultimo istante osservato

Stessa definizione usata online (run_benchmark.py, sulla finestra di build_window)
e in ROS2: dipende solo da cio' che e' noto al tempo di emissione.
Verifica che gli score ordinati coincidano con results/dcal_pools.npz.
Output: results/dcal_groups.npz  (k1..kN: score, n_near: int per finestra)
"""
import os
import time

import numpy as np
import torch
import yaml

import common as C
from generate_dataset import generate_pool                    # noqa: E402
from online_loop import predict_window                         # noqa: E402
from nonconformity import mahalanobis_score                    # noqa: E402
from social_stgcnn import SocialSTGCNN                         # noqa: E402
from generate_dataset import OBS_LEN, PRED_LEN                 # noqa: E402
from prepare import N_PEDS, N_RUNS_CAL, SEED_CAL               # noqa: E402

OUT = os.path.join(C.RESULTS, "dcal_groups.npz")


n_near_window = C.n_near_window


def main():
    cfg = yaml.safe_load(open(C.CONFIG))
    sfm_cfg = dict(cfg["sfm"])
    sfm_cfg.update(cfg["scenarios"]["open_field"])
    model = SocialSTGCNN(obs_len=OBS_LEN, pred_len=PRED_LEN, hidden_dim=cfg["predictor"]["hidden_dim"])
    model.load_state_dict(torch.load(C.PREDICTOR))
    model.eval()
    t0 = time.time()
    cal = generate_pool(sfm_cfg, N_RUNS_CAL, N_PEDS, seed0=SEED_CAL, scenario="open_field")
    S = np.zeros((len(cal), C.N_MPC))
    G = np.zeros(len(cal), dtype=int)
    for i, w in enumerate(cal):
        mu, Sig = predict_window(model, w)
        truth = w["pred_abs"][:, w["primary_idx"], :]
        for k in range(1, C.N_MPC + 1):
            S[i, k - 1] = mahalanobis_score(truth[k - 1], mu[k - 1], Sig[k - 1])
        G[i] = n_near_window(w["obs_abs"], w["primary_idx"])
    old = np.load(C.DCAL)
    for k in range(1, C.N_MPC + 1):
        err = np.max(np.abs(np.sort(S[:, k - 1]) - np.asarray(old[f"k{k}"])))
        print(f"k={k}: max |score - dcal_pools| = {err:.2e}")
    np.savez(OUT, n_near=G, **{f"k{k}": S[:, k - 1] for k in range(1, C.N_MPC + 1)})
    print(f"{len(cal)} finestre ({time.time() - t0:.0f}s) -> {OUT}")
    for g in (0, 1):
        m = (G >= 1) if g else (G == 0)
        print(f"gruppo {'>=1 vicino' if g else '0 vicini'}: n={m.sum()}  "
              + "  ".join(f"q(k={k})={np.quantile(S[m, k - 1], 1 - (C.ALPHA_TOT / C.N_MPC if k == 1 else C.ALPHA_LONG)):.2f}"
                          for k in range(1, C.N_MPC + 1)))


if __name__ == "__main__":
    main()
