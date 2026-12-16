"""
Fase A (costosa, eseguita UNA sola volta): forward pass del predittore su
tutte le finestre di D_cal (Split2, warm start) e dello stream di test
concatenato (Split3), calcolo dello score di Mahalanobis R_k e di Sigma_k
per k=1..H. I risultati vengono salvati su disco (npz) cosi' la fase B
(§4 spec: aggiornamento online di QUANTILE_TUPAC, ripetuta per ogni
variante di h(t)) puo' essere eseguita piu' volte senza rifare l'inferenza.
"""
import os
import sys
import time
import numpy as np
import yaml

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")))
import percorsi  # noqa: E402  (librerie condivise, configurazione, modelli)
from online_loop_atc import load_everything, predict_window, ROOT   # noqa: E402
from nonconformity import mahalanobis_score                       # noqa: E402


def compute_all_scores(model, windows, H):
    """Ritorna r (n,H), Sigma (n,H,2,2), mu (n,H,2), truth (n,H,2)."""
    n = len(windows)
    R = np.zeros((n, H))
    S = np.zeros((n, H, 2, 2))
    Mu = np.zeros((n, H, 2))
    Truth = np.zeros((n, H, 2))
    for i, w in enumerate(windows):
        mu_abs, Sigma = predict_window(model, w)
        truth = w["pred_abs"][:, w["primary_idx"], :]
        for k in range(1, H + 1):
            R[i, k - 1] = mahalanobis_score(truth[k - 1], mu_abs[k - 1], Sigma[k - 1])
        S[i] = Sigma
        Mu[i] = mu_abs
        Truth[i] = truth
    return R, S, Mu, Truth


def main():
    cfg = yaml.safe_load(open(percorsi.CONFIG_ATC))
    H = cfg["H"]
    model, cal_windows, stream, n_traj, all_sites, splits = load_everything(cfg)
    print(f"D_cal: {len(cal_windows)} finestre | stream test: {len(stream)} finestre "
          f"({n_traj} traiettorie indipendenti)")

    t0 = time.time()
    R_cal, S_cal, Mu_cal, Truth_cal = compute_all_scores(model, cal_windows, H)
    print(f"scores D_cal calcolati in {time.time()-t0:.1f}s")

    t0 = time.time()
    R_test, S_test, Mu_test, Truth_test = compute_all_scores(model, stream, H)
    print(f"scores stream test calcolati in {time.time()-t0:.1f}s")

    os.makedirs(os.path.join(ROOT, "results"), exist_ok=True)
    np.savez_compressed(os.path.join(ROOT, "results/scores.npz"),
                         R_cal=R_cal, S_cal=S_cal, R_test=R_test, S_test=S_test,
                         Mu_test=Mu_test, Truth_test=Truth_test,
                         H=H, n0=len(cal_windows), n_test=len(stream), n_traj=n_traj)
    print("salvato results/scores.npz")


if __name__ == "__main__":
    main()
