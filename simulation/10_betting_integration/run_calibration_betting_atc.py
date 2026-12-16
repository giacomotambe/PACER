"""
Fase B con QUANTILE_TUPAC-BET (§13 nota CMD) al posto della versione KL —
run ANALOGA a run_calibration.py: STESSO dataset (11 siti, ETH/UCY + 3
giornate ATC), STESSO predittore gia' allenato, STESSO D_cal (Split 2) e
STESSO stream di test concatenato (Split 3, 4013 finestre/1073 traiettorie
indipendenti) — riusa `results/scores.npz`, gia' calcolato una volta da
compute_scores.py per la run KL, NESSUNA nuova inferenza del predittore.
Cambia SOLO l'algoritmo di tracking del quantile online, cosi' il confronto
KL vs BET isola esattamente l'effetto dell'algoritmo, non del dataset.

Warm-start (D_cal) alimentato al tracker in ordine CASUALE (seed fisso per
offset k) invece che ordinato — vedi avviso in quantile_tupac_betting.py:
il pool ordinato violerebbe (CMD) durante il warm-up. R_cal come salvato in
scores.npz e' gia' nell'ordine di costruzione delle finestre (non ordinato
per valore), ma si rimescola comunque per eliminare qualunque struttura
residua legata all'ordine sito/traiettoria (stessa cautela di
10_betting_integration/online_loop_betting.py::warmup_scores_random_order).
"""
import os
import sys
import time
import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")))
import percorsi  # noqa: E402  (librerie condivise, configurazione, modelli)
from quantile_tupac_betting import BettingQuantileTracker   # noqa: E402
from nonconformity import ellipse_area                          # noqa: E402

ROOT = os.path.abspath(os.path.dirname(__file__))

WARMUP_SHUFFLE_SEED = 999   # fisso, diverso per ciascun k (WARMUP_SHUFFLE_SEED + k)


def run(cfg_alpha, cfg_delta, H):
    alpha_win = cfg_alpha / H

    data = np.load(percorsi.SCORES_ATC)
    R_cal, R_test, S_test = data["R_cal"], data["R_test"], data["S_test"]
    n0 = int(data["n0"])
    n_test = int(data["n_test"])

    out = {k: {"t": [], "r": [], "q_bet": [], "cov_bet": [], "area_bet": []}
           for k in range(1, H + 1)}

    t0 = time.time()
    for k in range(1, H + 1):
        rng = np.random.default_rng(WARMUP_SHUFFLE_SEED + k)
        warm_scores = rng.permutation(R_cal[:, k - 1]).tolist()

        tracker = BettingQuantileTracker(alpha_win, cfg_delta)
        tracker.warmup(warm_scores)

        for t_glob in range(n_test):
            r = float(R_test[t_glob, k - 1])
            q_bet = tracker.update(r)
            Sigma_k = S_test[t_glob, k - 1]
            out[k]["t"].append(t_glob + k)
            out[k]["r"].append(r)
            out[k]["q_bet"].append(q_bet)
            out[k]["cov_bet"].append(bool(r <= q_bet))
            out[k]["area_bet"].append(ellipse_area(Sigma_k, q_bet))
        print(f"  BET k={k:2d}/{H}  ({time.time()-t0:.0f}s)")

    return out, n0, n_test


def save(out, H, path):
    arrs = {}
    for k in range(1, H + 1):
        for key in ["t", "r", "q_bet", "cov_bet", "area_bet"]:
            arrs[f"k{k}_{key}"] = np.array(out[k][key])
    np.savez_compressed(path, **arrs, H=H)


if __name__ == "__main__":
    import yaml
    cfg = yaml.safe_load(open(percorsi.CONFIG_ATC))
    os.makedirs(os.path.join(ROOT, "results"), exist_ok=True)
    out, n0, n_test = run(cfg["alpha"], cfg["delta"], cfg["H"])
    save(out, cfg["H"], os.path.join(ROOT, "results/calib_betting.npz"))
    print(f"salvato results/calib_betting.npz  (n0={n0}, n_test={n_test})")
