"""
Budget di violazione (CMD) - §13.9.3 - sui dati ATC REALI (i punteggi gia'
calcolati dal predittore vero, ETH/UCY+ATC, riusati da
Claude outputs/pacer-tupac-code/data_raw_atc/scores.npz - lo stesso file che
run_calibration_betting_atc.py userebbe: n0=9906, n_test=4013, H=12,
identico al report TUPAC-ATC Risultati.md).

Qui i dati sono UN'UNICA realizzazione con UN SOLO ordine reale dello stream
di test (quello effettivamente usato nel deployment) - non e' un generatore
sintetico ripetibile ne' ha piu' "traiettorie" riordinabili come in SFM
(qui abbiamo solo gli score finali, non le finestre/traiettorie originali).
Quindi: B e' calcolato UNA VOLTA sull'ordine reale; la null di permutazione
e' costruita con N_PERM=200 permutazioni indipendenti dello stesso insieme
di punteggi, dando una vera distribuzione empirica contro cui confrontare
B (p-value di permutazione, non un'approssimazione normale).
"""
import bisect
import os
import sys
import json
import math
import time
import numpy as np

alpha, delta, H = 0.1, 0.1, 12
alpha_win = alpha / H
LOG_TARGET = math.log(1.0 / delta)
LAM_BOUND = 1.0 / (1 - alpha_win) - 1e-9
N_PERM = 30


def run_betting_tv(R):
    T = len(R)
    sorted_R, weights = [], []
    C = 0.0
    Y_sum, Y_n = 1.0, 2.0
    q_prev = math.inf
    lam_hist = np.empty(T)
    Y_hist = np.empty(T)
    for t in range(T):
        m_hat = Y_sum / Y_n
        lam = (m_hat - (1 - alpha_win)) / (alpha_win * (1 - alpha_win))
        lam = 0.0 if lam < 0.0 else (LAM_BOUND if lam > LAM_BOUND else lam)
        lam_hist[t] = lam
        Rt = R[t]
        Yt = 1.0 if Rt <= q_prev else 0.0
        Y_hist[t] = Yt
        Y_sum += Yt
        Y_n += 1.0
        w = math.log(1 + lam * alpha_win) - math.log(1 - lam * (1 - alpha_win))
        C += math.log(1 - lam * (1 - alpha_win))
        idx = bisect.bisect_left(sorted_R, Rt)
        sorted_R.insert(idx, Rt)
        weights.insert(idx, w)
        thresh = LOG_TARGET - C
        if not weights or thresh > sum(weights):
            q_t = math.inf
        else:
            cum = np.cumsum(weights)
            pos = int(np.searchsorted(cum, thresh, side="left"))
            q_t = sorted_R[pos] if pos < len(cum) else math.inf
        q_prev = q_t
    return lam_hist, Y_hist


def tv_budget(R, lam_hist, Y_hist, lag=3, win=5, n_folds=5, seed=0):
    T = len(R)
    start = max(lag, win)
    idx_all = np.arange(start, T)
    X = np.stack([np.ones(len(idx_all)), R[idx_all - 1], R[idx_all - 2], R[idx_all - 3],
                  np.array([np.mean(R[s - win:s]) for s in idx_all]),
                  np.array([np.std(R[s - win:s]) for s in idx_all])], axis=1)
    y = Y_hist[idx_all]
    rng = np.random.default_rng(seed)
    folds = rng.integers(0, n_folds, size=len(idx_all))
    p_hat = np.empty(len(idx_all))
    for f in range(n_folds):
        train, test = folds != f, folds == f
        if train.sum() < X.shape[1] + 1 or test.sum() == 0:
            p_hat[test] = 1 - alpha_win
            continue
        beta, *_ = np.linalg.lstsq(X[train], y[train], rcond=None)
        p_hat[test] = np.clip(X[test] @ beta, 0.0, 1.0)
    tv_hat = np.abs(p_hat - (1 - alpha_win))
    return float(np.sum(lam_hist[idx_all] * tv_hat))


t0 = time.time()
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")))
import percorsi  # noqa: E402  (librerie condivise, configurazione, modelli)
data = np.load(percorsi.SCORES_ATC)
R_cal, R_test = data["R_cal"], data["R_test"]
n0, n_test = int(data["n0"]), int(data["n_test"])
print(f"n0={n0}, n_test={n_test}, H={H}")

rng_master = np.random.default_rng(2026)
report = {}
print(f"{'k':>3}{'B (reale)':>12}{'mean B0':>10}{'p-value perm':>14}{'log_target':>12}")
for k in range(1, H + 1):
    warm = rng_master.permutation(R_cal[:, k - 1]).tolist()
    R_real = np.array(warm + R_test[:, k - 1].tolist())

    lam_hist, Y_hist = run_betting_tv(R_real)
    B = tv_budget(R_real, lam_hist, Y_hist)

    B0_list = np.empty(N_PERM)
    for i in range(N_PERM):
        perm = rng_master.permutation(len(R_real))
        R_perm = R_real[perm]
        lam0, Y0 = run_betting_tv(R_perm)
        B0_list[i] = tv_budget(R_perm, lam0, Y0, seed=i)

    p_val = float((np.sum(B0_list >= B) + 1) / (N_PERM + 1))
    report[k] = {"B": B, "mean_B0": float(np.mean(B0_list)), "std_B0": float(np.std(B0_list)),
                 "p_value_perm": p_val, "log_target": LOG_TARGET}
    print(f"{k:>3}{B:>12.3f}{np.mean(B0_list):>10.3f}{p_val:>14.4f}{LOG_TARGET:>12.3f}"
          f"   ({time.time()-t0:.0f}s)")

json.dump(report, open("tv_budget_permnull_atc_results.json", "w"), indent=2)
print(f"\ntotale {time.time()-t0:.1f}s")
