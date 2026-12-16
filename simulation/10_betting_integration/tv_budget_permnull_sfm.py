"""
Stessa logica di tv_budget_permnull.py (sintetico), applicata ai dati SFM
reali. Poiche' qui i dati reali sono UNA sola realizzazione (non un
generatore sintetico ripetibile), la "replica" e' ottenuta come in §8:
riordinando le TRAIETTORIE con semi diversi (build_stream-style - preserva
la struttura fisica dentro ciascuna traiettoria, randomizza solo l'ordine
tra traiettorie indipendenti). Per ciascuna replica: B = budget sullo
stream con quell'ordine di traiettorie; B0 = budget sullo stesso insieme di
punteggi R ma con un riordino COMPLETO (a livello di singolo punteggio, non
solo di traiettoria) - la baseline di permutazione, come nel sintetico.
Offset k=12 (il piu' severo, pool piu' grande) come caso rappresentativo.
"""
import os
import sys
import bisect
import json
import pickle
import time
import math
import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")))
import percorsi  # noqa: E402  (librerie condivise, configurazione, modelli)

H, alpha, delta = 12, 0.1, 0.1
alpha_win = alpha / H
LOG_TARGET = math.log(1.0 / delta)
LAM_BOUND = 1.0 / (1 - alpha_win) - 1e-9
K_TEST = 12
N_REPS = 50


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
b = pickle.load(open(percorsi.CACHE_SFM, "rb"))
cal_pools, n0, groups, cache = b["cal_pools"], b["n0"], b["groups"], b["cache"]
all_pids = list(groups.keys())

B_list, B0_list = [], []
master_rng = np.random.default_rng(999)
for rep in range(N_REPS):
    rng = np.random.default_rng(1000 + rep)
    order = rng.permutation(len(all_pids))
    stream_pids = [all_pids[j] for j in order]
    R_online = []
    for pid in stream_pids:
        for wi in range(len(groups[pid]["windows"])):
            rk, _ = cache[(pid, wi)]
            R_online.append(rk[K_TEST])
    shuffled_cal = rng.permutation(np.array(cal_pools[K_TEST], dtype=float)).tolist()
    R_full = np.array(shuffled_cal + R_online)

    lam_hist, Y_hist = run_betting_tv(R_full)
    B = tv_budget(R_full, lam_hist, Y_hist)

    perm = rng.permutation(len(R_full))
    R_perm = R_full[perm]
    lam_hist0, Y_hist0 = run_betting_tv(R_perm)
    B0 = tv_budget(R_perm, lam_hist0, Y_hist0)

    B_list.append(B)
    B0_list.append(B0)

B_arr, B0_arr = np.array(B_list), np.array(B0_list)
D = B_arr - B0_arr
mean_D = float(np.mean(D))
se_D = float(np.std(D, ddof=1) / math.sqrt(N_REPS))
z = mean_D / se_D if se_D > 0 else 0.0
from math import erf
p_val = float(2 * (1 - 0.5 * (1 + erf(abs(z) / math.sqrt(2)))))

result = {
    "k": K_TEST, "n_reps": N_REPS,
    "mean_B": float(np.mean(B_arr)), "mean_B0": float(np.mean(B0_arr)),
    "mean_D": mean_D, "se_D": se_D, "z_stat": z, "p_value": p_val,
    "frac_D_gt_0": float(np.mean(D > 0)), "log_target": LOG_TARGET,
}
print(json.dumps(result, indent=2))
json.dump(result, open("tv_budget_permnull_sfm_results.json", "w"), indent=2)
print(f"\ntotale {time.time()-t0:.1f}s")
