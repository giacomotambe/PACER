"""
Budget di violazione (CMD) stimato (§13.9) sui dati SFM reali gia' usati
negli altri esperimenti (stesso stream, stesso predittore, k_dep=0 - il piu'
severo). Per ciascun offset k: gira BET-plugin loggando lambda_s e Y_s, poi
stima TV_s tramite regressione di Y_s sulle feature F_{s-1}-misurabili (lag
di R, media/std mobile - le stesse del test A di §10/§11), calcola il budget
cumulato sum_s lambda_s*TV_s_hat e lo confronta con log(1/delta).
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
    """Come in tv_budget_synthetic.py: cross-fitting a n_folds, necessario
    per evitare la sovrastima sistematica della versione in-sample (verificata
    empiricamente sotto IID puro: budget medio ~25 contro un vero ~0)."""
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
    per_step = lam_hist[idx_all] * tv_hat
    return float(np.sum(per_step)), tv_hat, per_step


t0 = time.time()
b = pickle.load(open(percorsi.CACHE_SFM, "rb"))
cal_pools, n0, groups, cache = b["cal_pools"], b["n0"], b["groups"], b["cache"]

rng = np.random.default_rng(2026)
all_pids = list(groups.keys())
order = rng.permutation(len(all_pids))
stream_pids = [all_pids[j] for j in order]

events_by_k = {k: [] for k in range(1, H + 1)}
t_glob = 0
for pid in stream_pids:
    for wi in range(len(groups[pid]["windows"])):
        rk, _ = cache[(pid, wi)]
        for k in range(1, H + 1):
            events_by_k[k].append((t_glob + k, rk[k]))
        t_glob += 1
for k in events_by_k:
    events_by_k[k].sort(key=lambda e: e[0])

print(f"log(1/delta) = {LOG_TARGET:.4f}  (delta={delta})")
print(f"{'k':>3}{'n_online':>10}{'budget tot':>14}{'budget/passo':>14}{'margine (log/B)':>18}")
report = {}
for k in range(1, H + 1):
    # warmup (shuffle CMD-preserving) + stream online, stessa struttura degli altri esperimenti
    shuffled = rng.permutation(np.array(cal_pools[k], dtype=float)).tolist()
    R_online = [r for _, r in events_by_k[k]]
    R_full = shuffled + R_online
    lam_hist, Y_hist = run_betting_tv(np.array(R_full))
    # budget SOLO sulla fase online (quella rilevante per il deployment reale)
    n_warm = len(shuffled)
    start = max(3, 5)  # lag=3, win=5 in tv_budget
    B_online, tv_hat, per_step = tv_budget(np.array(R_full), lam_hist, Y_hist)
    # budget ristretto alla sola porzione online (dopo warmup): per_step[i] <-> s=start+i
    cut = max(0, n_warm - start)
    B_online_only = float(np.sum(per_step[cut:]))
    report[k] = {"n_online": len(R_online), "budget_total": B_online,
                 "budget_online_only": B_online_only,
                 "log_target": LOG_TARGET,
                 "margin_ratio": LOG_TARGET / B_online_only if B_online_only > 0 else float("inf")}
    print(f"{k:>3}{len(R_online):>10}{B_online:>14.3f}{B_online/len(R_full):>14.5f}"
          f"{report[k]['margin_ratio']:>18.2f}")

json.dump(report, open("tv_budget_sfm_results.json", "w"), indent=2)
print(f"\ntotale {time.time()-t0:.1f}s")
