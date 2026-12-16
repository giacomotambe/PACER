"""Smoke test: integrazione BET-TUPAC (quantile_tupac_betting.py) sui dati
SFM REALI gia' precomputati in precompute_cache.pkl (stesso predictor.pt
addestrato, nessun retraining, nessuna rigenerazione dati). Confronta contro
l'algoritmo KL originale sullo STESSO stream (ordine identico), un solo
passaggio (non Monte Carlo: e' uno smoke test di integrazione, non
l'esperimento completo che andrebbe in results_betting_sfm.json separato
se il PhD lo richiedera').
"""
import os
import sys
import bisect
import json
import pickle
import time
import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")))
import percorsi  # noqa: E402  (librerie condivise, configurazione, modelli)

from quantile_tupac_betting import BettingQuantileTracker
from quantile_tupac import HFunction, psi_bernoulli_kl, _u_s

H, alpha, delta = 12, 0.1, 0.1
alpha_win = alpha / H
h = HFunction("heavy_tail")


def quantile_fast(pool_sorted_list, s, alpha, delta, h, t0=0):
    if s == 0:
        return np.inf
    u_s = _u_s(s, delta, h, t0=t0)
    x = 1 - alpha
    k_min = int(np.ceil(x * (s + 1) - 1e-9))
    if k_min < 1:
        k_min = 1
    if k_min > s:
        return np.inf
    psi_hi = float(psi_bernoulli_kl(x, s / (s + 1.0)))
    if psi_hi < u_s:
        return np.inf
    lo, hi = k_min, s
    while lo < hi:
        mid = (lo + hi) // 2
        if float(psi_bernoulli_kl(x, mid / (s + 1.0))) >= u_s:
            hi = mid
        else:
            lo = mid + 1
    return float(pool_sorted_list[lo - 1])


def ellipse_area(Sigma, q):
    if not np.isfinite(q):
        return float("inf")
    return float(np.pi * q * q * np.sqrt(np.linalg.det(Sigma)))


t0 = time.time()
print("== carico cache reale (predictor.pt gia' applicato, nessun retraining) ==")
b = pickle.load(open(percorsi.CACHE_SFM, "rb"))
cal_pools, n0, groups, cache = b["cal_pools"], b["n0"], b["groups"], b["cache"]
print(f"   n0={n0}, {b['n_groups']} traiettorie, {b['n_windows']} finestre ({time.time()-t0:.1f}s)")

rng = np.random.default_rng(2026)
all_pids = list(groups.keys())
order = rng.permutation(len(all_pids))
stream_pids = [all_pids[j] for j in order]

events_by_k = {k: [] for k in range(1, H + 1)}
t_glob = 0
for pid in stream_pids:
    for wi in range(len(groups[pid]["windows"])):
        rk, Sk = cache[(pid, wi)]
        for k in range(1, H + 1):
            events_by_k[k].append((t_glob + k, rk[k], Sk[k]))
        t_glob += 1
for k in events_by_k:
    events_by_k[k].sort(key=lambda e: e[0])

print(f"== warmup + bookkeeping KL vs BET, H={H} orizzonti, stream unico ==")
report = {}
for k in range(1, H + 1):
    tk0 = time.time()
    # KL
    pool_k = list(cal_pools[k])
    s = n0
    cov_kl, area_kl = [], []
    for _, r, Sigma_k in events_by_k[k]:
        bisect.insort(pool_k, r)
        s += 1
        q = quantile_fast(pool_k, s, alpha_win, delta, h)
        cov_kl.append(r <= q)
        area_kl.append(ellipse_area(Sigma_k, q))

    # BET: warmup CMD-preserving (shuffle, seed fisso) poi stream reale
    tracker = BettingQuantileTracker(alpha_win, delta)
    shuffled = rng.permutation(np.array(cal_pools[k], dtype=float)).tolist()
    tracker.warmup(shuffled)
    cov_bet, area_bet = [], []
    for _, r, Sigma_k in events_by_k[k]:
        q = tracker.update(r)
        cov_bet.append(r <= q)
        area_bet.append(ellipse_area(Sigma_k, q))

    report[k] = {
        "n_events": len(cov_kl),
        "cov_kl": float(np.mean(cov_kl)),
        "cov_bet": float(np.mean(cov_bet)),
        "area_kl_median": float(np.median(area_kl)),
        "area_bet_median": float(np.median(area_bet)),
    }
    print(f"   k={k:2d}: n={report[k]['n_events']:4d}  "
          f"cov_kl={report[k]['cov_kl']:.3f} cov_bet={report[k]['cov_bet']:.3f}  "
          f"area_kl={report[k]['area_kl_median']:.2f} area_bet={report[k]['area_bet_median']:.2f}  "
          f"({time.time()-tk0:.1f}s)")

overall_cov_kl = float(np.mean([report[k]["cov_kl"] for k in report]))
overall_cov_bet = float(np.mean([report[k]["cov_bet"] for k in report]))
overall_area_kl = float(np.mean([report[k]["area_kl_median"] for k in report]))
overall_area_bet = float(np.mean([report[k]["area_bet_median"] for k in report]))
pct_area_reduction = 100.0 * (overall_area_kl - overall_area_bet) / overall_area_kl

summary = {
    "per_k": report,
    "overall_cov_kl": overall_cov_kl,
    "overall_cov_bet": overall_cov_bet,
    "overall_area_kl_median_avg": overall_area_kl,
    "overall_area_bet_median_avg": overall_area_bet,
    "pct_area_reduction_bet_vs_kl": pct_area_reduction,
    "nota": "Smoke test integrazione, 1 passaggio (no Monte Carlo), dati SFM reali, "
            "predictor.pt riusato senza retraining, stream k_dep=0 (max dipendenza, "
            "scenario piu' severo per la garanzia).",
}
json.dump(summary, open("smoke_test_betting_results.json", "w"), indent=2)
print(f"\n== SINTESI (totale {time.time()-t0:.1f}s) ==")
print(f"   copertura media: KL={overall_cov_kl:.3f}  BET={overall_cov_bet:.3f}  (target 1-delta={1-delta})")
print(f"   area mediana media: KL={overall_area_kl:.2f}  BET={overall_area_bet:.2f}  "
      f"(riduzione BET: {pct_area_reduction:.1f}%)")
