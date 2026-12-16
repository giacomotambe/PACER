"""
Trade-off area/copertura/costo tra KL (originale) e le varianti di BET-TUPAC
(plugin=quello gia' in §13, aGRAPA, GRAPA esatto, ONS-m — vedi Appendice B di
Waudby-Smith & Ramdas 2020, bibliography/Estimating_betting.pdf).
Dati SFM reali gia' precomputati (predictor.pt addestrato, nessun retraining),
stesso stream unico per tutte le varianti (scenario k_dep=0, il piu' severo).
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

from quantile_tupac_betting_variants import BettingQuantileTrackerV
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
    if float(psi_bernoulli_kl(x, s / (s + 1.0))) < u_s:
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
b = pickle.load(open(percorsi.CACHE_SFM, "rb"))
cal_pools, n0, groups, cache = b["cal_pools"], b["n0"], b["groups"], b["cache"]
print(f"cache: n0={n0}, {b['n_groups']} traiettorie, {b['n_windows']} finestre ({time.time()-t0:.1f}s)")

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

METHODS = ["KL", "BET-plugin", "BET-aGRAPA", "BET-GRAPA", "BET-ONS"]
agg = {m: {"cov": [], "area": [], "time": 0.0} for m in METHODS}

for k in range(1, H + 1):
    tk0 = time.time()
    # KL
    t1 = time.time()
    pool_k = list(cal_pools[k])
    s = n0
    cov_kl, area_kl = [], []
    for _, r, Sigma_k in events_by_k[k]:
        bisect.insort(pool_k, r)
        s += 1
        q = quantile_fast(pool_k, s, alpha_win, delta, h)
        cov_kl.append(r <= q)
        area_kl.append(ellipse_area(Sigma_k, q))
    agg["KL"]["cov"].append(np.mean(cov_kl))
    agg["KL"]["area"].append(np.median(area_kl))
    agg["KL"]["time"] += time.time() - t1

    for strat, label in [("plugin", "BET-plugin"), ("agrapa", "BET-aGRAPA"),
                          ("grapa", "BET-GRAPA"), ("ons", "BET-ONS")]:
        t1 = time.time()
        tracker = BettingQuantileTrackerV(alpha_win, delta, strategy=strat)
        shuffled = rng.permutation(np.array(cal_pools[k], dtype=float)).tolist()
        tracker.warmup(shuffled)
        cov_b, area_b = [], []
        for _, r, Sigma_k in events_by_k[k]:
            q = tracker.update(r)
            cov_b.append(r <= q)
            area_b.append(ellipse_area(Sigma_k, q))
        agg[label]["cov"].append(np.mean(cov_b))
        agg[label]["area"].append(np.median(area_b))
        agg[label]["time"] += time.time() - t1

    print(f"k={k:2d} fatto ({time.time()-tk0:.1f}s)")

print(f"\n== SINTESI trade-off (dati reali SFM, k_dep=0), totale {time.time()-t0:.1f}s ==")
summary = {}
area_kl_ref = float(np.mean(agg["KL"]["area"]))
print(f"{'metodo':<12} {'copertura':>10} {'area mediana':>13} {'riduzione vs KL':>16} {'tempo tot [s]':>14}")
for m in METHODS:
    cov = float(np.mean(agg[m]["cov"]))
    area = float(np.mean(agg[m]["area"]))
    red = 100.0 * (area_kl_ref - area) / area_kl_ref
    summary[m] = {"cov": cov, "area": area, "pct_reduction_vs_KL": red, "time_s": agg[m]["time"]}
    print(f"{m:<12} {cov:>9.3%} {area:>13.3f} {red:>15.1f}% {agg[m]['time']:>14.2f}")

json.dump(summary, open("tradeoff_betting_variants_results.json", "w"), indent=2)
