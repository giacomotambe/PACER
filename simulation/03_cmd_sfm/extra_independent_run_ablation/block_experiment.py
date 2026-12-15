"""
Esperimento §8 (proposto in conversazione) — "unita' dello stream = run
indipendente, non pedone singolo".

Ipotesi da testare: la dipendenza indotta da k_dep=0 nel simulatore SFM
esistente (tupac_sfm_robustness/) non e' eliminabile riordinando lo stream
(build_stream gia' mescola le "traiettorie" con seed fisso) perche' la
correlazione vera e' TRA pedoni della STESSA run fisica (condividono la
stessa realizzazione stocastica dell'SFM), non un artefatto d'ordine.
Se e' cosi', selezionare AL PIU' UN pedone per run (garantendo che ogni
elemento dello stream provenga da una simulazione indipendente) dovrebbe
avvicinare il comportamento della garanzia TUPAC a quello osservato nel
regime a bassa dipendenza (k_dep=6), pur partendo dallo STESSO pool di
finestre k_dep=0 (nessun filtro di prossimita' spaziale sulle singole
finestre: l'interazione fisica dentro ciascun evento resta quella reale).

Riusa i moduli originali (nessuna riscrittura della matematica TUPAC):
generate_dataset, independence, online_loop.compute_cal_pools/predict_window,
quantile_tupac. Predittore: results/predictor.pt (nessun retraining).

Per rendere le repliche Monte Carlo economiche, gli score per-finestra
(mu, Sigma, r_k per k=1..H) sono calcolati UNA SOLA VOLTA per ogni finestra
del pool di test k_dep=0 e per D_cal; le repliche ricampionano/riordinano
solo indici e rieseguono il bookkeeping online (bisect + QUANTILE_TUPAC),
che e' puro numpy — stesso schema di verify.py.
"""
import os
import sys
import bisect
import json
import time
import numpy as np
import torch
import yaml

ROOT = os.path.abspath(os.path.dirname(__file__))
sys.path.insert(0, os.path.join(ROOT, "sfm"))
sys.path.insert(0, os.path.join(ROOT, "predictor"))
sys.path.insert(0, os.path.join(ROOT, "calibration"))

from generate_dataset import generate_pool              # noqa: E402
from independence import filter_windows_by_kdep           # noqa: E402
from social_stgcnn import SocialSTGCNN                       # noqa: E402
from online_loop import predict_window                         # noqa: E402
from nonconformity import mahalanobis_score, ellipse_area         # noqa: E402
from quantile_tupac import (HFunction, quantile_from_sorted_pool,  # noqa: E402
                             static_split_conformal_quantile, psi_bernoulli_kl, _u_s)


def quantile_fast(pool_sorted_list, s, alpha, delta, h, t0=0):
    """Equivalente a quantile_tupac.quantile_from_sorted_pool(bound='kl') ma
    con ricerca binaria invece di una scansione vettoriale O(s) ad ogni
    chiamata (necessario qui: viene chiamata una volta per evento, s arriva
    fino a ~7500 -> O(s^2) per k altrimenti, troppo lento per le repliche
    Monte Carlo). psi(1-alpha, k/(s+1)) e' monotona crescente in k per
    k >= (1-alpha)(s+1) (stessa proprieta' usata implicitamente
    dall'argmax originale), quindi la ricerca binaria trova lo stesso
    identico k* del codice originale."""
    if s == 0:
        return np.inf
    u_s = _u_s(s, delta, h, t0=t0)
    x = 1 - alpha
    k_min = int(np.ceil(x * (s + 1) - 1e-9))
    if k_min < 1:
        k_min = 1
    if k_min > s:
        return np.inf
    p_hi = k_min == s and (s / (s + 1.0)) or (s / (s + 1.0))
    psi_hi = float(psi_bernoulli_kl(x, s / (s + 1.0)))
    if psi_hi < u_s:
        return np.inf
    lo, hi = k_min, s
    while lo < hi:
        mid = (lo + hi) // 2
        p_mid = mid / (s + 1.0)
        if float(psi_bernoulli_kl(x, p_mid)) >= u_s:
            hi = mid
        else:
            lo = mid + 1
    return float(pool_sorted_list[lo - 1])


def subsample(windows, max_n, seed):
    if max_n is None or len(windows) <= max_n:
        return windows
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(windows), size=max_n, replace=False)
    return [windows[i] for i in sorted(idx)]


CACHE_PATH = os.path.join(ROOT, "precompute_cache.pkl")


def main():
    import pickle
    cfg = yaml.safe_load(open(os.path.join(ROOT, "config.yaml")))
    sfm_cfg = cfg["sfm"]
    dep_cfg = cfg["dependency"]
    scale = cfg["dataset_scale"]
    seed = cfg["seed"]
    H = cfg["H"]
    alpha, delta = cfg["alpha"], cfg["delta"]
    alpha_win = alpha / H

    t0 = time.time()

    if os.path.exists(CACHE_PATH):
        print(f"== carico precompute da cache: {CACHE_PATH} ==")
        with open(CACHE_PATH, "rb") as f:
            blob = pickle.load(f)
        cal_pools, q_static, n0, groups, cache, by_run = (
            blob["cal_pools"], blob["q_static"], blob["n0"], blob["groups"],
            blob["cache"], blob["by_run"])
        n_groups, n_windows, runs_present, multi = (
            blob["n_groups"], blob["n_windows"], blob["runs_present"], blob["multi"])
        print(f"   n0={n0}, {n_groups} gruppi, {n_windows} finestre, "
              f"{len(runs_present)} run ({time.time()-t0:.1f}s)")
    else:
        print("== rigenerazione D_cal (stessi seed della pipeline originale) ==")
        raw_cal = generate_pool(sfm_cfg, scale["n_runs_cal"], sfm_cfg["n_peds_baseline"],
                                 seed0=seed * 1000 + 500000)
        cal_windows = filter_windows_by_kdep(raw_cal, sfm_cfg["radius"], sfm_cfg["B"],
                                              dep_cfg["k_dep_baseline"])
        cal_windows = subsample(cal_windows, scale["max_cal_windows"], seed)
        print(f"   D_cal: {len(raw_cal)} grezze -> {len(cal_windows)} dopo filtro+tetto "
              f"({time.time()-t0:.1f}s)")

        print("== rigenerazione pool di test, filtro k_dep=0 (max dipendenza, §5) ==")
        raw_test = generate_pool(sfm_cfg, scale["n_runs_test_pool"], sfm_cfg["n_peds_test_pool"],
                                  seed0=seed * 1000 + 900000)
        test_windows = filter_windows_by_kdep(raw_test, sfm_cfg["radius"], sfm_cfg["B"], 0)
        test_windows = subsample(test_windows, scale["max_test_windows_per_kdep"], seed)
        print(f"   test: {len(raw_test)} grezze -> {len(test_windows)} dopo filtro k_dep=0+tetto "
              f"({time.time()-t0:.1f}s)")

        print("== caricamento predittore (nessun retraining) ==")
        model = SocialSTGCNN(obs_len=8, pred_len=12, hidden_dim=cfg["predictor"]["hidden_dim"])
        model.load_state_dict(torch.load(os.path.join(ROOT, "results/predictor.pt"), map_location="cpu"))
        model.eval()

        print("== pool D_cal (score per k, una sola volta) ==")
        cal_pools = {k: [] for k in range(1, H + 1)}
        for w in cal_windows:
            mu_abs, Sigma = predict_window(model, w)
            truth = w["pred_abs"][:, w["primary_idx"], :]
            for k in range(1, H + 1):
                cal_pools[k].append(mahalanobis_score(truth[k - 1], mu_abs[k - 1], Sigma[k - 1]))
        for k in cal_pools:
            cal_pools[k] = sorted(cal_pools[k])
        n0 = len(cal_windows)
        q_static = {k: static_split_conformal_quantile(np.array(cal_pools[k]), alpha_win)
                    for k in range(1, H + 1)}
        print(f"   n0={n0} ({time.time()-t0:.1f}s)")

        print("== score per-finestra del pool di test k_dep=0 (una sola volta, CACHE) ==")
        # Raggruppa per "traiettoria" (pedone primario dentro una run) come fa
        # build_stream — ma qui teniamo anche il run_id esplicito per il
        # ricampionamento "1 per run".
        groups = {}
        for w in test_windows:
            groups.setdefault(w["primary_id_global"], {"run_id": w["run_id"], "windows": []})
            groups[w["primary_id_global"]]["windows"].append(w)
        for g in groups.values():
            g["windows"].sort(key=lambda x: x["start_frame"])

        # cache: per ogni finestra, (r_k per k=1..H, Sigma_k per k=1..H)
        cache = {}
        for pid, g in groups.items():
            for wi, w in enumerate(g["windows"]):
                mu_abs, Sigma = predict_window(model, w)
                truth = w["pred_abs"][:, w["primary_idx"], :]
                rk = {}
                Sk = {}
                for k in range(1, H + 1):
                    rk[k] = mahalanobis_score(truth[k - 1], mu_abs[k - 1], Sigma[k - 1])
                    Sk[k] = Sigma[k - 1]
                cache[(pid, wi)] = (rk, Sk)
        n_groups = len(groups)
        n_windows = sum(len(g["windows"]) for g in groups.values())
        runs_present = sorted(set(g["run_id"] for g in groups.values()))
        print(f"   {n_groups} gruppi (traiettorie), {n_windows} finestre, "
              f"{len(runs_present)} run distinte rappresentate ({time.time()-t0:.1f}s)")

        by_run = {}
        for pid, g in groups.items():
            by_run.setdefault(g["run_id"], []).append(pid)
        multi = sum(1 for v in by_run.values() if len(v) > 1)
        print(f"   run con >1 traiettoria nel pool filtrato: {multi}/{len(by_run)}")

        with open(CACHE_PATH, "wb") as f:
            pickle.dump({"cal_pools": cal_pools, "q_static": q_static, "n0": n0,
                         "groups": groups, "cache": cache, "by_run": by_run,
                         "n_groups": n_groups, "n_windows": n_windows,
                         "runs_present": runs_present, "multi": multi}, f)
        print(f"   precompute salvato in cache: {CACHE_PATH}")

    h = HFunction("heavy_tail")

    def run_bookkeeping(stream_pids, rng_unused=None):
        """stream_pids: lista ordinata di primary_id_global. Ritorna dict di
        metriche aggregate per questa replica (bookkeeping puro, usa la
        cache — nessuna nuova forward pass)."""
        events_by_k = {k: [] for k in range(1, H + 1)}
        t_glob = 0
        for pid in stream_pids:
            for wi in range(len(groups[pid]["windows"])):
                rk, Sk = cache[(pid, wi)]
                for k in range(1, H + 1):
                    events_by_k[k].append((t_glob + k, rk[k], Sk[k]))
                t_glob += 1

        cov_tupac_all, cov_static_all, area_tupac_all = [], [], []
        cov_by_k = {k: [] for k in range(1, H + 1)}
        s = {k: n0 for k in range(1, H + 1)}
        for k in range(1, H + 1):
            events_by_k[k].sort(key=lambda e: e[0])
            pool_k = list(cal_pools[k])
            for t_mat, r, Sigma_k in events_by_k[k]:
                bisect.insort(pool_k, r)
                s[k] += 1
                q_tupac = quantile_fast(pool_k, s[k], alpha_win, delta, h, t0=0)
                cov = bool(r <= q_tupac)
                cov_s = bool(r <= q_static[k])
                cov_tupac_all.append(cov)
                cov_static_all.append(cov_s)
                cov_by_k[k].append(cov)
                area_tupac_all.append(ellipse_area(Sigma_k, q_tupac))

        mean_cov_by_k = [np.mean(cov_by_k[k]) if cov_by_k[k] else np.nan for k in range(1, H + 1)]
        return {
            "n_events": len(cov_tupac_all),
            "cov_tupac_mean": float(np.mean(cov_tupac_all)),
            "cov_static_mean": float(np.mean(cov_static_all)),
            "cov_tupac_worst_k": float(np.min(mean_cov_by_k)),
            "area_tupac_median": float(np.median(area_tupac_all)),
        }

    N_REPS = 300
    print(f"== {N_REPS} repliche per braccio (bookkeeping puro, usa cache) ==")

    all_pids = list(groups.keys())
    results = {"A_all_windows_reshuffled": [], "B_one_per_run": []}
    rng_master = np.random.default_rng(seed + 777)
    for i in range(N_REPS):
        # Braccio A: TUTTE le finestre (tutti i pedoni di tutte le run),
        # solo l'ordine cambia -> isola l'effetto della dipendenza tra
        # pedoni della stessa run da quello dell'ordine di presentazione.
        order = rng_master.permutation(len(all_pids))
        stream_pids_A = [all_pids[j] for j in order]
        results["A_all_windows_reshuffled"].append(run_bookkeeping(stream_pids_A))

        # Braccio B: al piu' UN pedone per run (scelto a caso ad ogni
        # replica), poi mescolato -> ogni elemento dello stream proviene
        # da una simulazione SFM indipendente.
        chosen = []
        for run_id, pids in by_run.items():
            chosen.append(pids[rng_master.integers(0, len(pids))] if len(pids) > 1 else pids[0])
        order_b = rng_master.permutation(len(chosen))
        stream_pids_B = [chosen[j] for j in order_b]
        results["B_one_per_run"].append(run_bookkeeping(stream_pids_B))

        if (i + 1) % 50 == 0:
            print(f"   {i+1}/{N_REPS} ({time.time()-t0:.1f}s)")

    from scipy import stats as scipy_stats

    arrs = {}
    summary = {}
    for arm, recs in results.items():
        arr = {key: np.array([r[key] for r in recs]) for key in recs[0]}
        arrs[arm] = arr
        summary[arm] = {
            "n_reps": N_REPS,
            "n_events_mean": float(arr["n_events"].mean()),
            "cov_tupac_mean_avg": float(arr["cov_tupac_mean"].mean()),
            "cov_tupac_mean_p05": float(np.percentile(arr["cov_tupac_mean"], 5)),
            "cov_tupac_worst_k_avg": float(arr["cov_tupac_worst_k"].mean()),
            "cov_tupac_worst_k_p05": float(np.percentile(arr["cov_tupac_worst_k"], 5)),
            "cov_static_mean_avg": float(arr["cov_static_mean"].mean()),
            "area_tupac_median_avg": float(arr["area_tupac_median"].mean()),
        }

    # Test di significativita' (Welch, campioni indipendenti tra repliche
    # appaiate per indice i ma non e' un design appaiato in senso stretto
    # essendo A e B costruiti da sottoinsiemi diversi di eventi -> Welch
    # standard, non un t-test appaiato) sulle differenze A vs B.
    sig_tests = {}
    for metric in ["cov_tupac_mean", "cov_tupac_worst_k", "cov_static_mean", "area_tupac_median"]:
        a = arrs["A_all_windows_reshuffled"][metric]
        b = arrs["B_one_per_run"][metric]
        t_stat, p_val = scipy_stats.ttest_ind(a, b, equal_var=False)
        diff = float(b.mean() - a.mean())
        pct_diff = float(diff / a.mean() * 100)
        sig_tests[metric] = {
            "mean_A": float(a.mean()), "mean_B": float(b.mean()),
            "diff_B_minus_A": diff, "pct_diff": pct_diff,
            "welch_t": float(t_stat), "p_value": float(p_val),
        }

    out = {
        "meta": {
            "n0": n0, "n_groups_test_kdep0": n_groups, "n_windows_test_kdep0": n_windows,
            "n_runs_present": len(runs_present), "runs_with_multiple_traj": multi,
            "runs_total": len(by_run), "alpha": alpha, "delta": delta, "H": H,
            "seconds": time.time() - t0,
        },
        "summary": summary,
        "significance_A_vs_B": sig_tests,
    }
    print(json.dumps(out, indent=2))
    with open(os.path.join(ROOT, "block_experiment_results.json"), "w") as f:
        json.dump(out, f, indent=2)

    np.savez_compressed(
        os.path.join(ROOT, "block_experiment_raw.npz"),
        **{f"A_{k}": v for k, v in arrs["A_all_windows_reshuffled"].items()},
        **{f"B_{k}": v for k, v in arrs["B_one_per_run"].items()},
    )


if __name__ == "__main__":
    main()
