"""
Sweep completo sullo stride di windowing (§10.3 report, richiesta esplicita
utente: "che effetto ha la dipendenza delle finestre" al variare dello
stride da 1 a 20=SEQ_LEN). Stesso protocollo del confronto puntuale
baseline/overlap di overlap_windows_open_field.py, ma su tutta la griglia
stride=1..20, campo aperto, k_dep=0 (massima dipendenza tra pedoni — cosi'
l'unica variabile che cambia lungo la griglia e' la sovrapposizione delle
finestre, non anche la dipendenza tra pedoni diversi).

Ottimizzazione necessaria per una griglia di 20 punti: le run SFM grezze
vengono simulate UNA SOLA VOLTA (la fisica non dipende dallo stride, solo il
modo in cui le finestre vengono ritagliate dalla stessa traiettoria) e
D_cal/le sue pool ordinate vengono calcolate UNA SOLA VOLTA — altrimenti il
costo si moltiplicherebbe per 20 senza motivo.
"""
import os
import sys
import bisect
import json
import time
import numpy as np
import torch
import yaml

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")))
import percorsi  # noqa: E402  (librerie condivise, configurazione, modelli)
sys.path.append(os.path.join(percorsi.SIM, "05_windowing", "experiment"))
sys.path.insert(0, os.path.dirname(__file__))

from model import simulate_run                                          # noqa: E402
from generate_dataset import build_windows_from_run, SEQ_LEN, OBS_LEN, PRED_LEN  # noqa: E402
from independence import filter_windows_by_kdep                           # noqa: E402
from online_loop import build_stream, predict_window, compute_cal_pools     # noqa: E402
from nonconformity import mahalanobis_score, ellipse_area                     # noqa: E402
from quantile_tupac import HFunction, quantile_from_sorted_pool, static_split_conformal_quantile  # noqa: E402
from dependency_sweep import subsample                                          # noqa: E402
from overlap_windows_open_field import build_open_field_cal, lag1_autocorr_within_trajectory  # noqa: E402
from social_stgcnn import SocialSTGCNN                                            # noqa: E402


def run_online_cached(pools, n0, model, stream, cfg, h_kind, bound="kl"):
    """Come online_loop.run_online, ma con le pool di D_cal gia' calcolate
    (evita di rifare 8000 forward pass ad ogni punto della griglia stride)."""
    H = cfg["H"]
    alpha, delta = cfg["alpha"], cfg["delta"]
    alpha_win = alpha / H
    h = HFunction(h_kind, mode=cfg.get("h_peaked_mode", 150))

    s = {k: n0 for k in range(1, H + 1)}
    q_static = {k: static_split_conformal_quantile(np.array(pools[k]), alpha_win) for k in range(1, H + 1)}

    events_by_k = {k: [] for k in range(1, H + 1)}
    for t_glob, w in enumerate(stream):
        mu_abs, Sigma = predict_window(model, w)
        truth = w["pred_abs"][:, w["primary_idx"], :]
        for k in range(1, H + 1):
            r = mahalanobis_score(truth[k - 1], mu_abs[k - 1], Sigma[k - 1])
            events_by_k[k].append((t_glob + k, r, Sigma[k - 1]))

    records = []
    for k in range(1, H + 1):
        events_by_k[k].sort(key=lambda e: e[0])
        pool_k = list(pools[k])
        for t_mat, r, Sigma_k in events_by_k[k]:
            bisect.insort(pool_k, r)
            s[k] += 1
            q_tupac = quantile_from_sorted_pool(np.array(pool_k), s[k], alpha_win, delta, h, t0=0, bound=bound)
            q_tuc = quantile_from_sorted_pool(np.array(pool_k), s[k], alpha_win, delta, h, t0=0, bound="hoeffding")
            records.append({
                "k": k, "t": t_mat, "r": r,
                "q_tupac": q_tupac, "cov_tupac": bool(r <= q_tupac),
                "q_tuc": q_tuc, "cov_tuc": bool(r <= q_tuc),
                "q_static": q_static[k], "cov_static": bool(r <= q_static[k]),
                "area_tupac": ellipse_area(Sigma_k, q_tupac),
                "area_static": ellipse_area(Sigma_k, q_static[k]),
            })
    return records


def summarize(records):
    cov_tupac = float(np.mean([r["cov_tupac"] for r in records]))
    cov_tuc = float(np.mean([r["cov_tuc"] for r in records]))
    cov_static = float(np.mean([r["cov_static"] for r in records]))
    finite_t = np.isfinite([r["area_tupac"] for r in records])
    finite_s = np.isfinite([r["area_static"] for r in records])
    area_tupac = float(np.median(np.array([r["area_tupac"] for r in records])[finite_t]))
    area_static = float(np.median(np.array([r["area_static"] for r in records])[finite_s]))
    return {"cov_tupac": cov_tupac, "cov_tuc": cov_tuc, "cov_static": cov_static,
            "area_tupac": area_tupac, "area_static": area_static,
            "area_ratio": area_tupac / area_static if area_static > 0 else None}


def main():
    cfg = yaml.safe_load(open(percorsi.CONFIG_SFM))
    sfm_cfg = dict(cfg["sfm"])
    sfm_cfg.update(cfg["scenarios"]["open_field"])
    H = cfg["H"]
    scale = cfg["dataset_scale"]
    seed = cfg["seed"]
    h_kind = cfg["h_variants"][0]
    t0 = time.time()

    print("modello (riuso, gia' allenato per open_field)...")
    model = SocialSTGCNN(obs_len=OBS_LEN, pred_len=PRED_LEN, hidden_dim=cfg["predictor"]["hidden_dim"])
    model.load_state_dict(torch.load(percorsi.PREDICTOR_OPEN_SWEEP))
    model.eval()

    print(f"D_cal (offline, invariato per tutta la griglia)...  ({time.time()-t0:.0f}s)")
    cal_windows = build_open_field_cal(cfg, sfm_cfg)
    n0 = len(cal_windows)
    print(f"  n0 = {n0}  ({time.time()-t0:.0f}s)")
    pools = compute_cal_pools(model, cal_windows, H)
    print(f"  pool D_cal precalcolate  ({time.time()-t0:.0f}s)")

    seed0_test = seed * 1000 + 900000   # STESSO seed del test pool usato in §10.1/§10.3
    n_runs_test = scale["n_runs_test_pool"]
    n_peds_test = sfm_cfg["n_peds_test_pool"]
    cap = scale["max_test_windows_per_kdep"]

    print(f"simulo {n_runs_test} run SFM grezze UNA SOLA VOLTA (fisica indipendente dallo stride)...  ({time.time()-t0:.0f}s)")
    raw_runs = []
    for r in range(n_runs_test):
        traj = simulate_run(n_peds_test, sfm_cfg, seed=seed0_test + r, scenario="open_field")
        raw_runs.append((f"run{seed0_test + r}", traj))
    print(f"  fatto  ({time.time()-t0:.0f}s)")

    results = []
    for stride in range(1, SEQ_LEN + 1):
        ts = time.time()
        raw_windows = []
        for run_tag, traj in raw_runs:
            raw_windows.extend(build_windows_from_run(traj, stride=stride, run_tag=run_tag))
        test_w = filter_windows_by_kdep(raw_windows, sfm_cfg["radius"], sfm_cfg["B"], 0)
        test_w = subsample(test_w, cap, seed)
        stream, n_traj = build_stream(test_w, cfg["test_stream"]["shuffle_seed"])

        records = run_online_cached(pools, n0, model, stream, cfg, h_kind)
        summ = summarize(records)
        corr, n_pairs = lag1_autocorr_within_trajectory(stream, model, H)

        row = {"stride": stride, "n_raw_windows": len(raw_windows), "n_traj": n_traj,
               "n_events": len(stream), **summ, "lag1_autocorr": corr, "n_pairs": n_pairs}
        results.append(row)
        print(f"  stride={stride:2d}: raw={len(raw_windows):6d} traj={n_traj:4d} "
              f"cov_tupac={summ['cov_tupac']:.4f} cov_static={summ['cov_static']:.4f} "
              f"area_ratio={summ['area_ratio']:.3f} corr={corr} (n={n_pairs})  "
              f"[{time.time()-ts:.0f}s, tot {time.time()-t0:.0f}s]")

        with open(os.path.join(ROOT, "results/stride_sweep_open_field.json"), "w") as f:
            json.dump(results, f, indent=2)

    print(f"fatto in {time.time()-t0:.0f}s totali. Riepilogo in results/stride_sweep_open_field.json")


if __name__ == "__main__":
    main()
