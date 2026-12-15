"""
Esperimento "rompi TUPAC" — scontro frontale tra 2 gruppi coesi crescenti,
SENZA filtro k_dep (nessuna finestra scartata).

Risolve i due problemi emersi in §13/§14:
1. §14: group_size crescente in un pool di gruppi a direzione CASUALE
   finiva per concentrare quasi tutti i pedoni nella stessa direzione,
   perdendo il conflitto bidirezionale che rende il corridoio difficile.
   Qui i gruppi sono ESATTAMENTE 2, direzioni opposte FORZATE
   (sfm/model.py::_setup_corridor_two_groups) — lo scontro frontale c'è
   sempre, qualunque sia la dimensione dei due gruppi.
2. §13/§14: il filtro k_dep=0 scartava proprio le finestre con il contatto
   più stretto (quelle di massimo interesse per questo stress test) e la
   sopravvivenza al filtro tracciava quasi 1:1 la difficoltà dello scenario
   (vedi discussione), confondendo l'effetto "gruppo" con un artefatto di
   selezione. Qui il filtro è DISATTIVATO: tutte le finestre grezze restano
   nel pool di test (poi sottocampionate al solito tetto per trattabilità).

Predittore e D_cal: riusati identici da §12 (nessun riallenamento).
"""
import os
import sys
import time
import json
import numpy as np
import torch
import yaml

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "sfm"))
sys.path.insert(0, os.path.join(ROOT, "predictor"))
sys.path.insert(0, os.path.join(ROOT, "calibration"))
sys.path.insert(0, os.path.dirname(__file__))

from generate_dataset import generate_pool, OBS_LEN, PRED_LEN    # noqa: E402
from independence import filter_windows_by_kdep                    # noqa: E402
from social_stgcnn import SocialSTGCNN                               # noqa: E402
from online_loop import build_stream, run_online                       # noqa: E402
from dependency_sweep import subsample, save_calib                       # noqa: E402
from density_sweep import K_DEP_FIXED, n_runs_for_density                # noqa: E402

TOTAL_GRID = [4, 10, 20, 40, 60, 100, 140, 180]   # diviso a meta' tra i 2 gruppi


def mean_min_neighbor_dist(windows, primary_key="primary_idx"):
    vals = []
    for w in windows:
        obs = w["obs_abs"][0]
        p = w[primary_key]
        if obs.shape[0] <= 1:
            continue
        d = np.linalg.norm(obs - obs[p], axis=1)
        d[p] = np.inf
        m = d.min()
        if np.isfinite(m):
            vals.append(m)
    return float(np.mean(vals)) if vals else float("nan")


def main():
    cfg = yaml.safe_load(open(os.path.join(ROOT, "config.yaml")))
    sfm_cfg_indiv = dict(cfg["sfm"])
    sfm_cfg_indiv.update(cfg["scenarios"]["corridor"])
    scale = cfg["dataset_scale"]
    seed = cfg["seed"]
    n_peds_baseline = sfm_cfg_indiv["n_peds_baseline"]
    os.makedirs(os.path.join(ROOT, "results"), exist_ok=True)
    t0 = time.time()

    print("== 1/2: riuso predittore §12 + rigenerazione D_cal (stesso seed, deterministico) ==")
    model = SocialSTGCNN(obs_len=OBS_LEN, pred_len=PRED_LEN,
                          hidden_dim=cfg["predictor"]["hidden_dim"])
    model.load_state_dict(torch.load(os.path.join(ROOT, "results/predictor_density_sweep.pt")))
    model.eval()
    raw_cal = generate_pool(sfm_cfg_indiv, scale["n_runs_cal"], n_peds_baseline,
                             seed0=seed * 1000 + 500000, scenario="corridor")
    cal_windows = filter_windows_by_kdep(raw_cal, sfm_cfg_indiv["radius"], sfm_cfg_indiv["B"], K_DEP_FIXED)
    cal_windows = subsample(cal_windows, scale["max_cal_windows"], seed)
    print(f"   D_cal: {len(cal_windows)} finestre (n0)  ({time.time()-t0:.0f}s)")

    print("== 2/2: sweep su scontro frontale 2 gruppi, SENZA filtro k_dep ==")
    h_kind = cfg["h_variants"][0]
    summary = []
    for total_peds in TOTAL_GRID:
        sfm_cfg_g = dict(cfg["sfm"])
        sfm_cfg_g.update(cfg["scenarios"]["corridor_two_groups"])
        n_runs = n_runs_for_density(total_peds)

        raw_test = generate_pool(sfm_cfg_g, n_runs, total_peds,
                                  seed0=seed * 1000 + 970000 + total_peds * 7919,
                                  scenario="corridor_two_groups")
        # NESSUN filter_windows_by_kdep qui: tutte le finestre grezze restano.
        test_windows = subsample(raw_test, scale["max_test_windows_per_kdep"], seed)
        nn_dist = mean_min_neighbor_dist(test_windows)

        stream, n_traj = build_stream(test_windows, cfg["test_stream"]["shuffle_seed"])
        records, n0 = run_online(model, cal_windows, stream, cfg, h_kind)
        save_calib(records, cfg["H"], n0, len(stream),
                   os.path.join(ROOT, f"results/calib_headon{total_peds}.npz"))

        cov_tupac = float(np.mean([r["cov_tupac"] for r in records]))
        cov_tuc = float(np.mean([r["cov_tuc"] for r in records]))
        cov_static = float(np.mean([r["cov_static"] for r in records]))
        r_vals = np.array([r["r"] for r in records])
        area_tupac_vals = np.array([r["area_tupac"] for r in records], dtype=float)
        area_static_vals = np.array([r["area_static"] for r in records], dtype=float)
        n_finite_tupac = int(np.isfinite(area_tupac_vals).sum())

        summary.append({
            "total_peds": total_peds,
            "n_runs": n_runs,
            "n_raw_windows": len(raw_test),
            "n_windows": len(test_windows),
            "n_traj": n_traj,
            "n_events": len(stream),
            "mean_nearest_neighbor_dist": nn_dist,
            "cov_tupac": cov_tupac,
            "cov_tuc": cov_tuc,
            "cov_static": cov_static,
            "n0": n0,
            "n_finite_area_tupac": n_finite_tupac,
            "n_records": len(records),
            "r_mean": float(r_vals.mean()) if len(r_vals) else float("nan"),
            "r_p95": float(np.percentile(r_vals, 95)) if len(r_vals) else float("nan"),
            "r_max": float(r_vals.max()) if len(r_vals) else float("nan"),
            "area_tupac_median_finite": float(np.median(area_tupac_vals[np.isfinite(area_tupac_vals)]))
                if n_finite_tupac else None,
            "area_static_median": float(np.median(area_static_vals)),
        })
        print(f"   total_peds={total_peds} (2x{total_peds//2}): {len(test_windows)}/{len(raw_test)} finestre, "
              f"{n_traj} traiettorie, {len(stream)} eventi, <dist NN>={nn_dist:.2f}m | "
              f"cov TUPAC={cov_tupac:.4f} TUC={cov_tuc:.4f} static={cov_static:.4f} "
              f"| r_p95={summary[-1]['r_p95']:.2f} r_max={summary[-1]['r_max']:.2f} "
              f"({time.time()-t0:.0f}s)")

        with open(os.path.join(ROOT, "results/head_on_groups_summary.json"), "w") as f:
            json.dump({"k_dep_filter": "disabilitato", "n_peds_baseline": n_peds_baseline,
                       "summary": summary}, f, indent=2)

    print(f"fatto in {time.time()-t0:.0f}s totali. Riepilogo in results/head_on_groups_summary.json")


if __name__ == "__main__":
    main()
