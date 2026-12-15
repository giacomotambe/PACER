"""
Esperimento "rompi TUPAC" — gruppi coesi + densità crescente (corridoio).

Estende §12 (density_sweep.py, densità pura): qui i pedoni del TEST si
muovono in GRUPPI coesi (stessa direzione/corsia/andatura + forza di
coesione, sfm/model.py::_setup_corridor_groups) invece che come individui
indipendenti — dipendenza *strutturale e persistente* tra traiettorie
(idea utente: "far andare le traiettorie uguali a gruppi"), non solo
prossimità casuale momentanea come in §12.

Disegno identico a §12 per isolare l'effetto "gruppo" da quello "densità":
predittore e D_cal restano fissi — RIUSATI da §12 (results/predictor_density_
sweep.pt, allenato su individui a n_peds=6, k_dep=0; D_cal rigenerato
deterministicamente con lo stesso seed, nessun bisogno di riallenare).
k_dep=0 fisso. Stessa griglia di densità (sottoinsieme) di §12 per
confronto punto-a-punto diretto: individui vs gruppi, stessa n_peds.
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
from density_sweep import (K_DEP_FIXED, n_runs_for_density,                # noqa: E402
                            mean_min_neighbor_dist, mean_n_neighbors)

DENSITY_GRID = [20, 50, 100, 180]   # sottoinsieme di §12, per confronto diretto


def main():
    cfg = yaml.safe_load(open(os.path.join(ROOT, "config.yaml")))
    sfm_cfg_indiv = dict(cfg["sfm"])
    sfm_cfg_indiv.update(cfg["scenarios"]["corridor"])
    sfm_cfg_groups = dict(cfg["sfm"])
    sfm_cfg_groups.update(cfg["scenarios"]["corridor_groups"])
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

    print("== 2/2: sweep su densita' di test CON GRUPPI (predittore e D_cal fissi) ==")
    h_kind = cfg["h_variants"][0]
    summary = []
    for n_peds_test in DENSITY_GRID:
        n_runs = n_runs_for_density(n_peds_test)
        raw_test = generate_pool(sfm_cfg_groups, n_runs, n_peds_test,
                                  seed0=seed * 1000 + 900000 + n_peds_test, scenario="corridor_groups")
        test_windows = filter_windows_by_kdep(raw_test, sfm_cfg_groups["radius"], sfm_cfg_groups["B"], K_DEP_FIXED)
        test_windows = subsample(test_windows, scale["max_test_windows_per_kdep"], seed)
        nn_dist = mean_min_neighbor_dist(test_windows)
        n_nb = mean_n_neighbors(test_windows)

        stream, n_traj = build_stream(test_windows, cfg["test_stream"]["shuffle_seed"])
        records, n0 = run_online(model, cal_windows, stream, cfg, h_kind)
        save_calib(records, cfg["H"], n0, len(stream),
                   os.path.join(ROOT, f"results/calib_groups_density{n_peds_test}.npz"))

        cov_tupac = float(np.mean([r["cov_tupac"] for r in records]))
        cov_tuc = float(np.mean([r["cov_tuc"] for r in records]))
        cov_static = float(np.mean([r["cov_static"] for r in records]))
        r_vals = np.array([r["r"] for r in records])
        area_tupac_vals = np.array([r["area_tupac"] for r in records], dtype=float)
        area_static_vals = np.array([r["area_static"] for r in records], dtype=float)
        n_finite_tupac = int(np.isfinite(area_tupac_vals).sum())

        summary.append({
            "n_peds_test": n_peds_test,
            "n_runs": n_runs,
            "n_raw_windows": len(raw_test),
            "n_windows": len(test_windows),
            "n_traj": n_traj,
            "n_events": len(stream),
            "mean_n_neighbors": n_nb,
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
        print(f"   [gruppi] n_peds_test={n_peds_test}: {len(test_windows)} finestre, {n_traj} traiettorie, "
              f"{len(stream)} eventi, <dist NN>={nn_dist:.2f}m | "
              f"cov TUPAC={cov_tupac:.4f} TUC={cov_tuc:.4f} static={cov_static:.4f} "
              f"| r_p95={summary[-1]['r_p95']:.2f} r_max={summary[-1]['r_max']:.2f} "
              f"({time.time()-t0:.0f}s)")

        with open(os.path.join(ROOT, "results/group_density_sweep_summary.json"), "w") as f:
            json.dump({"k_dep_fixed": K_DEP_FIXED, "n_peds_baseline": n_peds_baseline,
                       "group_size": sfm_cfg_groups.get("group_size"), "summary": summary}, f, indent=2)

    print(f"fatto in {time.time()-t0:.0f}s totali. Riepilogo in results/group_density_sweep_summary.json")


if __name__ == "__main__":
    main()
