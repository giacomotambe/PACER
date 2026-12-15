"""
Esperimento "rompi TUPAC" — dimensione del gruppo crescente, densità FISSA.

Isola l'effetto "gruppo" da quello "densità" (confuso in §13, dove crescevano
insieme e il filtro k_dep=0 introduceva un forte artefatto di selezione ad
alta densità): qui n_peds_test resta fisso a N_PEDS_FIXED=50 per TUTTI i
livelli, e cresce solo group_size (1..50 pedoni/gruppo). group_size=1 =>
nessuna coesione, equivalente (a meno del seed) alla scena individui di §12
a n_peds=50; group_size=50 => un unico grande gruppo (flusso monodirezionale,
nessun conflitto bidirezionale residuo — un caso limite, non più un vero
"corridoio bidirezionale").

Predittore e D_cal: RIUSATI identici da §12/§13 (results/predictor_density_
sweep.pt, D_cal rigenerato deterministicamente con lo stesso seed). k_dep=0
fisso. n_runs FISSO per tutti i livelli (dipende solo dalla densità, non dal
group_size) — a differenza di §13, qui il numero di run indipendenti nel
pool di test non varia con il fattore sotto studio.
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
from density_sweep import K_DEP_FIXED, n_runs_for_density, \
    mean_min_neighbor_dist, mean_n_neighbors                              # noqa: E402

N_PEDS_FIXED = 50
GROUP_SIZE_GRID = [1, 2, 3, 5, 10, 20, 35, 50]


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

    n_runs = n_runs_for_density(N_PEDS_FIXED)   # fisso, dipende solo dalla densita' (§13 limite risolto)
    print(f"== 2/2: sweep su group_size a densita' fissa n_peds={N_PEDS_FIXED} (n_runs={n_runs} per livello) ==")
    h_kind = cfg["h_variants"][0]
    summary = []
    for group_size in GROUP_SIZE_GRID:
        sfm_cfg_g = dict(cfg["sfm"])
        sfm_cfg_g.update(cfg["scenarios"]["corridor_groups"])
        sfm_cfg_g["group_size"] = group_size

        raw_test = generate_pool(sfm_cfg_g, n_runs, N_PEDS_FIXED,
                                  seed0=seed * 1000 + 950000 + group_size * 7919,
                                  scenario="corridor_groups")
        test_windows = filter_windows_by_kdep(raw_test, sfm_cfg_g["radius"], sfm_cfg_g["B"], K_DEP_FIXED)
        test_windows = subsample(test_windows, scale["max_test_windows_per_kdep"], seed)
        nn_dist = mean_min_neighbor_dist(test_windows)
        n_nb = mean_n_neighbors(test_windows)

        stream, n_traj = build_stream(test_windows, cfg["test_stream"]["shuffle_seed"])
        records, n0 = run_online(model, cal_windows, stream, cfg, h_kind)
        save_calib(records, cfg["H"], n0, len(stream),
                   os.path.join(ROOT, f"results/calib_groupsize{group_size}.npz"))

        cov_tupac = float(np.mean([r["cov_tupac"] for r in records]))
        cov_tuc = float(np.mean([r["cov_tuc"] for r in records]))
        cov_static = float(np.mean([r["cov_static"] for r in records]))
        r_vals = np.array([r["r"] for r in records])
        area_tupac_vals = np.array([r["area_tupac"] for r in records], dtype=float)
        area_static_vals = np.array([r["area_static"] for r in records], dtype=float)
        n_finite_tupac = int(np.isfinite(area_tupac_vals).sum())

        summary.append({
            "group_size": group_size,
            "n_peds_test": N_PEDS_FIXED,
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
        print(f"   group_size={group_size}: {len(test_windows)}/{len(raw_test)} finestre "
              f"({100.0*len(test_windows)/max(len(raw_test),1):.1f}% superstiti), {n_traj} traiettorie, "
              f"{len(stream)} eventi, <dist NN>={nn_dist:.2f}m | "
              f"cov TUPAC={cov_tupac:.4f} TUC={cov_tuc:.4f} static={cov_static:.4f} "
              f"| r_p95={summary[-1]['r_p95']:.2f} r_max={summary[-1]['r_max']:.2f} "
              f"({time.time()-t0:.0f}s)")

        with open(os.path.join(ROOT, "results/group_size_sweep_summary.json"), "w") as f:
            json.dump({"k_dep_fixed": K_DEP_FIXED, "n_peds_baseline": n_peds_baseline,
                       "n_peds_test_fixed": N_PEDS_FIXED, "summary": summary}, f, indent=2)

    print(f"fatto in {time.time()-t0:.0f}s totali. Riepilogo in results/group_size_sweep_summary.json")


if __name__ == "__main__":
    main()
