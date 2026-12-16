"""
Confronto tra scenari SFM (discussione post-report): stesso protocollo
(training/D_cal a dipendenza minima, poi un pool di test denso SENZA filtro
k_dep — la condizione piu' esigente, equivalente a k_dep=0 nello sweep
principale, §5 report) ripetuto su 4 scenari:

  - corridor       (originale, §1 report)
  - corridor_soft  (stessa geometria, repulsione pedone-pedone piu' dolce)
  - cross          (due flussi ortogonali, incrocio al centro)
  - open_field     (goal-seeking dinamico in area aperta, massima eterogeneita')

Per ciascuno: training+D_cal una volta sola, un solo pool di test denso,
un solo giro di calibrazione TUPAC/TUC/statico — NON l'intera griglia k_dep
(costo non giustificato per un confronto di scenari, vedi config.yaml).
Obiettivo: verificare se corridor_soft/cross/open_field riducono la coda
bimodale degli score (§5/§8/§11 report) e/o l'anisotropia sigma_x/sigma_y
(degenerazione "tutti camminano lungo x" del solo corridoio, §8 report).
"""
import os
import sys
import time
import json
import numpy as np
import torch
import yaml

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")))
import percorsi  # noqa: E402  (librerie condivise, configurazione, modelli)
sys.path.insert(0, os.path.dirname(__file__))

from generate_dataset import generate_pool                          # noqa: E402
from independence import filter_windows_by_kdep                       # noqa: E402
from train import train as train_predictor                              # noqa: E402
from online_loop import build_stream, run_online, predict_window          # noqa: E402
from dependency_sweep import subsample, save_calib                          # noqa: E402


def scenario_cfg(cfg, scenario):
    sfm_cfg = dict(cfg["sfm"])
    sfm_cfg.update(cfg["scenarios"].get(scenario, {}))
    return sfm_cfg


def run_scenario(cfg, scenario, seed):
    sfm_cfg = scenario_cfg(cfg, scenario)
    dep_cfg = cfg["dependency"]
    sc = cfg["scenario_comparison"]
    t0 = time.time()

    raw_train = generate_pool(sfm_cfg, sc["n_runs_train"], sfm_cfg["n_peds_baseline"],
                               seed0=seed * 1000, scenario=scenario)
    train_windows = filter_windows_by_kdep(raw_train, sfm_cfg["radius"], sfm_cfg["B"],
                                            dep_cfg["k_dep_baseline"])
    train_windows = subsample(train_windows, sc["max_train_windows"], seed)
    print(f"[{scenario}] train: {len(raw_train)} grezze -> {len(train_windows)}  ({time.time()-t0:.0f}s)")

    raw_cal = generate_pool(sfm_cfg, sc["n_runs_cal"], sfm_cfg["n_peds_baseline"],
                             seed0=seed * 1000 + 500000, scenario=scenario)
    cal_windows = filter_windows_by_kdep(raw_cal, sfm_cfg["radius"], sfm_cfg["B"],
                                          dep_cfg["k_dep_baseline"])
    cal_windows = subsample(cal_windows, sc["max_cal_windows"], seed)
    print(f"[{scenario}] cal: {len(raw_cal)} grezze -> {len(cal_windows)} (n0)  ({time.time()-t0:.0f}s)")

    cfg_local = dict(cfg)
    cfg_local["predictor"] = dict(cfg["predictor"])
    cfg_local["predictor"]["epochs"] = sc["epochs"]
    model = train_predictor(train_windows, cfg_local,
                             out_path=os.path.join(ROOT, f"results/predictor_{scenario}.pt"),
                             log_path=os.path.join(ROOT, f"results/train_log_{scenario}.json"),
                             seed=seed)
    print(f"[{scenario}] training fatto  ({time.time()-t0:.0f}s)")

    raw_test = generate_pool(sfm_cfg, sc["n_runs_test_pool"], sfm_cfg["n_peds_test_pool"],
                              seed0=seed * 1000 + 900000, scenario=scenario)
    test_windows = subsample(raw_test, sc["max_test_windows"], seed)  # NESSUN filtro k_dep: densita' naturale
    print(f"[{scenario}] test pool: {len(raw_test)} grezze -> {len(test_windows)} (nessun filtro k_dep)")

    stream, n_traj = build_stream(test_windows, cfg["test_stream"]["shuffle_seed"])
    records, n0 = run_online(model, cal_windows, stream, cfg, cfg["h_variants"][0])
    save_calib(records, cfg["H"], n0, len(stream),
               os.path.join(ROOT, f"results/calib_scenario_{scenario}.npz"))

    # diagnosi: sigma_x/sigma_y sulla stessa pool di test (offset k=6, meta' orizzonte)
    sx_list, sy_list = [], []
    for w in test_windows[:400]:
        mu_abs, Sigma = predict_window(model, w)
        S = Sigma[5]
        sx_list.append(float(np.sqrt(S[0, 0]))); sy_list.append(float(np.sqrt(S[1, 1])))
    sx, sy = np.array(sx_list), np.array(sy_list)

    r6 = np.array(records)
    r6 = [rec["r"] for rec in records if rec["k"] == 6]
    r6 = np.array(r6)
    cov_tupac = np.mean([rec["cov_tupac"] for rec in records])
    cov_tuc = np.mean([rec["cov_tuc"] for rec in records])
    cov_static = np.mean([rec["cov_static"] for rec in records])
    finite_t = np.isfinite([rec["area_tupac"] for rec in records])
    finite_s = np.isfinite([rec["area_static"] for rec in records])
    area_tupac = float(np.median(np.array([rec["area_tupac"] for rec in records])[finite_t]))
    area_static = float(np.median(np.array([rec["area_static"] for rec in records])[finite_s]))

    summary = {
        "scenario": scenario, "n0": n0, "n_test_events": len(stream), "n_traj": n_traj,
        "cov_tupac": cov_tupac, "cov_tuc": cov_tuc, "cov_static": cov_static,
        "area_tupac": area_tupac, "area_static": area_static,
        "area_ratio": area_tupac / area_static if area_static > 0 else None,
        "sigma_x_mean": float(sx.mean()), "sigma_y_mean": float(sy.mean()),
        "sigma_y_over_x": float(np.median(sy / sx)),
        "score_p50": float(np.percentile(r6, 50)), "score_p90": float(np.percentile(r6, 90)),
        "score_p99": float(np.percentile(r6, 99)), "score_p99_5": float(np.percentile(r6, 99.5)),
        "score_max": float(r6.max()),
        "elapsed_s": time.time() - t0,
    }
    print(f"[{scenario}] FATTO in {summary['elapsed_s']:.0f}s: cov_tupac={cov_tupac:.4f} "
          f"cov_static={cov_static:.4f} area_ratio={summary['area_ratio']:.2f} "
          f"sigma_y/x={summary['sigma_y_over_x']:.2f} p99.5={summary['score_p99_5']:.2f} "
          f"max={summary['score_max']:.2f}")
    return summary


def main():
    cfg = yaml.safe_load(open(percorsi.CONFIG_SFM))
    scenarios = ["corridor", "corridor_soft", "cross", "open_field"]
    results = []
    for scenario in scenarios:
        results.append(run_scenario(cfg, scenario, seed=cfg["seed"]))
        with open(os.path.join(ROOT, "results/scenario_comparison.json"), "w") as f:
            json.dump(results, f, indent=2)
    print("fatto. Riepilogo in results/scenario_comparison.json")


if __name__ == "__main__":
    main()
