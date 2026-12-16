"""Come dependency_sweep.py (§5), ma parametrizzato per scenario — usato qui
per ripetere lo sweep completo su k_dep anche per "open_field" (§10/§11
report), con lo stesso protocollo/scala di dataset_scale del corridoio, cosi'
i due sweep sono direttamente confrontabili punto per punto sulla griglia
k_dep. Output su file suffissati dallo scenario per non sovrascrivere i
risultati del corridoio originale."""
import os
import sys
import time
import json
import numpy as np
import yaml

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")))
import percorsi  # noqa: E402  (librerie condivise, configurazione, modelli)
sys.path.insert(0, os.path.dirname(__file__))

from generate_dataset import generate_pool                     # noqa: E402
from independence import filter_windows_by_kdep                  # noqa: E402
from train import train as train_predictor                         # noqa: E402
from online_loop import build_stream, run_online, predict_window     # noqa: E402
from dependency_sweep import subsample, save_calib                     # noqa: E402


def run_sweep(cfg, scenario):
    sfm_cfg = dict(cfg["sfm"])
    sfm_cfg.update(cfg["scenarios"].get(scenario, {}))
    dep_cfg = cfg["dependency"]
    scale = cfg["dataset_scale"]
    seed = cfg["seed"]
    t0 = time.time()

    print(f"[{scenario}] 1/4: pool baseline (training)")
    raw_train = generate_pool(sfm_cfg, scale["n_runs_train"], sfm_cfg["n_peds_baseline"],
                               seed0=seed * 1000, scenario=scenario)
    train_windows = filter_windows_by_kdep(raw_train, sfm_cfg["radius"], sfm_cfg["B"],
                                            dep_cfg["k_dep_baseline"])
    train_windows = subsample(train_windows, scale["max_train_windows"], seed)
    print(f"[{scenario}]   {len(raw_train)} -> {len(train_windows)}  ({time.time()-t0:.0f}s)")

    print(f"[{scenario}] 1b/4: pool baseline (D_cal)")
    raw_cal = generate_pool(sfm_cfg, scale["n_runs_cal"], sfm_cfg["n_peds_baseline"],
                             seed0=seed * 1000 + 500000, scenario=scenario)
    cal_windows = filter_windows_by_kdep(raw_cal, sfm_cfg["radius"], sfm_cfg["B"],
                                          dep_cfg["k_dep_baseline"])
    cal_windows = subsample(cal_windows, scale["max_cal_windows"], seed)
    print(f"[{scenario}]   {len(raw_cal)} -> {len(cal_windows)} (n0)  ({time.time()-t0:.0f}s)")

    print(f"[{scenario}] 2/4: training")
    model = train_predictor(train_windows, cfg,
                             out_path=os.path.join(ROOT, f"results/predictor_{scenario}_sweep.pt"),
                             log_path=os.path.join(ROOT, f"results/train_log_{scenario}_sweep.json"),
                             seed=seed)
    print(f"[{scenario}]   fatto ({time.time()-t0:.0f}s)")

    print(f"[{scenario}] 3/4: pool di test (condiviso da tutta la griglia k_dep)")
    raw_test = generate_pool(sfm_cfg, scale["n_runs_test_pool"], sfm_cfg["n_peds_test_pool"],
                              seed0=seed * 1000 + 900000, scenario=scenario)
    print(f"[{scenario}]   {len(raw_test)} finestre grezze  ({time.time()-t0:.0f}s)")

    baseline_test = filter_windows_by_kdep(raw_test, sfm_cfg["radius"], sfm_cfg["B"],
                                            dep_cfg["k_dep_baseline"])
    baseline_test = subsample(baseline_test, scale["max_test_windows_per_kdep"], seed)
    Mu, Truth = [], []
    for w in baseline_test:
        mu_abs, _ = predict_window(model, w)
        Mu.append(mu_abs)
        Truth.append(w["pred_abs"][:, w["primary_idx"], :])
    np.savez_compressed(os.path.join(ROOT, f"results/ade_fde_{scenario}.npz"),
                         Mu=np.array(Mu), Truth=np.array(Truth))

    print(f"[{scenario}] 4/4: sweep su k_dep")
    h_kind = cfg["h_variants"][0]
    summary = []
    for k_dep in dep_cfg["k_dep_grid"]:
        test_windows = filter_windows_by_kdep(raw_test, sfm_cfg["radius"], sfm_cfg["B"], k_dep)
        test_windows = subsample(test_windows, scale["max_test_windows_per_kdep"], seed)
        stream, n_traj = build_stream(test_windows, cfg["test_stream"]["shuffle_seed"])
        records, n0 = run_online(model, cal_windows, stream, cfg, h_kind)
        save_calib(records, cfg["H"], n0, len(stream),
                   os.path.join(ROOT, f"results/calib_{scenario}_kdep{k_dep}.npz"))
        cov_tupac = np.mean([r["cov_tupac"] for r in records])
        cov_tuc = np.mean([r["cov_tuc"] for r in records])
        cov_static = np.mean([r["cov_static"] for r in records])
        area_tupac = np.median([r["area_tupac"] for r in records])
        area_static = np.median([r["area_static"] for r in records])
        summary.append({"k_dep": k_dep, "n_traj": n_traj, "n_windows": len(test_windows),
                         "n_events": len(stream), "cov_tupac": cov_tupac, "cov_tuc": cov_tuc,
                         "cov_static": cov_static, "area_tupac": area_tupac,
                         "area_static": area_static})
        print(f"[{scenario}]   k_dep={k_dep}: {len(test_windows)} finestre, {n_traj} traiettorie, "
              f"{len(stream)} eventi | cov TUPAC={cov_tupac:.4f} static={cov_static:.4f} "
              f"({time.time()-t0:.0f}s)")

    with open(os.path.join(ROOT, f"results/sweep_summary_{scenario}.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print(f"[{scenario}] fatto in {time.time()-t0:.0f}s. Riepilogo in results/sweep_summary_{scenario}.json")
    return summary


if __name__ == "__main__":
    scenario = sys.argv[1] if len(sys.argv) > 1 else "open_field"
    cfg = yaml.safe_load(open(percorsi.CONFIG_SFM))
    run_sweep(cfg, scenario)
