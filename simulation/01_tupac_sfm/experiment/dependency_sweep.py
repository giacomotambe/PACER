"""
Esperimento centrale (§5 della spec SFM-SFM): copertura TUPAC al crescere
della dipendenza tra pedoni nello stream di test, a training/D_cal fissati
una volta sola a dipendenza minima (§4).

Pipeline:
  1. Genera pool baseline (training + D_cal) da run SFM indipendenti,
     filtrate a k_dep_baseline (dipendenza minima raggiungibile).
  2. Allena Social-STGCNN una volta sola su questo pool.
  3. Genera UN SOLO pool di run "test" (piu' densi, piu' incontri) — la
     stessa popolazione di run e' riusata per TUTTI i punti della griglia
     k_dep (§5): ogni valore filtra lo STESSO pool, isolando l'effetto del
     filtro dall'effetto di un ricampionamento casuale diverso per punto.
  4. Per ciascun k_dep in griglia: filtra il pool di test, costruisce lo
     stream (§2.1, run indipendenti mescolate/concatenate), esegue la
     calibrazione online TUPAC/TUC/statico, salva risultati.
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

from generate_dataset import generate_pool, OBS_LEN, PRED_LEN   # noqa: E402
from independence import filter_windows_by_kdep                   # noqa: E402
from train import train as train_predictor                          # noqa: E402
from social_stgcnn import SocialSTGCNN                                # noqa: E402
from online_loop import build_stream, run_online, predict_window         # noqa: E402


def subsample(windows, max_n, seed):
    if max_n is None or len(windows) <= max_n:
        return windows
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(windows), size=max_n, replace=False)
    return [windows[i] for i in sorted(idx)]


def save_calib(records, H, n0, n_test, path):
    by_k = {k: {"t": [], "r": [], "q_tupac": [], "cov_tupac": [], "q_tuc": [], "cov_tuc": [],
                 "cov_static": [], "area_tupac": [], "area_static": [], "q_static": None}
            for k in range(1, H + 1)}
    for rec in records:
        k = rec["k"]
        d = by_k[k]
        for key in ["t", "r", "q_tupac", "cov_tupac", "q_tuc", "cov_tuc",
                    "cov_static", "area_tupac", "area_static"]:
            d[key].append(rec[key])
        d["q_static"] = rec["q_static"]
    arrs = {}
    for k in range(1, H + 1):
        for key in ["t", "r", "q_tupac", "cov_tupac", "q_tuc", "cov_tuc",
                    "cov_static", "area_tupac", "area_static"]:
            arrs[f"k{k}_{key}"] = np.array(by_k[k][key])
        arrs[f"k{k}_q_static"] = np.array(by_k[k]["q_static"])
    arrs["H"] = H
    arrs["n0"] = n0
    arrs["n_test"] = n_test
    np.savez_compressed(path, **arrs)


def main():
    cfg = yaml.safe_load(open(percorsi.CONFIG_SFM))
    sfm_cfg = cfg["sfm"]
    dep_cfg = cfg["dependency"]
    scale = cfg["dataset_scale"]
    seed = cfg["seed"]
    os.makedirs(os.path.join(ROOT, "results"), exist_ok=True)

    t0 = time.time()
    print("== 1/4: generazione pool baseline (training) ==")
    raw_train = generate_pool(sfm_cfg, scale["n_runs_train"], sfm_cfg["n_peds_baseline"],
                               seed0=seed * 1000)
    train_windows = filter_windows_by_kdep(raw_train, sfm_cfg["radius"], sfm_cfg["B"],
                                            dep_cfg["k_dep_baseline"])
    train_windows = subsample(train_windows, scale["max_train_windows"], seed)
    print(f"   {len(raw_train)} finestre grezze -> {len(train_windows)} dopo filtro "
          f"k_dep={dep_cfg['k_dep_baseline']} + tetto  ({time.time()-t0:.1f}s)")

    print("== 1b/4: generazione pool baseline (D_cal) ==")
    raw_cal = generate_pool(sfm_cfg, scale["n_runs_cal"], sfm_cfg["n_peds_baseline"],
                             seed0=seed * 1000 + 500000)
    cal_windows = filter_windows_by_kdep(raw_cal, sfm_cfg["radius"], sfm_cfg["B"],
                                          dep_cfg["k_dep_baseline"])
    cal_windows = subsample(cal_windows, scale["max_cal_windows"], seed)
    print(f"   {len(raw_cal)} finestre grezze -> {len(cal_windows)} dopo filtro+tetto "
          f"({time.time()-t0:.1f}s)")

    print("== 2/4: training Social-STGCNN (una sola volta, §5 punto 1) ==")
    model = train_predictor(train_windows, cfg,
                             out_path=os.path.join(ROOT, "results/predictor.pt"),
                             log_path=os.path.join(ROOT, "results/train_log.json"),
                             seed=seed)
    print(f"   fatto ({time.time()-t0:.1f}s)")

    print("== 3/4: generazione pool di test (condiviso da tutta la griglia k_dep) ==")
    raw_test = generate_pool(sfm_cfg, scale["n_runs_test_pool"], sfm_cfg["n_peds_test_pool"],
                              seed0=seed * 1000 + 900000)
    print(f"   {len(raw_test)} finestre grezze nel pool di test ({time.time()-t0:.1f}s)")

    # ADE/FDE del predittore puro su test a dipendenza minima (§6, ultimo punto)
    baseline_test = filter_windows_by_kdep(raw_test, sfm_cfg["radius"], sfm_cfg["B"],
                                            dep_cfg["k_dep_baseline"])
    baseline_test = subsample(baseline_test, scale["max_test_windows_per_kdep"], seed)
    Mu, Truth = [], []
    for w in baseline_test:
        mu_abs, _ = predict_window(model, w)
        Mu.append(mu_abs)
        Truth.append(w["pred_abs"][:, w["primary_idx"], :])
    np.savez_compressed(os.path.join(ROOT, "results/ade_fde_baseline.npz"),
                         Mu=np.array(Mu), Truth=np.array(Truth))

    print("== 4/4: sweep su k_dep (§5) ==")
    h_kind = cfg["h_variants"][0]
    summary = []
    for k_dep in dep_cfg["k_dep_grid"]:
        test_windows = filter_windows_by_kdep(raw_test, sfm_cfg["radius"], sfm_cfg["B"], k_dep)
        test_windows = subsample(test_windows, scale["max_test_windows_per_kdep"], seed)
        stream, n_traj = build_stream(test_windows, cfg["test_stream"]["shuffle_seed"])
        records, n0 = run_online(model, cal_windows, stream, cfg, h_kind)
        save_calib(records, cfg["H"], n0, len(stream),
                   os.path.join(ROOT, f"results/calib_kdep{k_dep}.npz"))
        cov_tupac = np.mean([r["cov_tupac"] for r in records])
        cov_tuc = np.mean([r["cov_tuc"] for r in records])
        cov_static = np.mean([r["cov_static"] for r in records])
        area_tupac = np.median([r["area_tupac"] for r in records])
        area_static = np.median([r["area_static"] for r in records])
        summary.append({"k_dep": k_dep, "n_traj": n_traj, "n_windows": len(test_windows),
                         "n_events": len(stream), "cov_tupac": cov_tupac, "cov_tuc": cov_tuc,
                         "cov_static": cov_static, "area_tupac": area_tupac,
                         "area_static": area_static})
        print(f"   k_dep={k_dep}: {len(test_windows)} finestre, {n_traj} traiettorie, "
              f"{len(stream)} eventi | cov TUPAC={cov_tupac:.4f} static={cov_static:.4f} "
              f"({time.time()-t0:.1f}s)")

    with open(os.path.join(ROOT, "results/sweep_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print(f"fatto in {time.time()-t0:.1f}s totali. Riepilogo in results/sweep_summary.json")


if __name__ == "__main__":
    main()
