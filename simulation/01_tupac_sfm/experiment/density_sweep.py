"""
Esperimento "rompi TUPAC" — densita' crescente nel corridoio, k_dep=0 fisso.

Richiesta utente: usare SFM (non ATC), senza spezzare in finestre/blocchi
(stream online standard come in dependency_sweep.py), tenendo k_dep=0 fisso
(soglia minima del filtro di indipendenza, sfm/independence.py: scarta solo
le finestre con compenetrazione fisica dei corpi, altrimenti nessun filtro),
e aumentando progressivamente n_peds nello scenario "corridor" fino a
osservare un crollo della copertura empirica di TUPAC.

Disegno (a differenza di dependency_sweep.py, dove la variabile e' il FILTRO
k_dep su un pool di test fisso): qui la variabile e' la densita' della
SIMULAZIONE stessa. Predittore e D_cal restano fissi, costruiti UNA SOLA
VOLTA a densita' di baseline (n_peds_baseline, §sfm) con k_dep=0 — cosi' ogni
aumento di densita' nel test introduce un vero mismatch di distribuzione
predittore/D_cal vs stream di test (violazione dell'ipotesi di scambiabilita'
alla base della garanzia TUPAC, non solo piu' dipendenza seriale entro lo
stream) — e' il modo teoricamente corretto per provare a "rompere" la
garanzia, non solo a degradarla.
"""
import os
import sys
import time
import json
import math
import numpy as np
import yaml

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")))
import percorsi  # noqa: E402  (librerie condivise, configurazione, modelli)
sys.path.insert(0, os.path.dirname(__file__))

from generate_dataset import generate_pool, OBS_LEN, PRED_LEN    # noqa: E402
from independence import filter_windows_by_kdep                    # noqa: E402
from train import train as train_predictor                           # noqa: E402
from online_loop import build_stream, run_online, predict_window        # noqa: E402
from dependency_sweep import subsample, save_calib                        # noqa: E402

K_DEP_FIXED = 0
# livelli di densita' del test: dalla baseline (matched) fino a scenari
# molto affollati per il corridoio 20m x 6m (120 m^2)
DENSITY_GRID = [6, 10, 20, 35, 50, 75, 100, 140, 180]
TARGET_TEST_WINDOWS = 1500      # ~= max_test_windows_per_kdep del config esistente
MIN_RUNS = 60                    # run indipendenti minimi anche ad alta densita'


def n_runs_for_density(n_peds, target=TARGET_TEST_WINDOWS, min_runs=MIN_RUNS):
    # stima ~n_peds finestre utili per run (un pedone puo' non contribuire
    # finestre se muore/esce prima di completare 8:12 osservati+predetti)
    est_per_run = max(1, n_peds)
    n = max(min_runs, math.ceil(target / est_per_run) + 20)
    return min(n, 1600)   # tetto per non esplodere il tempo alle densita' basse


def mean_min_neighbor_dist(windows, primary_key="primary_idx"):
    """Metrica descrittiva di intensita' di interazione: distanza media, sul
    primo istante osservato, tra il pedone primario e il vicino piu' vicino
    (inf se nessun vicino nella finestra)."""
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


def mean_n_neighbors(windows):
    return float(np.mean([w["obs_abs"].shape[1] - 1 for w in windows])) if windows else 0.0


def main():
    cfg = yaml.safe_load(open(percorsi.CONFIG_SFM))
    sfm_cfg = dict(cfg["sfm"])
    sfm_cfg.update(cfg["scenarios"]["corridor"])
    scale = cfg["dataset_scale"]
    seed = cfg["seed"]
    n_peds_baseline = sfm_cfg["n_peds_baseline"]
    os.makedirs(os.path.join(ROOT, "results"), exist_ok=True)
    t0 = time.time()

    print(f"== 1/3: pool baseline (training), n_peds={n_peds_baseline}, k_dep={K_DEP_FIXED} ==")
    raw_train = generate_pool(sfm_cfg, scale["n_runs_train"], n_peds_baseline,
                               seed0=seed * 1000, scenario="corridor")
    train_windows = filter_windows_by_kdep(raw_train, sfm_cfg["radius"], sfm_cfg["B"], K_DEP_FIXED)
    train_windows = subsample(train_windows, scale["max_train_windows"], seed)
    print(f"   {len(raw_train)} -> {len(train_windows)} finestre train  ({time.time()-t0:.0f}s)")

    print(f"== 1b/3: pool baseline (D_cal), n_peds={n_peds_baseline}, k_dep={K_DEP_FIXED} ==")
    raw_cal = generate_pool(sfm_cfg, scale["n_runs_cal"], n_peds_baseline,
                             seed0=seed * 1000 + 500000, scenario="corridor")
    cal_windows = filter_windows_by_kdep(raw_cal, sfm_cfg["radius"], sfm_cfg["B"], K_DEP_FIXED)
    cal_windows = subsample(cal_windows, scale["max_cal_windows"], seed)
    print(f"   {len(raw_cal)} -> {len(cal_windows)} finestre D_cal (n0)  ({time.time()-t0:.0f}s)")

    print("== 2/3: training Social-STGCNN (una sola volta, a densita' di baseline) ==")
    model = train_predictor(train_windows, cfg,
                             out_path=os.path.join(ROOT, "results/predictor_density_sweep.pt"),
                             log_path=os.path.join(ROOT, "results/train_log_density_sweep.json"),
                             seed=seed)
    print(f"   fatto ({time.time()-t0:.0f}s)")

    print("== 3/3: sweep su densita' di test (predittore e D_cal fissi) ==")
    h_kind = cfg["h_variants"][0]
    summary = []
    for n_peds_test in DENSITY_GRID:
        n_runs = n_runs_for_density(n_peds_test)
        raw_test = generate_pool(sfm_cfg, n_runs, n_peds_test,
                                  seed0=seed * 1000 + 900000 + n_peds_test, scenario="corridor")
        test_windows = filter_windows_by_kdep(raw_test, sfm_cfg["radius"], sfm_cfg["B"], K_DEP_FIXED)
        test_windows = subsample(test_windows, scale["max_test_windows_per_kdep"], seed)
        nn_dist = mean_min_neighbor_dist(test_windows)
        n_nb = mean_n_neighbors(test_windows)

        stream, n_traj = build_stream(test_windows, cfg["test_stream"]["shuffle_seed"])
        records, n0 = run_online(model, cal_windows, stream, cfg, h_kind)
        save_calib(records, cfg["H"], n0, len(stream),
                   os.path.join(ROOT, f"results/calib_density{n_peds_test}.npz"))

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
        print(f"   n_peds_test={n_peds_test}: {len(test_windows)} finestre, {n_traj} traiettorie, "
              f"{len(stream)} eventi, <dist NN>={nn_dist:.2f}m | "
              f"cov TUPAC={cov_tupac:.4f} TUC={cov_tuc:.4f} static={cov_static:.4f} "
              f"| r_p95={summary[-1]['r_p95']:.2f} r_max={summary[-1]['r_max']:.2f} "
              f"({time.time()-t0:.0f}s)")

        with open(os.path.join(ROOT, "results/density_sweep_summary.json"), "w") as f:
            json.dump({"k_dep_fixed": K_DEP_FIXED, "n_peds_baseline": n_peds_baseline,
                       "summary": summary}, f, indent=2)

    print(f"fatto in {time.time()-t0:.0f}s totali. Riepilogo in results/density_sweep_summary.json")


if __name__ == "__main__":
    main()
