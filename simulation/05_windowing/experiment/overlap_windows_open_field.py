"""
Esperimento: finestre di predizione SOVRAPPOSTE vs non sovrapposte (§10.3
report), richiesto esplicitamente dall'utente. Tutti gli esperimenti "core"
(§4/§5, §10, §10.1) usano `generate_pool`/`build_windows_from_run` con lo
stride di default (`stride=SEQ_LEN=20`, non sovrapposte, "tumbling"): la
finestra di un pedone riparte esattamente dove finisce la precedente.

Qui si ripete il punto k_dep=0 (massima dipendenza) dello sweep completo su
campo aperto (§10.1), stesso predittore e stesso D_cal (dipendenza minima,
invariati), ma con DUE costruzioni del test a confronto sullo STESSO pool
di run SFM grezzo (stesso seed => traiettorie fisiche identiche):

  - baseline:  stride=SEQ_LEN=20 (non sovrapposte, come ovunque nel report)
  - overlap:   stride=4           (finestre a scorrimento ogni 1.6s, come
                                    nella demo animata §10.2)

Stesso tetto di eventi (max_test_windows_per_kdep=1500) per un confronto
equo a parita' di lunghezza di stream. In piu' del confronto di copertura/
area, si misura l'autocorrelazione (lag-1) dello score tra eventi
CONSECUTIVI della stessa traiettoria nello stream — la diagnosi diretta del
perche' le finestre sovrapposte violano l'assunzione di eventi "quasi
indipendenti" anche a k_dep=0 (che filtra solo la dipendenza TRA pedoni
diversi, non l'autocorrelazione temporale ENTRO lo stesso pedone).
"""
import os
import sys
import json
import time
import numpy as np
import yaml

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "sfm"))
sys.path.insert(0, os.path.join(ROOT, "predictor"))
sys.path.insert(0, os.path.join(ROOT, "calibration"))
sys.path.insert(0, os.path.dirname(__file__))

from generate_dataset import generate_pool, SEQ_LEN                    # noqa: E402
from independence import filter_windows_by_kdep                          # noqa: E402
from online_loop import build_stream, run_online, predict_window           # noqa: E402
from nonconformity import mahalanobis_score                                  # noqa: E402
from dependency_sweep import subsample, save_calib                             # noqa: E402
import torch                                                                     # noqa: E402
from social_stgcnn import SocialSTGCNN                                               # noqa: E402
from generate_dataset import OBS_LEN, PRED_LEN                                         # noqa: E402


def build_open_field_cal(cfg, sfm_cfg):
    """Stessa identica ricetta di dependency_sweep_scenario.py per open_field
    (§10.1): D_cal a dipendenza minima, scala dataset_scale (n0=8000)."""
    dep_cfg = cfg["dependency"]
    scale = cfg["dataset_scale"]
    seed = cfg["seed"]
    raw_cal = generate_pool(sfm_cfg, scale["n_runs_cal"], sfm_cfg["n_peds_baseline"],
                             seed0=seed * 1000 + 500000, scenario="open_field")
    cal_windows = filter_windows_by_kdep(raw_cal, sfm_cfg["radius"], sfm_cfg["B"],
                                          dep_cfg["k_dep_baseline"])
    cal_windows = subsample(cal_windows, scale["max_cal_windows"], seed)
    return cal_windows


def lag1_autocorr_within_trajectory(stream, model, H=12):
    """Autocorrelazione lag-1 dello score (k=H) tra eventi CONSECUTIVI della
    stessa traiettoria in `stream` (gia' raggruppato per traiettoria da
    build_stream — coppie a cavallo di un cambio di traiettoria escluse)."""
    rs, ids = [], []
    for w in stream:
        mu_abs, Sigma = predict_window(model, w)
        truth = w["pred_abs"][:, w["primary_idx"], :]
        r = mahalanobis_score(truth[H - 1], mu_abs[H - 1], Sigma[H - 1])
        rs.append(r)
        ids.append(w["primary_id_global"])
    pairs_a, pairs_b = [], []
    for i in range(1, len(rs)):
        if ids[i] == ids[i - 1]:
            pairs_a.append(rs[i - 1]); pairs_b.append(rs[i])
    if len(pairs_a) < 10:
        return None, len(pairs_a)
    corr = float(np.corrcoef(pairs_a, pairs_b)[0, 1])
    return corr, len(pairs_a)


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
    cfg = yaml.safe_load(open(os.path.join(ROOT, "config.yaml")))
    sfm_cfg = dict(cfg["sfm"])
    sfm_cfg.update(cfg["scenarios"]["open_field"])
    H = cfg["H"]
    scale = cfg["dataset_scale"]
    seed = cfg["seed"]
    t0 = time.time()

    print("modello (riuso, gia' allenato per open_field)...")
    model = SocialSTGCNN(obs_len=OBS_LEN, pred_len=PRED_LEN, hidden_dim=cfg["predictor"]["hidden_dim"])
    model.load_state_dict(torch.load(os.path.join(ROOT, "results/predictor_open_field_sweep.pt")))
    model.eval()

    print(f"D_cal (offline, invariato)...  ({time.time()-t0:.0f}s)")
    cal_windows = build_open_field_cal(cfg, sfm_cfg)
    print(f"  n0 = {len(cal_windows)}  ({time.time()-t0:.0f}s)")

    seed0_test = seed * 1000 + 900000   # STESSO seed del test pool usato in §10.1
    n_runs_test = scale["n_runs_test_pool"]
    n_peds_test = sfm_cfg["n_peds_test_pool"]

    print(f"pool di test grezzo BASELINE (stride={SEQ_LEN}, non sovrapposte)...  ({time.time()-t0:.0f}s)")
    raw_baseline = generate_pool(sfm_cfg, n_runs_test, n_peds_test, seed0=seed0_test,
                                  stride=SEQ_LEN, scenario="open_field")
    print(f"  {len(raw_baseline)} finestre grezze  ({time.time()-t0:.0f}s)")

    print(f"pool di test grezzo OVERLAP (stride=4, sovrapposte, STESSE traiettorie fisiche)...  ({time.time()-t0:.0f}s)")
    raw_overlap = generate_pool(sfm_cfg, n_runs_test, n_peds_test, seed0=seed0_test,
                                 stride=4, scenario="open_field")
    print(f"  {len(raw_overlap)} finestre grezze  ({time.time()-t0:.0f}s)")

    cap = scale["max_test_windows_per_kdep"]
    test_b = subsample(filter_windows_by_kdep(raw_baseline, sfm_cfg["radius"], sfm_cfg["B"], 0), cap, seed)
    test_o = subsample(filter_windows_by_kdep(raw_overlap, sfm_cfg["radius"], sfm_cfg["B"], 0), cap, seed)
    print(f"  baseline: {len(test_b)} eventi (dopo filtro k_dep=0 + tetto {cap})")
    print(f"  overlap:  {len(test_o)} eventi (dopo filtro k_dep=0 + tetto {cap})")

    stream_b, n_traj_b = build_stream(test_b, cfg["test_stream"]["shuffle_seed"])
    stream_o, n_traj_o = build_stream(test_o, cfg["test_stream"]["shuffle_seed"])

    print(f"calibrazione online BASELINE...  ({time.time()-t0:.0f}s)")
    records_b, n0 = run_online(model, cal_windows, stream_b, cfg, cfg["h_variants"][0])
    save_calib(records_b, H, n0, len(stream_b), os.path.join(ROOT, "results/overlap_baseline.npz"))
    summ_b = summarize(records_b)
    print(f"  {summ_b}")

    print(f"calibrazione online OVERLAP...  ({time.time()-t0:.0f}s)")
    records_o, n0 = run_online(model, cal_windows, stream_o, cfg, cfg["h_variants"][0])
    save_calib(records_o, H, n0, len(stream_o), os.path.join(ROOT, "results/overlap_overlap.npz"))
    summ_o = summarize(records_o)
    print(f"  {summ_o}")

    print(f"autocorrelazione lag-1 entro traiettoria (k={H})...  ({time.time()-t0:.0f}s)")
    corr_b, npairs_b = lag1_autocorr_within_trajectory(stream_b, model, H)
    corr_o, npairs_o = lag1_autocorr_within_trajectory(stream_o, model, H)
    print(f"  baseline: corr={corr_b} (n coppie={npairs_b})")
    print(f"  overlap:  corr={corr_o} (n coppie={npairs_o})")

    out = {
        "n0": n0, "k_dep": 0, "scenario": "open_field",
        "baseline": {"stride": SEQ_LEN, "n_traj": n_traj_b, "n_events": len(stream_b),
                     **summ_b, "lag1_autocorr": corr_b, "n_pairs": npairs_b,
                     "n_raw_windows": len(raw_baseline)},
        "overlap": {"stride": 4, "n_traj": n_traj_o, "n_events": len(stream_o),
                    **summ_o, "lag1_autocorr": corr_o, "n_pairs": npairs_o,
                    "n_raw_windows": len(raw_overlap)},
        "elapsed_s": time.time() - t0,
    }
    with open(os.path.join(ROOT, "results/overlap_experiment_open_field.json"), "w") as f:
        json.dump(out, f, indent=2)
    print(f"fatto in {time.time()-t0:.0f}s. Riepilogo in results/overlap_experiment_open_field.json")


if __name__ == "__main__":
    main()
