"""
Sweep sullo stride di windowing (stesso esperimento fatto per SFM/campo
aperto, §10.3 del report SFM-SFM), qui ripetuto sui dati REALI del dataset
ATC (Brscic et al. 2013), non su ETH/UCY ne' sui 3 giorni mischiati insieme
alla pipeline TUPAC-MPC completa — solo ATC, come richiesto esplicitamente.

Riuso diretto della pipeline TUPAC-MPC esistente (calibration/online_loop.py):
`build_test_stream(..., stride=...)` gia' supporta uno stride arbitrario, non
serve reimplementare il windowing. Il predittore riusato e' quello gia'
allenato (results/predictor.pt, allenato sul pool misto ETH/UCY+ATC) — la
garanzia di calibrazione online non dipende da come il predittore e' stato
allenato, solo dal fatto che D_cal e test qui vengono ENTRAMBI ricostruiti
sulle sole 3 giornate ATC (stessa distribuzione tra loro, §0 spec).

Ottimizzazioni necessarie alla scala ATC (traiettorie molto piu' lunghe
della media ETH/UCY, mediana ~70 frame, code fino a >10000 frame — probabili
tracciati stazionari/errati):
  - D_cal (Split2) e le sue pool ordinate calcolate UNA SOLA VOLTA, riusate
    per tutta la griglia stride (come per il campo aperto, §10.3).
  - Tetto per traiettoria (max_windows_per_traj) per non far esplodere il
    conteggio finestre sulle code di traiettorie anomale a stride piccolo.
  - Tetto per sito sul numero di traiettorie di test usate (max_traj_per_site),
    STESSO insieme di traiettorie per ogni valore di stride (solo il ritaglio
    delle finestre cambia).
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
sys.path.insert(0, os.path.join(ROOT, "data"))
sys.path.insert(0, os.path.join(ROOT, "calibration"))
sys.path.insert(0, os.path.join(ROOT, "predictor"))

from load_raw import load_all_sites                       # noqa: E402
from split import stratified_split                          # noqa: E402
from windowing import build_windows, subsample_windows, SEQ_LEN, OBS_LEN, PRED_LEN  # noqa: E402
from online_loop import predict_window, compute_cal_pools     # noqa: E402
from nonconformity import mahalanobis_score, ellipse_area        # noqa: E402
from quantile_tupac import HFunction, quantile_from_sorted_pool, static_split_conformal_quantile  # noqa: E402
from social_stgcnn import SocialSTGCNN                              # noqa: E402

ATC_SITES = ["atc_20121024", "atc_20121031", "atc_20121114"]


def build_atc_test_stream_labeled(all_sites, test_ids, seed, stride, max_traj_per_site, max_windows_per_traj):
    """Come online_loop.build_test_stream, ma (a) etichetta ogni finestra con
    un traj_key (sito, ped_id) per l'autocorrelazione entro-traiettoria, e
    (b) taglia ogni traiettoria a max_windows_per_traj finestre — necessario
    perche' ATC contiene tracciati anomali molto lunghi (>10000 frame,
    probabili errori di tracking/persone stazionarie) che a stride piccolo
    farebbero esplodere il conteggio di finestre per un singolo pedone."""
    site_rng = np.random.default_rng(seed)
    trajectories = []
    for site, sdata in all_sites.items():
        w = build_windows(sdata, test_ids[site], stride=stride)
        by_ped = {}
        for win in w:
            pid = win["node_ids"][win["primary_idx"]]
            win["_traj_key"] = (site, pid)
            by_ped.setdefault(pid, []).append(win)
        site_trajs = []
        for pid, wins in by_ped.items():
            wins.sort(key=lambda x: x["start_frame"])
            site_trajs.append(wins[:max_windows_per_traj])
        if max_traj_per_site is not None and len(site_trajs) > max_traj_per_site:
            idx = site_rng.choice(len(site_trajs), size=max_traj_per_site, replace=False)
            site_trajs = [site_trajs[i] for i in sorted(idx)]
        trajectories.extend(site_trajs)
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(trajectories))
    stream = []
    for i in order:
        stream.extend(trajectories[i])
    return stream, len(trajectories)


def run_online_cached(pools, n0, model, stream, cfg, h_kind, bound="kl"):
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


def lag1_autocorr_within_trajectory(stream, model, H):
    rs, keys = [], []
    for w in stream:
        mu_abs, Sigma = predict_window(model, w)
        truth = w["pred_abs"][:, w["primary_idx"], :]
        r = mahalanobis_score(truth[H - 1], mu_abs[H - 1], Sigma[H - 1])
        rs.append(r)
        keys.append(w["_traj_key"])
    pa, pb = [], []
    for i in range(1, len(rs)):
        if keys[i] == keys[i - 1]:
            pa.append(rs[i - 1]); pb.append(rs[i])
    if len(pa) < 10:
        return None, len(pa)
    return float(np.corrcoef(pa, pb)[0, 1]), len(pa)


def main():
    cfg = yaml.safe_load(open(os.path.join(ROOT, "config.yaml")))
    H = cfg["H"]
    seed = cfg["seed"]
    h_kind = cfg["h_variants"][0]
    t0 = time.time()

    print(f"carico i 3 siti ATC (no ETH/UCY)...  ({time.time()-t0:.0f}s)")
    all_sites = load_all_sites(os.path.join(ROOT, "data_raw"), ATC_SITES)
    splits = stratified_split(all_sites, cfg["dataset"]["split_fracs"], seed=seed)
    print(f"  fatto  ({time.time()-t0:.0f}s)")

    print("modello (riuso predictor.pt, allenato sul pool misto — vedi nota)...")
    model = SocialSTGCNN(obs_len=OBS_LEN, pred_len=PRED_LEN, hidden_dim=cfg["predictor"]["hidden_dim"])
    model.load_state_dict(torch.load(os.path.join(ROOT, "results/predictor.pt")))
    model.eval()

    print(f"D_cal (offline, solo ATC, invariato per tutta la griglia)...  ({time.time()-t0:.0f}s)")
    cal_stride = cfg["dataset"].get("cal_stride", 20)
    max_cal_per_site = cfg["dataset"].get("max_cal_windows_per_site")
    cal_windows = []
    for site in ATC_SITES:
        w = build_windows(all_sites[site], splits["cal"][site], stride=cal_stride)
        w = subsample_windows(w, max_cal_per_site, seed=seed)
        cal_windows.extend(w)
    n0 = len(cal_windows)
    print(f"  n0 = {n0}  ({time.time()-t0:.0f}s)")
    pools = compute_cal_pools(model, cal_windows, H)
    print(f"  pool D_cal precalcolate  ({time.time()-t0:.0f}s)")

    max_traj_per_site = 15
    max_windows_per_traj = 40
    results = []
    for stride in range(1, SEQ_LEN + 1):
        ts = time.time()
        stream, n_traj = build_atc_test_stream_labeled(
            all_sites, splits["test"], cfg["test_stream"]["shuffle_seed"],
            stride=stride, max_traj_per_site=max_traj_per_site,
            max_windows_per_traj=max_windows_per_traj)

        records = run_online_cached(pools, n0, model, stream, cfg, h_kind)
        summ = summarize(records)
        corr, n_pairs = lag1_autocorr_within_trajectory(stream, model, H)

        row = {"stride": stride, "n_traj": n_traj, "n_events": len(stream),
               **summ, "lag1_autocorr": corr, "n_pairs": n_pairs}
        results.append(row)
        print(f"  stride={stride:2d}: traj={n_traj:4d} events={len(stream):5d} "
              f"cov_tupac={summ['cov_tupac']:.4f} cov_static={summ['cov_static']:.4f} "
              f"area_ratio={summ['area_ratio']:.3f} corr={corr} (n={n_pairs})  "
              f"[{time.time()-ts:.0f}s, tot {time.time()-t0:.0f}s]")

        with open(os.path.join(ROOT, "results/stride_sweep_atc.json"), "w") as f:
            json.dump(results, f, indent=2)

    print(f"fatto in {time.time()-t0:.0f}s totali. Riepilogo in results/stride_sweep_atc.json")


if __name__ == "__main__":
    main()
