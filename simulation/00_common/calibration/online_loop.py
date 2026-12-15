"""Ciclo di calibrazione online (§4/§12.5 nota madre, riusato identico dal
progetto tupac_mpc) — qui su finestre generate SFM invece che caricate da
sito. Stessa semantica: PREDICT() in un forward pass, warm start da D_cal,
score schedulati a maturare a t_glob+k nello stream concatenato."""
import os
import sys
import bisect
import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "sfm"))
from generate_dataset import social_adjacency   # noqa: E402

sys.path.insert(0, os.path.dirname(__file__))
from nonconformity import mahalanobis_score, ellipse_area   # noqa: E402
from quantile_tupac import (HFunction, quantile_from_sorted_pool,   # noqa: E402
                              static_split_conformal_quantile)

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "predictor"))
from social_stgcnn import SocialSTGCNN   # noqa: E402
from train import to_velocity              # noqa: E402


def predict_window(model, window):
    obs_abs = window["obs_abs"]
    last_pos = obs_abs[-1]
    X = torch.tensor(to_velocity(obs_abs), dtype=torch.float32)
    A = torch.tensor(social_adjacency(obs_abs), dtype=torch.float32)
    with torch.no_grad():
        raw = model(X, A)
        mu, sx, sy, rho = SocialSTGCNN.raw_to_gaussian(raw)
        Sigma = SocialSTGCNN.sigma_matrix(sx, sy, rho)
    p = window["primary_idx"]
    mu_abs = mu[:, p, :].numpy() + last_pos[p][None, :]
    Sigma_np = Sigma[:, p, :, :].numpy()
    return mu_abs, Sigma_np


def compute_cal_pools(model, cal_windows, H):
    pools = {k: [] for k in range(1, H + 1)}
    for w in cal_windows:
        mu_abs, Sigma = predict_window(model, w)
        truth = w["pred_abs"][:, w["primary_idx"], :]
        for k in range(1, H + 1):
            r = mahalanobis_score(truth[k - 1], mu_abs[k - 1], Sigma[k - 1])
            pools[k].append(r)
    for k in pools:
        pools[k] = sorted(pools[k])
    return pools


def build_stream(windows, seed):
    """Raggruppa le finestre per (run_id, pedone primario) = "incontro
    indipendente" e le mescola/concatena (§2.1 spec TUPAC-MPC, riusato)."""
    by_traj = {}
    for w in windows:
        by_traj.setdefault(w["primary_id_global"], []).append(w)
    trajectories = []
    for pid, wins in by_traj.items():
        wins.sort(key=lambda x: x["start_frame"])
        trajectories.append(wins)
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(trajectories))
    stream = []
    for i in order:
        stream.extend(trajectories[i])
    return stream, len(trajectories)


def run_online(model, cal_windows, stream, cfg, h_kind, bound="kl", H=None):
    H = H or cfg["H"]
    alpha, delta = cfg["alpha"], cfg["delta"]
    alpha_win = alpha / H
    h = HFunction(h_kind, mode=cfg.get("h_peaked_mode", 150))

    pools = compute_cal_pools(model, cal_windows, H)
    n0 = len(cal_windows)
    s = {k: n0 for k in range(1, H + 1)}
    q_static = {k: static_split_conformal_quantile(np.array(pools[k]), alpha_win)
                for k in range(1, H + 1)}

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
            q_tupac = quantile_from_sorted_pool(np.array(pool_k), s[k], alpha_win,
                                                 delta, h, t0=0, bound=bound)
            q_tuc = quantile_from_sorted_pool(np.array(pool_k), s[k], alpha_win,
                                               delta, h, t0=0, bound="hoeffding")
            records.append({
                "k": k, "t": t_mat, "r": r,
                "q_tupac": q_tupac, "cov_tupac": bool(r <= q_tupac),
                "q_tuc": q_tuc, "cov_tuc": bool(r <= q_tuc),
                "q_static": q_static[k], "cov_static": bool(r <= q_static[k]),
                "area_tupac": ellipse_area(Sigma_k, q_tupac),
                "area_static": ellipse_area(Sigma_k, q_static[k]),
            })
    return records, n0
