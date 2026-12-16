"""
TEMPLATE non eseguito in questa sessione: il progetto tupac_mpc/dati ATC
reali non sono presenti in questo snapshot del vault (04_cmd_atc/ qui e'
solo una copia di archivio, senza data_raw/atc_*.txt ne' calibration/,
predictor/, data/ locali — verificato con `find -maxdepth 2`). Struttura
ricalcata 1:1 su 04_cmd_atc/experiment_verify_cmd_atc.py (import,
ATC_SITES, whitelist disgiunta D_cal/test) per essere pronta all'uso non
appena il progetto originale (o i file data_raw/) sara' disponibile: basta
sistemare ROOT/sys.path se la posizione dei moduli e' cambiata nel
frattempo, poi lanciare.

Confronta run_online (KL, esistente) e run_online_betting (nuovo, §13) sullo
STESSO stream ATC (10 siti, stesso protocollo whitelist disgiunta D_cal/test
del file originale).
"""
import os
import sys

ROOT = os.path.abspath(os.path.dirname(__file__))
# NOTA: adattare questi path alla posizione reale dei moduli quando
# disponibili (qui presunta come nell'originale 04_cmd_atc/, da verificare).
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")))
import percorsi  # noqa: E402  (librerie condivise, configurazione, modelli)
sys.path.insert(0, ROOT)  # quantile_tupac_betting.py, online_loop_betting.py

import numpy as np
import pandas as pd
import torch

from windowing import build_windows, OBS_LEN, PRED_LEN, SEQ_LEN
from online_loop import predict_window, run_online          # versione KL esistente
from nonconformity import mahalanobis_score, ellipse_area
from social_stgcnn import SocialSTGCNN
from online_loop_betting import run_online_betting            # nuovo, §13

ATC_SITES = ["atc_20121024", "atc_20121028", "atc_20121031", "atc_20121104",
             "atc_20121107", "atc_20121111", "atc_20121114", "atc_20121118",
             "atc_20121121", "atc_20121125"]
N_PEDS_TEST_PER_SITE = 100
N_PEDS_DCAL_PER_SITE = 60
SEED = 42
H, ALPHA, DELTA = 12, 0.1, 0.1


def load_site_df(site):
    path = os.path.join(percorsi.DATA_RAW, f"{site}.txt")
    df = pd.read_csv(path, sep="\t", header=None, names=["frame", "ped", "x", "y"],
                      dtype={"frame": np.int64, "ped": np.int64, "x": np.float32, "y": np.float32})
    df["frame_idx"] = df["frame"] // 10
    return df


def build_site_data(df, ped_whitelist):
    sub = df[df["ped"].isin(ped_whitelist)]
    peds = {pid: list(zip(g["frame_idx"].tolist(), g["x"].tolist(), g["y"].tolist()))
            for pid, g in sub.groupby("ped", sort=False)}
    frames = {}
    for fi, g in sub.groupby("frame_idx", sort=False):
        frames[int(fi)] = dict(zip(g["ped"].tolist(), zip(g["x"].tolist(), g["y"].tolist())))
    return {"frames": frames, "peds": peds}


def group_by_trajectory(windows_with_site):
    by_traj = {}
    for site, w in windows_with_site:
        pid = w["node_ids"][w["primary_idx"]]
        by_traj.setdefault((site, pid), []).append(w)
    trajs = []
    for wins in by_traj.values():
        wins.sort(key=lambda x: x["start_frame"])
        trajs.append(wins)
    return trajs


def build_stream(trajectories, seed):
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(trajectories))
    stream = []
    for i in order:
        stream.extend(trajectories[i])
    return stream


def main():
    rng = np.random.default_rng(SEED)
    model = SocialSTGCNN(obs_len=OBS_LEN, pred_len=PRED_LEN, hidden_dim=32)
    model.load_state_dict(torch.load(percorsi.PREDICTOR_ATC,
                                      map_location="cpu"))
    model.eval()

    cal_windows, test_windows_by_site = [], []
    for site in ATC_SITES:
        df = load_site_df(site)
        all_peds = df["ped"].unique()
        rng.shuffle(all_peds)
        dcal_peds = all_peds[:N_PEDS_DCAL_PER_SITE]
        test_peds = all_peds[N_PEDS_DCAL_PER_SITE:N_PEDS_DCAL_PER_SITE + N_PEDS_TEST_PER_SITE]
        cal_windows += build_windows(build_site_data(df, dcal_peds), set(dcal_peds), stride=SEQ_LEN)
        test_ws = build_windows(build_site_data(df, test_peds), set(test_peds), stride=SEQ_LEN)
        test_windows_by_site += [(site, w) for w in test_ws]

    trajectories = group_by_trajectory(test_windows_by_site)
    stream = build_stream(trajectories, SEED + 1)

    cfg = {"H": H, "alpha": ALPHA, "delta": DELTA}
    print("== run KL (esistente) ==")
    records_kl, n0 = run_online(model, cal_windows, stream, cfg, h_kind="heavy_tail", bound="kl")
    print("== run BET (nuovo, §13) ==")
    records_bet, _ = run_online_betting(model, cal_windows, stream, cfg,
                                         predict_window, mahalanobis_score, ellipse_area,
                                         warmup_seed=SEED + 2)

    cov_kl = np.mean([r["cov"] for r in records_kl])
    cov_bet = np.mean([r["cov_bet"] for r in records_bet])
    print(f"copertura: KL={cov_kl:.3f}  BET={cov_bet:.3f}  (target 1-delta={1-DELTA})")


if __name__ == "__main__":
    main()
