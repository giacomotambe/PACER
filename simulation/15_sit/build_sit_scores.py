"""Finestre e score su SiT con il predittore ATC+ETH/UCY (rev. 2026-11-12).

Convenzioni SiT verificate (nota §3m): label_3d gia' nel frame mondo della scena,
ego_trajectory = posa mondo<-LiDAR (allineamento LiDAR/box 80-94% contro 17-61%
delle alternative), quindi posizione del robot = ego[:3, 3]. 10 Hz, 200 frame.

Sottocampionamento a 2.5 Hz (un frame su 4, fase p = 0..3: quattro flussi sulle
stesse persone, tenuti separati), finestre 8 osservati + 12 predetti come ATC.
Vicini = pedoni presenti in tutti gli 8 istanti osservati, i 12 piu' vicini
(stessa politica di generate_dataset / windowing). TUTTE le partenze (stride 1);
la selezione non sovrapposta (stride 20) si fa in analisi.

Output data/sit_scores.npz, una riga per finestra:
  R (n,12) score di Mahalanobis k=1..12, S (n,12,2,2), Mu (n,12,2), Truth (n,12,2)
  scene, phase, pid, start (indice a 2.5 Hz), d_robot [m], v_robot [m/s],
  n_near (altri pedoni della finestra entro 2 m all'ultimo istante osservato),
  v_ped [m/s] (ultimo passo osservato), indoor (bool)
"""
import glob
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
CODE = os.path.abspath(os.path.join(HERE, ".."))
sys.path.insert(0, os.path.join(CODE, "model_checkpoint"))
sys.path.insert(0, os.path.join(CODE, "00_common", "calibration"))
from predict_from_checkpoint import load_model, predict   # noqa: E402
from nonconformity import mahalanobis_score                # noqa: E402

OBS, PRED, SUB, MAXN, R_NEAR = 8, 12, 4, 12, 2.0
INDOOR = ("Hallway", "Corridor", "Cafeteria", "Lobby")


def main():
    model = load_model(os.path.join(CODE, "model_checkpoint", "predictor.pt"))
    out = {k: [] for k in ("R", "S", "Mu", "Truth", "scene", "phase", "pid", "start", "d_robot",
                           "v_robot", "n_near", "v_ped", "indoor")}
    for f in sorted(glob.glob(os.path.join(HERE, "data", "*.npz"))):
        scene = os.path.basename(f)[:-4]
        if scene == "sit_scores":
            continue
        d = np.load(f)
        if len(d["frames"]) == 0:
            continue                      # split di test SiT: label non pubbliche
        ped = d["cls"] == "Pedestrian"
        P = d["pos_local"][:, ped, :2]
        rob = d["ego"][:, :2, 3]
        nw = 0
        for ph in range(SUB):
            Pp, Rp = P[ph::SUB], rob[ph::SUB]
            T = len(Pp)
            pres = ~np.isnan(Pp[..., 0])
            for s in range(0, T - OBS - PRED + 1):
                obs_ok = pres[s:s + OBS].all(0)
                full = obs_ok & pres[s + OBS:s + OBS + PRED].all(0)
                cand = np.where(obs_ok)[0]
                last = Pp[s + OBS - 1]
                for j in np.where(full)[0]:
                    others = [i for i in cand if i != j]
                    others.sort(key=lambda i: np.sum((last[i] - last[j]) ** 2))
                    nodes = [j] + others[:MAXN]
                    obs = Pp[s:s + OBS][:, nodes]
                    mu, Sig = predict(model, obs, 0)
                    truth = Pp[s + OBS:s + OBS + PRED, j]
                    out["R"].append([mahalanobis_score(truth[k], mu[k], Sig[k]) for k in range(PRED)])
                    out["S"].append(Sig); out["Mu"].append(mu); out["Truth"].append(truth)
                    out["scene"].append(scene); out["phase"].append(ph); out["pid"].append(j)
                    out["start"].append(s)
                    out["d_robot"].append(float(np.linalg.norm(last[j] - Rp[s + OBS - 1])))
                    out["v_robot"].append(float(np.linalg.norm(Rp[s + OBS - 1] - Rp[s + OBS - 2]) / 0.4))
                    out["n_near"].append(int(np.sum(np.linalg.norm(obs[-1] - obs[-1, 0], axis=1) < R_NEAR)) - 1)
                    out["v_ped"].append(float(np.linalg.norm(obs[-1, 0] - obs[-2, 0]) / 0.4))
                    out["indoor"].append(scene.startswith(INDOOR))
                    nw += 1
        print(f"{scene}: {ped.sum()} pedoni, {nw} finestre", flush=True)
    np.savez_compressed(os.path.join(HERE, "data", "sit_scores.npz"),
                        **{k: np.array(v) for k, v in out.items()})
    print("totale", len(out["R"]))


if __name__ == "__main__":
    main()
