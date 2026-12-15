"""Carica il checkpoint allenato di Social-STGCNN (predictor.pt, stesso file
usato per generare data_raw_atc/scores.npz — allenamento: 8 epoche, Adam
lr=0.005, hidden_dim=32, ATC+ETH/UCY, cfr. tupac_mpc/config.yaml e
risultati/train_log.json) e genera predizioni (mu, Sigma per k=1..12) a
partire da traiettorie osservate grezze. Preprocessing incluso:
to_velocity (differenze finite) e social_adjacency (adiacenza = inverso
della distanza, normalizzata per riga), identici a 05_windowing/data/
windowing.py e 00_common/predictor/train.py — nessuna dipendenza esterna
al progetto, solo numpy/torch.

Uso come libreria:
    from predict_from_checkpoint import load_model, predict

    model = load_model("predictor.pt")
    # obs_abs: (8, N, 2) posizioni assolute osservate (metri) degli N nodi
    #          della finestra (pedone primario + vicini sociali presenti
    #          in tutti gli 8 frame osservati); primary_idx: indice del
    #          pedone primario in obs_abs
    mu_abs, Sigma = predict(model, obs_abs, primary_idx)
    # mu_abs: (12,2) traiettoria media predetta (posizioni assolute, k=1..12)
    # Sigma:  (12,2,2) covarianza predetta per ciascun k

Eseguito direttamente (python predict_from_checkpoint.py), mostra una demo
sintetica (due pedoni che si incrociano) cosi' da essere eseguibile anche
senza i dati grezzi ATC.
"""
import os
import numpy as np
import torch

from social_stgcnn import SocialSTGCNN

OBS_LEN, PRED_LEN, HIDDEN_DIM = 8, 12, 32
HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_CHECKPOINT = os.path.join(HERE, "predictor.pt")


def load_model(checkpoint_path=DEFAULT_CHECKPOINT, obs_len=OBS_LEN, pred_len=PRED_LEN,
               hidden_dim=HIDDEN_DIM, device="cpu"):
    model = SocialSTGCNN(obs_len=obs_len, pred_len=pred_len, hidden_dim=hidden_dim)
    model.load_state_dict(torch.load(checkpoint_path, map_location=device))
    model.eval()
    return model


def to_velocity(obs_abs):
    """(T,N,2) posizioni assolute -> (T,N,2) velocita' (differenze finite
    per istante della finestra; v_0 duplica v_1, come nel training)."""
    v = np.zeros_like(obs_abs)
    v[1:] = obs_abs[1:] - obs_abs[:-1]
    v[0] = v[1] if len(v) > 1 else 0
    return v


def social_adjacency(obs_abs, eps=1e-3):
    """(T,N,2) -> (T,N,N): adiacenza sociale = inverso della distanza tra
    pedoni ad ogni istante osservato, normalizzata per riga (self-loop=1)."""
    T, N, _ = obs_abs.shape
    A = np.zeros((T, N, N))
    for t in range(T):
        diff = obs_abs[t, :, None, :] - obs_abs[t, None, :, :]
        dist = np.sqrt((diff ** 2).sum(-1)) + eps
        inv = 1.0 / dist
        np.fill_diagonal(inv, 0.0)
        row_sum = inv.sum(axis=1, keepdims=True)
        row_sum[row_sum == 0] = 1.0
        A[t] = inv / row_sum
        np.fill_diagonal(A[t], 1.0)
    return A


@torch.no_grad()
def predict_all_nodes(model, obs_abs):
    """obs_abs: (8,N,2) -> mu_abs_all (12,N,2), Sigma_all (12,N,2,2) per
    TUTTI i nodi della finestra in un solo forward pass (cosi' l'adiacenza
    sociale tra i nodi entra nella previsione di ciascuno)."""
    last_pos = obs_abs[-1]
    X = torch.tensor(to_velocity(obs_abs), dtype=torch.float32)
    A = torch.tensor(social_adjacency(obs_abs), dtype=torch.float32)
    raw = model(X, A)
    mu, sx, sy, rho = SocialSTGCNN.raw_to_gaussian(raw)
    Sigma = SocialSTGCNN.sigma_matrix(sx, sy, rho)
    mu_abs_all = mu.numpy() + last_pos[None, :, :]
    return mu_abs_all, Sigma.numpy()


def predict(model, obs_abs, primary_idx):
    """Come predict_all_nodes, ma ritorna solo il nodo primary_idx:
    mu_abs (12,2), Sigma (12,2,2) — l'interfaccia PREDICT(Y_{<=t},k) della
    spec (§1), gia' valutata per k=1..12 in un unico forward."""
    mu_abs_all, Sigma_all = predict_all_nodes(model, obs_abs)
    return mu_abs_all[:, primary_idx, :], Sigma_all[:, primary_idx, :, :]


if __name__ == "__main__":
    # Demo sintetica (nessun dato grezzo richiesto): due pedoni che
    # camminano vicini, 8 istanti osservati a 2.5Hz-equivalente.
    rng = np.random.default_rng(0)
    t = np.arange(OBS_LEN)[:, None]
    ped_a = np.c_[0.4 * t, 0.0 * t] + rng.normal(0, 0.02, (OBS_LEN, 2))
    ped_b = np.c_[0.3 * t, 0.5 - 0.05 * t] + rng.normal(0, 0.02, (OBS_LEN, 2))
    obs_abs = np.stack([ped_a, ped_b], axis=1)  # (8,2,2)

    model = load_model()
    mu_abs, Sigma = predict(model, obs_abs, primary_idx=0)
    print("Previsione pedone primario (nodo 0), k=1..12:")
    for k in range(PRED_LEN):
        print(f"  k={k+1:2d}  mu=({mu_abs[k,0]:+.3f},{mu_abs[k,1]:+.3f})  "
              f"Sigma=[[{Sigma[k,0,0]:.4f},{Sigma[k,0,1]:.4f}],[{Sigma[k,1,0]:.4f},{Sigma[k,1,1]:.4f}]]")
