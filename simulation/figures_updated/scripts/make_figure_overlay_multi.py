"""Rigenerazione di atc_overlay_tupac_vs_bet_multi.png: unica differenza
rispetto allo script originale (figures_updated/scripts/make_figure_overlay_multi.py)
e' la curva centrale mu_k. Prima era un'estrapolazione a velocita' costante
(retta, fit lineare sugli ultimi passi osservati). Ora e' la vera previsione
non lineare della rete Social-STGCNN allenata (results/predictor.pt),
ottenuta con un UNICO forward pass sulla finestra osservata (8 frame) dei
2-3 pedoni vicini scelti nella scena reale — cosi' l'adiacenza sociale tra
di loro entra davvero nella previsione di ciascuno, non solo nella forma
delle ellissi.

Sigma e i quantili q_tupac(k)/q_bet(k) NON sono ricalcolati: restano quelli
gia' calibrati, letti da figures_updated/atc_series_*.npz e
data_raw_atc/scores.npz, esattamente come nello script originale (stesso
indice di finestra di test scelto per percentile di area, §vedi commento
sotto) — solo il centro mu dell'ellisse cambia."""
import os
import sys
import numpy as np
import pandas as pd
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.lines import Line2D

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(1, os.path.join(HERE, "..", "..", "model_checkpoint"))
from social_stgcnn import SocialSTGCNN  # noqa: E402

ROOT = os.environ.get("PACER_ROOT") or os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))   # simulation/
OUT = os.path.join(ROOT, "figures_updated")
CHECKPOINT = os.path.join(ROOT, "model_checkpoint", "predictor.pt")
if not os.path.exists(CHECKPOINT):
    CHECKPOINT = os.path.join(HERE, "predictor.pt")  # fallback locale (stesso file)

OBS_LEN, PRED_LEN = 8, 12

plt.rcParams.update({
    "axes.labelsize": 16, "axes.titlesize": 15,
    "xtick.labelsize": 13, "ytick.labelsize": 13,
    "legend.fontsize": 11, "font.size": 14,
})

RAW = os.path.join(ROOT, "data_raw_atc", "atc_20121024.txt")
df = pd.read_csv(RAW, sep="\t", header=None, names=["frame", "ped", "x", "y"],
                  dtype={"frame": np.int64, "ped": np.int64, "x": np.float32, "y": np.float32})
df["frame_idx"] = df["frame"] // 10
df = df.sort_values("frame_idx").reset_index(drop=True)

# ped -> frame_idx -> (x,y), per lookup rapido e controllo di continuita'
pos_by_ped = {pid: dict(zip(g["frame_idx"].tolist(), zip(g["x"].tolist(), g["y"].tolist())))
              for pid, g in df.groupby("ped", sort=False)}


def has_continuous_8(pid, end_fi):
    """Richiede le 8 posizioni a frame_idx = end_fi-7..end_fi tutte presenti
    (stesso requisito di 05_windowing/data/windowing.py::build_windows per
    poter costruire una finestra osservata valida per la rete)."""
    d = pos_by_ped.get(pid)
    if d is None:
        return False
    return all((end_fi - j) in d for j in range(OBS_LEN))


def displacement_8(pid, end_fi):
    d = pos_by_ped[pid]
    p0 = np.array(d[end_fi - (OBS_LEN - 1)]); p1 = np.array(d[end_fi])
    return float(np.linalg.norm(p1 - p0))


MIN_DISPLACEMENT = 0.8  # m sugli 8 frame osservati: scarta pedoni quasi fermi
MIN_PAIRWISE_DIST = 3.0  # m: scarta pedoni troppo vicini/sovrapposti nella scena
                           # (prima versione: convergevano quasi nello stesso punto,
                           # poco leggibile — qui si richiede che restino separati)
MAX_PAIRWISE_DIST = 7.0  # m: ma restino comunque un gruppo "vicino" (stessa scena)

counts = df.groupby("frame_idx")["ped"].nunique()
candidates = counts[(counts >= 3) & (counts <= 8)].index.to_numpy().copy()
rng = np.random.default_rng(7)
rng.shuffle(candidates)

import itertools  # noqa: E402

scored = []
for fi in candidates[:30000]:
    sub = df[df.frame_idx == fi]
    peds = sub.ped.to_numpy()
    pts = sub[["x", "y"]].to_numpy()
    good = []
    for pid, pt in zip(peds, pts):
        if has_continuous_8(pid, fi):
            disp = displacement_8(pid, fi)
            if disp > MIN_DISPLACEMENT:
                good.append((pid, pt, disp))
    if len(good) >= 3:
        for combo in itertools.combinations(good, 3):
            pids3 = [c[0] for c in combo]
            pts3 = np.array([c[1] for c in combo])
            disps3 = [c[2] for c in combo]
            pair_d = [np.linalg.norm(pts3[i] - pts3[j]) for i in range(3) for j in range(i + 1, 3)]
            if min(pair_d) > MIN_PAIRWISE_DIST and max(pair_d) < MAX_PAIRWISE_DIST:
                scored.append((sum(disps3), fi, pids3))
    if len(scored) >= 300:  # campione sufficiente di scene valide, poi si sceglie la migliore
        break

assert scored, "nessuna scena con 2-3 pedoni in movimento e storico continuo trovata"
scored.sort(key=lambda z: -z[0])
_, best, targets = scored[0]
print("chosen frame_idx:", best, "targets:", targets, "displacement score:", scored[0][0])

# --- finestra osservata reale per i pedoni scelti (esattamente come
# windowing.py::build_windows costruirebbe obs_abs per questi nodi) ---
N = len(targets)
obs_abs = np.zeros((OBS_LEN, N, 2))
for ni, pid in enumerate(targets):
    d = pos_by_ped[pid]
    for ti in range(OBS_LEN):
        obs_abs[ti, ni] = d[best - (OBS_LEN - 1) + ti]
last_pos = obs_abs[-1]  # (N,2), posizione "ora" di ciascun pedone

# --- vera previsione della rete: un solo forward pass su tutti i nodi
# della scena, cosi' l'adiacenza sociale (inverso-distanza) tra i pedoni
# vicini entra nella previsione di ciascuno (§1 spec) ---
sys.path.insert(0, HERE)


def to_velocity(obs_abs_):
    v = np.zeros_like(obs_abs_)
    v[1:] = obs_abs_[1:] - obs_abs_[:-1]
    v[0] = v[1] if len(v) > 1 else 0
    return v


def social_adjacency(obs_abs_, eps=1e-3):
    T, N_, _ = obs_abs_.shape
    A = np.zeros((T, N_, N_))
    for t in range(T):
        diff = obs_abs_[t, :, None, :] - obs_abs_[t, None, :, :]
        dist = np.sqrt((diff ** 2).sum(-1)) + eps
        inv = 1.0 / dist
        np.fill_diagonal(inv, 0.0)
        row_sum = inv.sum(axis=1, keepdims=True)
        row_sum[row_sum == 0] = 1.0
        A[t] = inv / row_sum
        np.fill_diagonal(A[t], 1.0)
    return A


model = SocialSTGCNN(obs_len=OBS_LEN, pred_len=PRED_LEN, hidden_dim=32)
model.load_state_dict(torch.load(CHECKPOINT, map_location="cpu"))
model.eval()

X = torch.tensor(to_velocity(obs_abs), dtype=torch.float32)
A = torch.tensor(social_adjacency(obs_abs), dtype=torch.float32)
with torch.no_grad():
    raw = model(X, A)
    mu, _, _, _ = SocialSTGCNN.raw_to_gaussian(raw)
mu_abs_all = mu.numpy() + last_pos[None, :, :]   # (PRED_LEN, N, 2): vera curva non lineare per nodo

# --- regioni: Sigma e quantili GIA' calibrati, non ricalcolati (come nello
# script originale) — stesso schema di selezione per percentile di area ---
H = 12
d1 = np.load(os.path.join(OUT, "atc_series_1_2_3_4_5_6.npz"))
d2 = np.load(os.path.join(OUT, "atc_series_7_8_9_10_11_12.npz"))


def get_k(k):
    return d1 if k <= 6 else d2


scores = np.load(os.path.join(ROOT, "data_raw_atc", "scores.npz"))
S_test = scores["S_test"]

area6 = get_k(6)["k6_area_tupac"]
finite6 = np.isfinite(area6)
percentiles = [25, 45, 65][:len(targets)]
idxs = []
for p in percentiles:
    val = np.percentile(area6[finite6], p)
    idx = int(np.argmin(np.abs(area6 - val) + (~finite6) * 1e9))
    idxs.append(idx)
print("chosen idxs (regioni calibrate, per percentile di area):", idxs)


def ellipse_patch(mu_, Sigma, r, **kwargs):
    vals, vecs = np.linalg.eigh(Sigma)
    vals = np.clip(vals, 1e-12, None)
    order = np.argsort(vals)[::-1]
    vals, vecs = vals[order], vecs[:, order]
    width, height = 2 * r * np.sqrt(vals)
    angle = np.degrees(np.arctan2(vecs[1, 0], vecs[0, 0]))
    return patches.Ellipse(xy=mu_, width=width, height=height, angle=angle, **kwargs)


colors = ["#1f77b4", "#d62728", "#2ca02c", "#9467bd"]

fig, ax = plt.subplots(figsize=(8.5, 7.8))
track_x, track_y = [], []

for i, (pid, idx) in enumerate(zip(targets, idxs)):
    c = colors[i % len(colors)]
    hist = df[(df.ped == pid) & (df.frame_idx <= best) & (df.frame_idx > best - 20)].sort_values("frame_idx")
    pos_now = last_pos[i]

    ax.plot(hist.x, hist.y, color=c, lw=2.2, zorder=3)
    ax.scatter(*pos_now, color=c, s=90, zorder=5, marker="o", edgecolor="black", linewidth=0.8)
    track_x += hist.x.tolist(); track_y += hist.y.tolist()

    mus = mu_abs_all[:6, i, :]   # (6,2): vera curva predetta dalla rete per k=1..6, NON una retta
    for k in range(1, 7):
        mu_k = mus[k - 1]
        rec = get_k(k)
        q_tupac_k = float(rec[f"k{k}_q_tupac"][idx])
        q_bet_k = float(rec[f"k{k}_q_bet"][idx])
        Sigma_k = S_test[idx, k - 1]

        e_tupac = ellipse_patch(mu_k, Sigma_k, q_tupac_k, facecolor="none",
                                 edgecolor=c, lw=1.1, ls="--", alpha=0.45, zorder=4)
        e_bet = ellipse_patch(mu_k, Sigma_k, q_bet_k, facecolor="none",
                               edgecolor=c, lw=1.5, ls="-", alpha=0.8, zorder=4)
        ax.add_patch(e_tupac)
        ax.add_patch(e_bet)
        # includi l'estensione dell'ellisse piu' larga (TUPAC) nel calcolo dei limiti assi
        r_pad = q_tupac_k * np.sqrt(max(np.linalg.eigvalsh(Sigma_k).max(), 0))
        track_x += [mu_k[0] - r_pad, mu_k[0] + r_pad]
        track_y += [mu_k[1] - r_pad, mu_k[1] + r_pad]

    ax.plot(np.r_[pos_now[0], mus[:, 0]], np.r_[pos_now[1], mus[:, 1]],
             color=c, lw=1.3, ls=":", zorder=2)
    ax.scatter(mus[:, 0], mus[:, 1], color=c, s=12, zorder=4)
    track_x += [pos_now[0]]; track_y += [pos_now[1]]

handles = [Line2D([0], [0], color=colors[i % 4], lw=2.5, label=f"pedestrian {i+1}")
           for i in range(len(targets))]
handles += [Line2D([0], [0], color="black", lw=1.4, ls="--", label="TUPAC (KL) region"),
            Line2D([0], [0], color="black", lw=1.8, ls="-", label="BET-TUPAC region")]

ax.set_xlabel("x [m]")
ax.set_ylabel("y [m]")
ax.set_title("Real ATC scene: network prediction, TUPAC vs. BET-TUPAC regions, $k=1,\\dots,6$")
ax.set_aspect("equal", adjustable="box")

x_min, x_max = min(track_x), max(track_x)
y_min, y_max = min(track_y), max(track_y)
pad = 0.08 * max(x_max - x_min, y_max - y_min, 1.0)
cx, cy = (x_min + x_max) / 2, (y_min + y_max) / 2
half = max(x_max - x_min, y_max - y_min) / 2 + pad
ax.set_xlim(cx - half, cx + half)
ax.set_ylim(cy - half, cy + half)
ax.grid(alpha=0.25)
ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, -0.12),
          ncol=3, fontsize=11, frameon=False)
fig.tight_layout()
out_path = os.path.join(OUT, "atc_overlay_tupac_vs_bet_multi.png")
fig.savefig(out_path, dpi=170, bbox_inches="tight")
plt.close(fig)
print("saved", out_path)
