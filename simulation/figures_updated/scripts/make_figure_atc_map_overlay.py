"""Stessa scena di atc_overlay_tupac_vs_bet_multi.png (3 pedoni reali ATC,
previsione vera della rete, regioni TUPAC/BET-TUPAC gia' calibrate), questa
volta sovrapposta alla mappa reale del sito (ATC-map.zip: occupancy grid
ROS standard, localization_grid.pgm + .yaml, risoluzione 0.05 m/pixel,
origine [-60,-40])."""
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
from PIL import Image
import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(1, os.path.join(HERE, "..", "..", "model_checkpoint"))
from social_stgcnn import SocialSTGCNN  # noqa: E402

ROOT = os.environ.get("PACER_ROOT") or os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))   # simulation/
OUT = os.path.join(ROOT, "figures_updated")
CHECKPOINT = os.path.join(ROOT, "model_checkpoint", "predictor.pt")
OBS_LEN, PRED_LEN = 8, 12

plt.rcParams.update({
    "axes.labelsize": 16, "axes.titlesize": 14,
    "xtick.labelsize": 13, "ytick.labelsize": 13,
    "legend.fontsize": 11, "font.size": 14,
})

# --- mappa reale (occupancy grid) ---
# Il pgm originale e' quasi tutto "sconosciuto" (valore 127, 98.5% dei pixel)
# con solo pochi pixel "occupato" (valore 0, muri/ostacoli, 1.4%) — un grigio
# piatto con puntini neri, poco leggibile. Ridisegnata come un vero
# floorplan: sfondo bianco (invece del grigio "sconosciuto"), ostacoli in
# un grigio ardesia scuro con lieve dilatazione (altrimenti i muri, spessi
# 1 pixel a 0.05 m/pixel, risultano quasi invisibili quando l'immagine viene
# ridotta per la figura).
with open(os.path.join(HERE, "localization_grid.yaml")) as f:
    map_meta = yaml.safe_load(f)
map_raw = np.array(Image.open(os.path.join(HERE, map_meta["image"])))
res = map_meta["resolution"]
ox, oy, _ = map_meta["origin"]
h, w = map_raw.shape
map_extent = [ox, ox + w * res, oy, oy + h * res]

occupied = map_raw < 64  # soglia occupied_thresh del .yaml (0.65 -> v<~89), qui piu' stretta sul nero puro
try:
    from scipy.ndimage import binary_dilation
    occupied = binary_dilation(occupied, iterations=1)
except ImportError:
    pass
map_img = np.full((h, w, 3), 255, dtype=np.uint8)       # sfondo bianco (prima: grigio "sconosciuto")
map_img[occupied] = [60, 65, 75]                           # muri/ostacoli: grigio ardesia scuro

# --- dati pedoni (stessa selezione di make_figure_overlay_multi.py) ---
RAW = os.path.join(ROOT, "data_raw_atc", "atc_20121024.txt")
df = pd.read_csv(RAW, sep="\t", header=None, names=["frame", "ped", "x", "y"],
                  dtype={"frame": np.int64, "ped": np.int64, "x": np.float32, "y": np.float32})
df["frame_idx"] = df["frame"] // 10
df = df.sort_values("frame_idx").reset_index(drop=True)

pos_by_ped = {pid: dict(zip(g["frame_idx"].tolist(), zip(g["x"].tolist(), g["y"].tolist())))
              for pid, g in df.groupby("ped", sort=False)}


def has_continuous_8(pid, end_fi):
    d = pos_by_ped.get(pid)
    if d is None:
        return False
    return all((end_fi - j) in d for j in range(OBS_LEN))


def displacement_8(pid, end_fi):
    d = pos_by_ped[pid]
    p0 = np.array(d[end_fi - (OBS_LEN - 1)]); p1 = np.array(d[end_fi])
    return float(np.linalg.norm(p1 - p0))


MIN_DISPLACEMENT = 0.8
MIN_PAIRWISE_DIST = 6.0  # m: pedoni ancora piu' distanziati della versione precedente (era 3.0)
MAX_PAIRWISE_DIST = 14.0  # m: restano comunque un gruppo "nella stessa scena" visibile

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
    if len(scored) >= 300:
        break

assert scored, "nessuna scena valida trovata"
scored.sort(key=lambda z: -z[0])
_, best, targets = scored[0]
print("chosen frame_idx:", best, "targets:", targets)

N = len(targets)
obs_abs = np.zeros((OBS_LEN, N, 2))
for ni, pid in enumerate(targets):
    d = pos_by_ped[pid]
    for ti in range(OBS_LEN):
        obs_abs[ti, ni] = d[best - (OBS_LEN - 1) + ti]
last_pos = obs_abs[-1]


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
mu_abs_all = mu.numpy() + last_pos[None, :, :]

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


def ellipse_patch(mu_, Sigma, r, **kwargs):
    vals, vecs = np.linalg.eigh(Sigma)
    vals = np.clip(vals, 1e-12, None)
    order = np.argsort(vals)[::-1]
    vals, vecs = vals[order], vecs[:, order]
    width, height = 2 * r * np.sqrt(vals)
    angle = np.degrees(np.arctan2(vecs[1, 0], vecs[0, 0]))
    return patches.Ellipse(xy=mu_, width=width, height=height, angle=angle, **kwargs)


colors = ["#1f77b4", "#d62728", "#2ca02c", "#9467bd"]  # ben leggibili sul nuovo sfondo bianco

fig, ax = plt.subplots(figsize=(10, 8.5))
ax.imshow(map_img, extent=map_extent, origin="upper")

track_x, track_y = [], []
for i, (pid, idx) in enumerate(zip(targets, idxs)):
    c = colors[i % len(colors)]
    hist = df[(df.ped == pid) & (df.frame_idx <= best) & (df.frame_idx > best - 20)].sort_values("frame_idx")
    pos_now = last_pos[i]

    ax.plot(hist.x, hist.y, color=c, lw=2.6, zorder=3, solid_capstyle="round")
    ax.scatter(*pos_now, color=c, s=100, zorder=5, marker="o", edgecolor="black", linewidth=0.9)
    track_x += hist.x.tolist() + [pos_now[0]]; track_y += hist.y.tolist() + [pos_now[1]]

    K_SHOW = 4
    mus = mu_abs_all[:K_SHOW, i, :]
    for k in range(1, K_SHOW + 1):
        mu_k = mus[k - 1]
        rec = get_k(k)
        q_tupac_k = float(rec[f"k{k}_q_tupac"][idx])
        q_bet_k = float(rec[f"k{k}_q_bet"][idx])
        Sigma_k = S_test[idx, k - 1]

        e_tupac = ellipse_patch(mu_k, Sigma_k, q_tupac_k, facecolor="none",
                                 edgecolor=c, lw=1.2, ls="--", alpha=0.55, zorder=4)
        e_bet = ellipse_patch(mu_k, Sigma_k, q_bet_k, facecolor="none",
                               edgecolor=c, lw=1.7, ls="-", alpha=0.9, zorder=4)
        ax.add_patch(e_tupac)
        ax.add_patch(e_bet)
        r_pad = q_tupac_k * np.sqrt(max(np.linalg.eigvalsh(Sigma_k).max(), 0))
        track_x += [mu_k[0] - r_pad, mu_k[0] + r_pad]
        track_y += [mu_k[1] - r_pad, mu_k[1] + r_pad]

    ax.plot(np.r_[pos_now[0], mus[:, 0]], np.r_[pos_now[1], mus[:, 1]],
             color=c, lw=1.4, ls=":", zorder=2)
    ax.scatter(mus[:, 0], mus[:, 1], color=c, s=14, zorder=4)

handles = [Line2D([0], [0], color=colors[i % 4], lw=2.8, label=f"pedestrian {i+1}")
           for i in range(len(targets))]
handles += [Line2D([0], [0], color="black", lw=1.4, ls="--", label="TUPAC (KL) region"),
            Line2D([0], [0], color="black", lw=1.8, ls="-", label="BET-TUPAC region")]

ax.set_xlabel("x [m]")
ax.set_ylabel("y [m]")
ax.set_title("Real ATC scene on the site map: TUPAC vs. BET-TUPAC regions, $k=1,\\dots,4$")
ax.set_aspect("equal", adjustable="box")

x_min, x_max = min(track_x), max(track_x)
y_min, y_max = min(track_y), max(track_y)
pad = 0.25 * max(x_max - x_min, y_max - y_min, 1.0)  # piu' contesto di mappa attorno alla scena
cx, cy = (x_min + x_max) / 2, (y_min + y_max) / 2
half = max(x_max - x_min, y_max - y_min) / 2 + pad
ax.set_xlim(cx - half, cx + half)
ax.set_ylim(cy - half, cy + half)
ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, -0.12),
          ncol=3, fontsize=11, frameon=False)
fig.tight_layout()
out_path = os.path.join(HERE, "atc_overlay_on_map.png")
fig.savefig(out_path, dpi=170, bbox_inches="tight")
plt.close(fig)
print("saved", out_path)
