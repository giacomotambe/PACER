"""Due figure derivate dalla stessa scena ATC (3 pedoni, stessa selezione
gia' confermata):
  1. atc_overlay_on_map_bet_only.png — tutti i pedoni, solo BET-TUPAC
     (euclidea + map-aware ibrida), niente TUPAC KL.
  2. atc_overlay_zoom_green.png — solo il pedone verde (pedestrian 3),
     zoommato, area euclidea vs. map-aware con gli stessi colori usati nel
     grafico di confronto delle aree (hybrid_area_compare.png): blu =
     euclideo (attuale), viola = ibrido cap=1.0 (map-aware, adottato)."""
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
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(1, os.path.join(HERE, "..", "..", "model_checkpoint"))
from social_stgcnn import SocialSTGCNN  # noqa: E402

MAP_AWARE_DIR = os.path.join(HERE, "..", "..", "map_aware_experiment")
sys.path.insert(0, MAP_AWARE_DIR)
from compute_geo_scores import is_occupied_world  # noqa: E402

ROOT = os.environ.get("PACER_ROOT") or os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))   # simulation/
OUT = os.path.join(ROOT, "figures_updated")
CHECKPOINT = os.path.join(ROOT, "model_checkpoint", "predictor.pt")
OBS_LEN, PRED_LEN = 8, 12
CAP = 1.0
K_SHOW = 4

plt.rcParams.update({
    "axes.labelsize": 16, "axes.titlesize": 14,
    "xtick.labelsize": 13, "ytick.labelsize": 13,
    "legend.fontsize": 11, "font.size": 14,
})

# --- mappa reale ---
with open(os.path.join(HERE, "localization_grid.yaml")) as f:
    map_meta = yaml.safe_load(f)
map_raw = np.array(Image.open(os.path.join(HERE, map_meta["image"])))
res = map_meta["resolution"]
ox, oy, _ = map_meta["origin"]
h, w = map_raw.shape
map_extent = [ox, ox + w * res, oy, oy + h * res]

occupied = map_raw < 64
from scipy.ndimage import binary_dilation
occupied = binary_dilation(occupied, iterations=1)
map_img = np.full((h, w, 3), 255, dtype=np.uint8)
map_img[occupied] = [60, 65, 75]

# --- stessa scena gia' confermata ---
RAW = os.path.join(ROOT, "data_raw_atc", "atc_20121024.txt")
df = pd.read_csv(RAW, sep="\t", header=None, names=["frame", "ped", "x", "y"],
                  dtype={"frame": np.int64, "ped": np.int64, "x": np.float32, "y": np.float32})
df["frame_idx"] = df["frame"] // 10
df = df.sort_values("frame_idx").reset_index(drop=True)
pos_by_ped = {pid: dict(zip(g["frame_idx"].tolist(), zip(g["x"].tolist(), g["y"].tolist())))
              for pid, g in df.groupby("ped", sort=False)}

best = 3377595232
targets = [9210800, 9210900, 9211600]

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
    mu, sx, sy, rho = SocialSTGCNN.raw_to_gaussian(raw)
    Sigma_all = SocialSTGCNN.sigma_matrix(sx, sy, rho).numpy()
mu_abs_all = mu.numpy() + last_pos[None, :, :]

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

hyb = np.load(os.path.join(MAP_AWARE_DIR, "hybrid_calibration.npz"))
q_hybrid_pool = hyb[f"C{CAP}_bet_q"]


def q_hybrid_at_percentile(k, p):
    col = q_hybrid_pool[:, k - 1]
    col = col[np.isfinite(col)]
    val = np.percentile(col, p)
    return float(col[np.argmin(np.abs(col - val))])


CELL = 0.15


def hybrid_reachable_mask(mu, Sigma, q, cap, margin_factor=1.25, max_cells_side=200, max_half=40.0):
    Sigma_r = Sigma + 1e-9 * np.eye(2)
    Sinv = np.linalg.inv(Sigma_r)
    vals, vecs = np.linalg.eigh(Sigma_r)
    vals = np.clip(vals, 1e-9, None)
    half = min(q * np.sqrt(vals.max()) * margin_factor, max_half)
    n_side = min(max(int(2 * half / CELL), 6), max_cells_side)
    xs = np.linspace(mu[0] - half, mu[0] + half, n_side)
    ys = np.linspace(mu[1] - half, mu[1] + half, n_side)

    free = np.zeros((n_side, n_side), dtype=bool)
    for iy, yv in enumerate(ys):
        for ix, xv in enumerate(xs):
            free[iy, ix] = not is_occupied_world(xv, yv)
    reached = np.zeros((n_side, n_side), dtype=bool)
    if not free.any():
        return xs, ys, reached

    ix0 = int(np.clip(np.searchsorted(xs, mu[0]), 0, n_side - 1))
    iy0 = int(np.clip(np.searchsorted(ys, mu[1]), 0, n_side - 1))
    if not free[iy0, ix0]:
        yy, xx = np.where(free)
        d2 = (yy - iy0) ** 2 + (xx - ix0) ** 2
        j = int(np.argmin(d2))
        iy0, ix0 = int(yy[j]), int(xx[j])

    idx_of = -np.ones((n_side, n_side), dtype=np.int64)
    idx_of[free] = np.arange(int(free.sum()))
    coords = np.array(np.where(free)).T
    M = coords.shape[0]
    rows, cols, data = [], [], []
    neighs = [(-1, 0), (1, 0), (0, -1), (0, 1), (-1, -1), (-1, 1), (1, -1), (1, 1)]
    for m in range(M):
        iy, ix = coords[m]
        p_m = np.array([xs[ix], ys[iy]])
        for dy, dx in neighs:
            jy, jx = iy + dy, ix + dx
            if 0 <= jy < n_side and 0 <= jx < n_side and free[jy, jx]:
                mnb = idx_of[jy, jx]
                p_n = np.array([xs[jx], ys[jy]])
                diff = p_n - p_m
                wgt = float(np.sqrt(max(diff @ Sinv @ diff, 0.0)))
                rows.append(m); cols.append(mnb); data.append(wgt)
    graph = coo_matrix((data, (rows, cols)), shape=(M, M)).tocsr()
    src = idx_of[iy0, ix0]
    d_geo = dijkstra(graph, directed=False, indices=src)

    pts = np.stack([xs[coords[:, 1]], ys[coords[:, 0]]], axis=1)
    diff = pts - mu[None, :]
    d_eu = np.sqrt(np.clip(np.einsum("mi,ij,mj->m", diff, Sinv, diff), 0, None))
    extra = np.maximum(d_geo - d_eu, 0.0)
    d_hybrid = d_eu + np.minimum(extra, cap)

    reach_flat = d_hybrid <= q
    reached[coords[reach_flat, 0], coords[reach_flat, 1]] = True
    return xs, ys, reached


def ellipse_patch(mu_, Sigma, r, **kwargs):
    vals, vecs = np.linalg.eigh(Sigma)
    vals = np.clip(vals, 1e-12, None)
    order = np.argsort(vals)[::-1]
    vals, vecs = vals[order], vecs[:, order]
    width, height = 2 * r * np.sqrt(vals)
    angle = np.degrees(np.arctan2(vecs[1, 0], vecs[0, 0]))
    return patches.Ellipse(xy=mu_, width=width, height=height, angle=angle, **kwargs)


pedestrian_colors = ["#1f77b4", "#d62728", "#2ca02c", "#9467bd"]
# stessi colori della legenda di hybrid_area_compare.png
COL_EU = "#1f77b4"      # euclideo (attuale)
COL_HYBRID = "#9467bd"  # ibrido cap=1.0 (map-aware, adottato)

# ============================================================
# Figura 1 — tutti i pedoni, solo BET-TUPAC (euclidea + map-aware)
# ============================================================
fig, ax = plt.subplots(figsize=(10, 8.5))
ax.imshow(map_img, extent=map_extent, origin="upper")

track_x, track_y = [], []
for i, (pid, idx) in enumerate(zip(targets, idxs)):
    c = pedestrian_colors[i % len(pedestrian_colors)]
    hist = df[(df.ped == pid) & (df.frame_idx <= best) & (df.frame_idx > best - 20)].sort_values("frame_idx")
    pos_now = last_pos[i]

    ax.plot(hist.x, hist.y, color=c, lw=2.6, zorder=3, solid_capstyle="round")
    ax.scatter(*pos_now, color=c, s=100, zorder=5, marker="o", edgecolor="black", linewidth=0.9)
    track_x += hist.x.tolist() + [pos_now[0]]; track_y += hist.y.tolist() + [pos_now[1]]

    mus = mu_abs_all[:K_SHOW, i, :]
    for k in range(1, K_SHOW + 1):
        mu_k = mus[k - 1]
        rec = get_k(k)
        q_bet_k = float(rec[f"k{k}_q_bet"][idx])
        Sigma_eu_k = S_test[idx, k - 1]

        e_bet = ellipse_patch(mu_k, Sigma_eu_k, q_bet_k, facecolor="none",
                               edgecolor=c, lw=1.8, ls="-", alpha=0.85, zorder=4)
        ax.add_patch(e_bet)
        r_pad = q_bet_k * np.sqrt(max(np.linalg.eigvalsh(Sigma_eu_k).max(), 0))
        track_x += [mu_k[0] - r_pad, mu_k[0] + r_pad]
        track_y += [mu_k[1] - r_pad, mu_k[1] + r_pad]

        q_hyb_k = q_hybrid_at_percentile(k, percentiles[i])
        Sigma_k = Sigma_all[k - 1, i]
        xs_g, ys_g, reached = hybrid_reachable_mask(mu_k, Sigma_k, q_hyb_k, CAP)
        Xg, Yg = np.meshgrid(xs_g, ys_g)
        if reached.any():
            ax.contour(Xg, Yg, reached.astype(float), levels=[0.5], colors=[c],
                       linewidths=2.3, linestyles=[(0, (1, 1))], zorder=4, alpha=0.95)

    ax.plot(np.r_[pos_now[0], mus[:, 0]], np.r_[pos_now[1], mus[:, 1]],
             color=c, lw=1.4, ls=":", zorder=2)
    ax.scatter(mus[:, 0], mus[:, 1], color=c, s=14, zorder=4)

handles = [Line2D([0], [0], color=pedestrian_colors[i % 4], lw=2.8, label=f"pedestrian {i+1}")
           for i in range(len(targets))]
handles += [Line2D([0], [0], color="black", lw=1.8, ls="-", label="BET-TUPAC region — euclidean"),
            Line2D([0], [0], color="black", lw=2.3, ls=(0, (1, 1)), label="BET-TUPAC region — map-aware (hybrid, cap=1.0)")]

ax.set_xlabel("x [m]")
ax.set_ylabel("y [m]")
ax.set_title("Real ATC scene on the site map: BET-TUPAC only, euclidean vs. map-aware, $k=1,\\dots,4$")
ax.set_aspect("equal", adjustable="box")

x_min, x_max = min(track_x), max(track_x)
y_min, y_max = min(track_y), max(track_y)
pad = 0.25 * max(x_max - x_min, y_max - y_min, 1.0)
cx, cy = (x_min + x_max) / 2, (y_min + y_max) / 2
half = max(x_max - x_min, y_max - y_min) / 2 + pad
ax.set_xlim(cx - half, cx + half)
ax.set_ylim(cy - half, cy + half)
ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, -0.12),
          ncol=2, fontsize=10.5, frameon=False)
fig.tight_layout()
out1 = os.path.join(HERE, "atc_overlay_on_map_bet_only.png")
fig.savefig(out1, dpi=170, bbox_inches="tight")
plt.close(fig)
print("saved", out1)

# ============================================================
# Figura 2 — solo pedone verde (pedestrian 3), zoom, colori del
# grafico di area (blu=euclideo, viola=ibrido map-aware)
# ============================================================
i_green = 2  # targets[2] -> colore verde nella figura standard (pedestrian 3)
pid = targets[i_green]
idx = idxs[i_green]
pct = percentiles[i_green]
pos_now = last_pos[i_green]
mus = mu_abs_all[:K_SHOW, i_green, :]
hist = df[(df.ped == pid) & (df.frame_idx <= best) & (df.frame_idx > best - 20)].sort_values("frame_idx")

fig, ax = plt.subplots(figsize=(8, 7.5))
ax.imshow(map_img, extent=map_extent, origin="upper")

ax.plot(hist.x, hist.y, color="#444444", lw=2.4, zorder=3, solid_capstyle="round", label="observed trajectory")
ax.scatter(*pos_now, color="#444444", s=110, zorder=5, marker="o", edgecolor="black", linewidth=1.0)
ax.plot(np.r_[pos_now[0], mus[:, 0]], np.r_[pos_now[1], mus[:, 1]], color="#444444", lw=1.4, ls=":", zorder=2)
ax.scatter(mus[:, 0], mus[:, 1], color="#444444", s=18, zorder=4)

track_x = hist.x.tolist() + [pos_now[0]]
track_y = hist.y.tolist() + [pos_now[1]]

for k in range(1, K_SHOW + 1):
    mu_k = mus[k - 1]
    rec = get_k(k)
    q_bet_k = float(rec[f"k{k}_q_bet"][idx])
    Sigma_eu_k = S_test[idx, k - 1]

    e_bet = ellipse_patch(mu_k, Sigma_eu_k, q_bet_k, facecolor=COL_EU, edgecolor=COL_EU,
                           lw=1.8, ls="-", alpha=0.18, zorder=3)
    e_bet_edge = ellipse_patch(mu_k, Sigma_eu_k, q_bet_k, facecolor="none", edgecolor=COL_EU,
                                lw=2.0, ls="-", alpha=0.95, zorder=4)
    ax.add_patch(e_bet)
    ax.add_patch(e_bet_edge)
    r_pad = q_bet_k * np.sqrt(max(np.linalg.eigvalsh(Sigma_eu_k).max(), 0))
    track_x += [mu_k[0] - r_pad, mu_k[0] + r_pad]
    track_y += [mu_k[1] - r_pad, mu_k[1] + r_pad]

    q_hyb_k = q_hybrid_at_percentile(k, pct)
    Sigma_k = Sigma_all[k - 1, i_green]
    xs_g, ys_g, reached = hybrid_reachable_mask(mu_k, Sigma_k, q_hyb_k, CAP)
    Xg, Yg = np.meshgrid(xs_g, ys_g)
    if reached.any():
        ax.contourf(Xg, Yg, reached.astype(float), levels=[0.5, 1.5], colors=[COL_HYBRID], alpha=0.28, zorder=3)
        ax.contour(Xg, Yg, reached.astype(float), levels=[0.5], colors=[COL_HYBRID],
                   linewidths=2.3, linestyles=[(0, (1, 1))], zorder=4, alpha=0.98)

    ax.annotate(f"k={k}", mu_k, textcoords="offset points", xytext=(6, 6),
                fontsize=10, color="#222222", zorder=6)

handles = [
    Line2D([0], [0], color="#444444", lw=2.4, label="observed / predicted trajectory"),
    patches.Patch(facecolor=COL_EU, edgecolor=COL_EU, alpha=0.4, label="BET-TUPAC region — euclidean (current)"),
    patches.Patch(facecolor=COL_HYBRID, edgecolor=COL_HYBRID, alpha=0.4, label="BET-TUPAC region — map-aware (hybrid, cap=1.0)"),
]

ax.set_xlabel("x [m]")
ax.set_ylabel("y [m]")
ax.set_title("Pedestrian 3 (zoom): euclidean vs. map-aware BET-TUPAC region, $k=1,\\dots,4$")
ax.set_aspect("equal", adjustable="box")

x_min, x_max = min(track_x), max(track_x)
y_min, y_max = min(track_y), max(track_y)
pad = 0.2 * max(x_max - x_min, y_max - y_min, 1.0)
cx, cy = (x_min + x_max) / 2, (y_min + y_max) / 2
half = max(x_max - x_min, y_max - y_min) / 2 + pad
ax.set_xlim(cx - half, cx + half)
ax.set_ylim(cy - half, cy + half)
ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, -0.13),
          ncol=1, fontsize=10.5, frameon=False)
fig.tight_layout()
out2 = os.path.join(HERE, "atc_overlay_zoom_green.png")
fig.savefig(out2, dpi=170, bbox_inches="tight")
plt.close(fig)
print("saved", out2)
