"""Stessa figura della scena ATC (traiettorie reali, previsione vera della
rete, regioni TUPAC/BET-TUPAC), questa volta su KITTI, usando pero' la
calibrazione gia' verificata via CMD: non la calibrazione nativa KITTI (§3
della nota, vacua a questa scala — H=12 su cosi' pochi dati da KITTI produce
quantili infiniti, §3/§5), ma quella ATC — la stessa su cui e' stata
eseguita la prima vera verifica CMD del progetto (§9: test C/Ville passa) —
applicata zero-shot a KITTI esattamente come nell'esperimento cross-domain
del §6. Il predittore e' lo stesso modello ATC (crossdomain/predictor_atc.pt);
Sigma e' calcolata dal vero forward pass della rete sulla finestra osservata
reale (come mu), i quantili q_tupac(k)/q_bet(k) sono quelli GIA' calibrati
su ATC (figures_updated/atc_series_*.npz), riusati senza ricalibrare — la
stessa logica dello script ATC, correttamente onesta sul fatto che qui la
rete non ha mai visto dati KITTI in training/calibrazione (zero-shot)."""
import os
import sys
import numpy as np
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

PACER_ROOT = os.environ.get("PACER_ROOT") or os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))   # simulation/
OUT = os.path.join(PACER_ROOT, "figures_updated")
CHECKPOINT = os.path.join(PACER_ROOT, "model_checkpoint", "predictor.pt")
KITTI_RAW_DIR = os.environ.get("KITTI_RAW_DIR", "/home/claude/kitti/raw/training/label_02")
OBS_LEN, PRED_LEN = 8, 12
K_SHOW = 4

plt.rcParams.update({
    "axes.labelsize": 16, "axes.titlesize": 14,
    "xtick.labelsize": 13, "ytick.labelsize": 13,
    "legend.fontsize": 11, "font.size": 14,
})

sys.path.insert(0, "/home/claude/kitti2/data")
import load_raw as kr  # noqa: E402

sites = kr.load_all_sites(KITTI_RAW_DIR, frame_step=1)


def has_continuous_8(pos_by_ped, pid, end_fi):
    d = pos_by_ped.get(pid)
    if d is None:
        return False
    return all((end_fi - j) in d for j in range(OBS_LEN))


def displacement_8(pos_by_ped, pid, end_fi):
    d = pos_by_ped[pid]
    p0 = np.array(d[end_fi - (OBS_LEN - 1)]); p1 = np.array(d[end_fi])
    return float(np.linalg.norm(p1 - p0))


MIN_DISPLACEMENT = 0.5   # m sugli 8 frame osservati (dt=0.1s nativo KITTI)
MIN_PAIRWISE_DIST = 2.0   # m
MAX_PAIRWISE_DIST = 14.0  # m

import itertools  # noqa: E402

scored = []
for seq, data in sites.items():
    frames, peds = data["frames"], data["peds"]
    pos_by_ped = {pid: dict((fi, (x, y)) for fi, x, y in s) for pid, s in peds.items()}
    for fi, m in frames.items():
        pids_here = list(m.keys())
        if len(pids_here) < 3:
            continue
        good = []
        for pid in pids_here:
            if has_continuous_8(pos_by_ped, pid, fi):
                disp = displacement_8(pos_by_ped, pid, fi)
                if disp > MIN_DISPLACEMENT:
                    good.append((pid, m[pid], disp))
        if len(good) >= 3:
            for combo in itertools.combinations(good, 3):
                pids3 = [c[0] for c in combo]
                pts3 = np.array([c[1] for c in combo])
                disps3 = [c[2] for c in combo]
                pair_d = [np.linalg.norm(pts3[i] - pts3[j]) for i in range(3) for j in range(i + 1, 3)]
                if min(pair_d) > MIN_PAIRWISE_DIST and max(pair_d) < MAX_PAIRWISE_DIST:
                    scored.append((sum(disps3), seq, fi, pids3))
    if len(scored) >= 600:
        break

assert scored, "nessuna scena KITTI valida trovata"
scored.sort(key=lambda z: -z[0])
_, seq, best, targets = scored[0]
print("chosen sequence:", seq, "frame_idx:", best, "targets:", targets, "score:", scored[0][0])

pos_by_ped = {pid: dict((fi, (x, y)) for fi, x, y in s) for pid, s in sites[seq]["peds"].items()}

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
    Sigma_all = SocialSTGCNN.sigma_matrix(sx, sy, rho).numpy()  # (12,N,2,2): Sigma VERA della rete, non riusata da ATC
mu_abs_all = mu.numpy() + last_pos[None, :, :]

# --- quantili q_tupac(k)/q_bet(k) GIA' calibrati su ATC (CMD-verificati, §9) ---
d1 = np.load(os.path.join(OUT, "atc_series_1_2_3_4_5_6.npz"))
area6 = d1["k6_area_tupac"]
finite6 = np.isfinite(area6)
percentiles = [25, 45, 65][:len(targets)]
idxs = []
for p in percentiles:
    val = np.percentile(area6[finite6], p)
    idx = int(np.argmin(np.abs(area6 - val) + (~finite6) * 1e9))
    idxs.append(idx)
print("idxs regioni calibrate (ATC, per percentile di area):", idxs)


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
    hist_frames = sorted(fi for fi in pos_by_ped[pid] if best - 20 < fi <= best)
    hx = [pos_by_ped[pid][fi][0] for fi in hist_frames]
    hy = [pos_by_ped[pid][fi][1] for fi in hist_frames]
    pos_now = last_pos[i]

    ax.plot(hx, hy, color=c, lw=2.4, zorder=3, solid_capstyle="round")
    ax.scatter(*pos_now, color=c, s=100, zorder=5, marker="o", edgecolor="black", linewidth=0.9)
    track_x += hx + [pos_now[0]]; track_y += hy + [pos_now[1]]

    mus = mu_abs_all[:K_SHOW, i, :]
    for k in range(1, K_SHOW + 1):
        mu_k = mus[k - 1]
        q_tupac_k = float(d1[f"k{k}_q_tupac"][idx])
        q_bet_k = float(d1[f"k{k}_q_bet"][idx])
        Sigma_k = Sigma_all[k - 1, i]   # Sigma VERA predetta dalla rete per questo pedone/orizzonte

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
handles += [Line2D([0], [0], color="black", lw=1.4, ls="--", label="TUPAC (KL) region — ATC-calibrated"),
            Line2D([0], [0], color="black", lw=1.8, ls="-", label="BET-TUPAC region — ATC-calibrated")]

ax.set_xlabel("x [m] (camera-relative)")
ax.set_ylabel("z [m] (camera-relative)")
ax.set_title(f"Real KITTI scene (seq {seq}): network prediction,\nATC-calibrated (CMD-verified) regions, $k=1,\\dots,{K_SHOW}$")
ax.set_aspect("equal", adjustable="box")

x_min, x_max = min(track_x), max(track_x)
y_min, y_max = min(track_y), max(track_y)
pad = 0.15 * max(x_max - x_min, y_max - y_min, 1.0)
cx, cy = (x_min + x_max) / 2, (y_min + y_max) / 2
half = max(x_max - x_min, y_max - y_min) / 2 + pad
ax.set_xlim(cx - half, cx + half)
ax.set_ylim(cy - half, cy + half)
ax.grid(alpha=0.25)
ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, -0.14),
          ncol=2, fontsize=10.5, frameon=False)
fig.tight_layout()
out_path = os.path.join(HERE, "kitti_overlay_tupac_vs_bet_multi.png")
fig.savefig(out_path, dpi=170, bbox_inches="tight")
plt.close(fig)
print("saved", out_path)
