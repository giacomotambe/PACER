import os, math
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))   # simulation/
OUT = os.path.join(ROOT, "figures_updated")

plt.rcParams.update({
    "axes.labelsize": 16, "axes.titlesize": 16,
    "xtick.labelsize": 13, "ytick.labelsize": 13,
    "legend.fontsize": 13, "font.size": 14,
})

RAW = os.path.join(ROOT, "data_raw_atc", "atc_20121024.txt")
df = pd.read_csv(RAW, sep="\t", header=None, names=["frame", "ped", "x", "y"],
                  dtype={"frame": np.int64, "ped": np.int64, "x": np.float32, "y": np.float32})
df["frame_idx"] = df["frame"] // 10
df = df.sort_values("frame_idx").reset_index(drop=True)

counts = df.groupby("frame_idx")["ped"].nunique()
candidates = counts[(counts >= 3) & (counts <= 8)].index.to_numpy()
rng = np.random.default_rng(11)
rng.shuffle(candidates)

best = None
for fi in candidates[:8000]:
    sub = df[df.frame_idx == fi]
    peds = sub.ped.to_numpy()
    pts = sub[["x", "y"]].to_numpy()
    if len(pts) < 3:
        continue
    d = np.sqrt(((pts[:, None, :] - pts[None, :, :]) ** 2).sum(-1))
    np.fill_diagonal(d, np.inf)
    i, j = np.unravel_index(np.argmin(d), d.shape)
    min_d = d[i, j]
    if 1.0 < min_d < 3.5:
        pid_a, pid_b = peds[i], peds[j]
        for pid_t, pid_other in [(pid_a, pid_b), (pid_b, pid_a)]:
            h = df[(df.ped == pid_t) & (df.frame_idx <= fi) & (df.frame_idx > fi - 20)]
            if len(h) >= 12:
                best = fi
                target = pid_t
                break
        if best is not None:
            break
print("chosen frame_idx:", best)

snap = df[df.frame_idx == best]
peds_here = snap.ped.unique()
hist = df[(df.ped == target) & (df.frame_idx <= best) & (df.frame_idx > best - 20)].sort_values("frame_idx")
print("target ped", target, "history points", len(hist), "n peds in scene", len(peds_here))

pos_now = hist.iloc[-1][["x", "y"]].to_numpy(dtype=float)
tail = hist.iloc[-6:] if len(hist) >= 6 else hist
fi_tail = tail["frame_idx"].to_numpy(dtype=float)
fi_tail = fi_tail - fi_tail[0]
vx = np.polyfit(fi_tail, tail["x"].to_numpy(dtype=float), 1)[0] if len(tail) > 1 else 0.0
vy = np.polyfit(fi_tail, tail["y"].to_numpy(dtype=float), 1)[0] if len(tail) > 1 else 0.0
velocity = np.array([vx, vy])
k_show = 6
mu = pos_now + velocity * k_show
print("pos_now", pos_now, "mu", mu)

d1 = np.load(os.path.join(OUT, "atc_series_1_2_3_4_5_6.npz"))
area6 = d1["k6_area_tupac"]
finite6 = np.isfinite(area6)
med6 = np.median(area6[finite6])
idx_typical = int(np.argmin(np.abs(area6 - med6) + (~finite6) * 1e9))
q_tupac6 = float(d1["k6_q_tupac"][idx_typical])
q_bet6 = float(d1["k6_q_bet"][idx_typical])

scores = np.load(os.path.join(ROOT, "data_raw_atc", "scores.npz"))
S_test = scores["S_test"]
Sigma6 = S_test[idx_typical, 5]
print("q_TUPAC", q_tupac6, "q_BET", q_bet6)


def ellipse_patch(mu, Sigma, r, **kwargs):
    vals, vecs = np.linalg.eigh(Sigma)
    vals = np.clip(vals, 1e-12, None)
    order = np.argsort(vals)[::-1]
    vals, vecs = vals[order], vecs[:, order]
    width, height = 2 * r * np.sqrt(vals)
    angle = np.degrees(np.arctan2(vecs[1, 0], vecs[0, 0]))
    return patches.Ellipse(xy=mu, width=width, height=height, angle=angle, **kwargs)


fig, ax = plt.subplots(figsize=(8, 7.2))

other_label_done = False
for pid in peds_here:
    if pid == target:
        continue
    trail = df[(df.ped == pid) & (df.frame_idx <= best) & (df.frame_idx > best - 15)].sort_values("frame_idx")
    ax.plot(trail.x, trail.y, color="0.55", lw=1.8, zorder=1)
    ax.scatter(trail.x.iloc[-1], trail.y.iloc[-1], color="0.3", s=80, zorder=2,
               label=None if other_label_done else "other pedestrians (current position)")
    other_label_done = True

ax.plot(hist.x, hist.y, color="black", lw=2.4, zorder=3, label="target pedestrian (observed track)")
ax.scatter(*pos_now, color="black", s=100, zorder=4, marker="o")
ax.plot([pos_now[0], mu[0]], [pos_now[1], mu[1]], color="black", lw=1.6, ls=":", zorder=3)
ax.scatter(*mu, color="black", s=90, marker="x", zorder=8, label=rf"predicted mean ($k={k_show}$ steps ahead)")

e_tupac = ellipse_patch(mu, Sigma6, q_tupac6, facecolor="#1f77b4", alpha=0.22,
                         edgecolor="#1f77b4", lw=2.8, zorder=5, label="TUPAC (KL) region")
e_bet = ellipse_patch(mu, Sigma6, q_bet6, facecolor="#d62728", alpha=0.40,
                       edgecolor="#d62728", lw=2.8, zorder=6, label="BET-TUPAC region")
ax.add_patch(e_tupac)
ax.add_patch(e_bet)

ax.set_xlabel("x [m]")
ax.set_ylabel("y [m]")
ax.set_title("Real ATC scene: TUPAC vs. BET-TUPAC prediction regions")
ax.set_aspect("equal", adjustable="box")

cx, cy = (pos_now[0] + mu[0]) / 2, (pos_now[1] + mu[1]) / 2
half = 7.5
ax.set_xlim(cx - half, cx + half)
ax.set_ylim(cy - half, cy + half)
ax.grid(alpha=0.25)
ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=2, fontsize=12, frameon=False)
fig.tight_layout()
fig.savefig(os.path.join(OUT, "atc_overlay_tupac_vs_bet.png"), dpi=170, bbox_inches="tight")
plt.close(fig)
print("saved atc_overlay_tupac_vs_bet.png")
area_tupac6 = math.pi * q_tupac6**2 * math.sqrt(max(np.linalg.det(Sigma6), 0))
area_bet6 = math.pi * q_bet6**2 * math.sqrt(max(np.linalg.det(Sigma6), 0))
print(f"area TUPAC={area_tupac6:.2f} m^2   area BET-TUPAC={area_bet6:.2f} m^2   "
      f"reduction={100*(1-area_bet6/area_tupac6):.1f}%")
