import os, math
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))   # simulation/
OUT = os.path.join(ROOT, "figures_updated")
os.makedirs(OUT, exist_ok=True)

BIG = dict(label=19, title=20, tick=16, legend=15)
plt.rcParams.update({
    "axes.labelsize": BIG["label"],
    "axes.titlesize": BIG["title"],
    "xtick.labelsize": BIG["tick"],
    "ytick.labelsize": BIG["tick"],
    "legend.fontsize": BIG["legend"],
    "font.size": BIG["label"],
})

H = 12
ALPHA = 0.1

# ---------------------------------------------------------------
# PART A: merged ATC coverage + area figure, real recomputed series,
# TUC removed, shared legend, bigger labels.
# ---------------------------------------------------------------

def load_series():
    d1 = np.load(os.path.join(OUT, "atc_series_1_2_3_4_5_6.npz"))
    d2 = np.load(os.path.join(OUT, "atc_series_7_8_9_10_11_12.npz"))
    merged = {}
    for k in range(1, 7):
        for key in ["t", "cov_tupac", "area_tupac", "cov_static", "area_static", "cov_bet", "area_bet"]:
            merged[f"k{k}_{key}"] = d1[f"k{k}_{key}"]
    for k in range(7, 13):
        for key in ["t", "cov_tupac", "area_tupac", "cov_static", "area_static", "cov_bet", "area_bet"]:
            merged[f"k{k}_{key}"] = d2[f"k{k}_{key}"]
    return merged


def pooled(merged, field):
    ts, vals = [], []
    for k in range(1, H + 1):
        ts.append(merged[f"k{k}_t"])
        vals.append(merged[f"k{k}_{field}"])
    ts = np.concatenate(ts)
    vals = np.concatenate(vals)
    order = np.argsort(ts)
    return ts[order], vals[order]


def binned(ts, vals, n_bins=200, agg="mean"):
    edges = np.linspace(ts.min(), ts.max() + 1, n_bins + 1)
    idx = np.clip(np.digitize(ts, edges) - 1, 0, n_bins - 1)
    centers = 0.5 * (edges[:-1] + edges[1:])
    f = np.median if agg == "median" else np.mean
    out = np.full(n_bins, np.nan)
    for b in range(n_bins):
        m = idx == b
        if m.any():
            out[b] = f(vals[m])
    return centers, out


def cum_min(ts, covs, n_points=200):
    order = np.argsort(ts)
    ts, covs = ts[order], covs[order]
    cum = np.cumsum(covs) / np.arange(1, len(covs) + 1)
    sel = np.linspace(0, len(ts) - 1, min(n_points, len(ts))).astype(int)
    return ts[sel], np.minimum.accumulate(cum)[sel]


def running_mean(ts, covs, n_points=400):
    order = np.argsort(ts)
    ts, covs = ts[order], covs[order]
    cum = np.cumsum(covs) / np.arange(1, len(covs) + 1)
    sel = np.linspace(0, len(ts) - 1, min(n_points, len(ts))).astype(int)
    return ts[sel], cum[sel]


merged = load_series()

methods = [
    ("TUPAC (KL)", "tupac", "#1f77b4"),
    ("split-conformal static", "static", "#2ca02c"),
    ("BET-TUPAC", "bet", "#d62728"),
]

fig, axes = plt.subplots(1, 2, figsize=(13, 5.2))

K_FIXED = 6
zorder_map = {"tupac": 5, "bet": 4, "static": 3}
lw_map = {"tupac": 2.6, "bet": 2.2, "static": 2.0}
for name, suf, color in methods:
    ts = merged[f"k{K_FIXED}_t"]
    covs = merged[f"k{K_FIXED}_cov_{suf}"]
    order = np.argsort(ts)
    ts_s, covs_s = ts[order], covs[order].astype(float)
    t_run, run_avg = running_mean(ts_s, covs_s, n_points=400)
    axes[0].plot(t_run, run_avg, label=name, color=color,
                 lw=lw_map[suf], alpha=0.85, zorder=zorder_map[suf])

    areas = merged[f"k{K_FIXED}_area_{suf}"]
    ts_a, areas_s = ts[order], areas[order]
    finite = np.isfinite(areas_s)
    centers, meds = binned(ts_a[finite], areas_s[finite], n_bins=200, agg="median")
    axes[1].plot(centers, meds, label=name, color=color,
                 lw=lw_map[suf], alpha=0.85, zorder=zorder_map[suf])

axes[0].axhline(1 - ALPHA, color="k", ls="--", lw=1.4, label=r"target $1-\alpha$")
axes[0].set_xlabel("mission virtual time (t)")
axes[0].set_ylabel("running average coverage")
axes[0].set_title(f"Coverage (k={K_FIXED})")
axes[0].set_ylim(0.90, 1.005)
axes[0].grid(alpha=0.25)

axes[1].set_xlabel("mission virtual time (t)")
axes[1].set_ylabel(r"median region area [m$^2$]")
axes[1].set_title(f"Prediction-region area (k={K_FIXED})")
axes[1].set_yscale("log")
axes[1].grid(alpha=0.25)

handles, labels = axes[0].get_legend_handles_labels()
fig.legend(handles, labels, loc="lower center", ncol=4, fontsize=BIG["legend"],
           bbox_to_anchor=(0.5, -0.02), frameon=False)
fig.tight_layout(rect=[0, 0.08, 1, 1])
fig.savefig(os.path.join(OUT, "atc_coverage_area_merged.png"), dpi=170)
plt.close(fig)
print("saved atc_coverage_area_merged.png")

# report quick sanity numbers against the table already in the paper
for name, suf, _ in methods:
    ts, covs = pooled(merged, f"cov_{suf}")
    ts_a, areas = pooled(merged, f"area_{suf}")
    finite = np.isfinite(areas)
    print(f"{name:22s} mean_cov={covs.mean()*100:5.2f}%  "
          f"min_cum_cov={cum_min(ts,covs)[1].min()*100:5.1f}%  "
          f"median_area={np.median(areas[finite]):6.2f} m^2")


# ---------------------------------------------------------------
# PART B: real ATC scene + real TUPAC vs BET-TUPAC ellipses overlay
# ---------------------------------------------------------------

RAW = os.path.join(ROOT, "data_raw_atc", "atc_20121024.txt")
df = pd.read_csv(RAW, sep="\t", header=None, names=["frame", "ped", "x", "y"],
                  dtype={"frame": np.int64, "ped": np.int64, "x": np.float32, "y": np.float32})
df["frame_idx"] = df["frame"] // 10
df = df.sort_values("frame_idx").reset_index(drop=True)

# find a busy, spatially compact snapshot: scan candidate frames, require
# 4-8 distinct pedestrians within a ~18m square
counts = df.groupby("frame_idx")["ped"].nunique()
candidates = counts[(counts >= 4) & (counts <= 8)].index.to_numpy()
rng = np.random.default_rng(7)
rng.shuffle(candidates)

best = None
for fi in candidates[:4000]:
    sub = df[df.frame_idx == fi]
    xr = sub.x.max() - sub.x.min()
    yr = sub.y.max() - sub.y.min()
    if xr < 18 and yr < 18:
        best = fi
        break
print("chosen frame_idx:", best)

snap = df[df.frame_idx == best]
peds_here = snap.ped.unique()

# target: the pedestrian with the longest available past history ending at `best`
hist_len = {}
for pid in peds_here:
    h = df[(df.ped == pid) & (df.frame_idx <= best) & (df.frame_idx > best - 20)]
    hist_len[pid] = len(h)
target = max(hist_len, key=hist_len.get)
hist = df[(df.ped == target) & (df.frame_idx <= best) & (df.frame_idx > best - 20)].sort_values("frame_idx")
print("target ped", target, "history points", len(hist))

pos_now = hist.iloc[-1][["x", "y"]].to_numpy(dtype=float)
if len(hist) >= 5:
    tail = hist.iloc[-5:]
else:
    tail = hist
dt = 0.4  # s per frame_idx step, 2.5 Hz (TICKS_PER_MIN=150 / 60)
# constant-velocity via least-squares slope over the tail
fi_tail = tail["frame_idx"].to_numpy(dtype=float)
fi_tail = fi_tail - fi_tail[0]
vx = np.polyfit(fi_tail, tail["x"].to_numpy(dtype=float), 1)[0]
vy = np.polyfit(fi_tail, tail["y"].to_numpy(dtype=float), 1)[0]
velocity = np.array([vx, vy]) / 1.0  # per frame_idx unit
k_show = 6
mu = pos_now + velocity * k_show

# real calibrated Sigma / q from the recomputed series at k=6, pick the
# index whose TUPAC area is closest to this offset's median (a "typical"
# draw, not cherry-picked for effect)
d1 = np.load(os.path.join(OUT, "atc_series_1_2_3_4_5_6.npz"))
area6 = d1["k6_area_tupac"]
finite6 = np.isfinite(area6)
med6 = np.median(area6[finite6])
idx_typical = int(np.argmin(np.abs(area6 - med6) + (~finite6) * 1e9))
q_tupac6 = float(d1["k6_q_tupac"][idx_typical])
q_bet6 = float(d1["k6_q_bet"][idx_typical])
print("q_TUPAC(k=6) =", q_tupac6, " q_BET-TUPAC(k=6) =", q_bet6)

scores = np.load(os.path.join(ROOT, "data_raw_atc", "scores.npz"))
S_test = scores["S_test"]
Sigma6 = S_test[idx_typical, 5]  # k=6 -> zero-based index 5
print("Sigma(k=6) =\n", Sigma6)


def ellipse_patch(mu, Sigma, r, **kwargs):
    vals, vecs = np.linalg.eigh(Sigma)
    vals = np.clip(vals, 1e-12, None)
    order = np.argsort(vals)[::-1]
    vals, vecs = vals[order], vecs[:, order]
    width, height = 2 * r * np.sqrt(vals)
    angle = np.degrees(np.arctan2(vecs[1, 0], vecs[0, 0]))
    return patches.Ellipse(xy=mu, width=width, height=height, angle=angle, **kwargs)


fig, ax = plt.subplots(figsize=(7.5, 7.5))

# context pedestrians: short trail + current position
for pid in peds_here:
    trail = df[(df.ped == pid) & (df.frame_idx <= best) & (df.frame_idx > best - 12)].sort_values("frame_idx")
    if pid == target:
        continue
    ax.plot(trail.x, trail.y, color="0.65", lw=1.6, zorder=1)
    ax.scatter(trail.x.iloc[-1], trail.y.iloc[-1], color="0.35", s=55, zorder=2)

ax.plot(hist.x, hist.y, color="black", lw=2.2, zorder=3, label="target pedestrian (observed)")
ax.scatter(*pos_now, color="black", s=90, zorder=4, marker="o")
ax.plot([pos_now[0], mu[0]], [pos_now[1], mu[1]], color="black", lw=1.4, ls=":", zorder=3)
ax.scatter(*mu, color="black", s=70, marker="x", zorder=5, label=rf"predicted mean, $k={k_show}$ steps ahead")

e_tupac = ellipse_patch(mu, Sigma6, q_tupac6, facecolor="#1f77b4", alpha=0.20,
                         edgecolor="#1f77b4", lw=2.6, zorder=6, label="TUPAC (KL) region")
e_bet = ellipse_patch(mu, Sigma6, q_bet6, facecolor="#d62728", alpha=0.35,
                       edgecolor="#d62728", lw=2.6, zorder=7, label="BET-TUPAC region")
ax.add_patch(e_tupac)
ax.add_patch(e_bet)

ax.set_xlabel("x [m]")
ax.set_ylabel("y [m]")
ax.set_title("Real ATC scene: TUPAC vs. BET-TUPAC prediction regions")
ax.set_aspect("equal", adjustable="datalim")
pad = 3.0
all_x = list(snap.x) + [mu[0]]
all_y = list(snap.y) + [mu[1]]
ax.set_xlim(min(all_x) - pad, max(all_x) + pad)
ax.set_ylim(min(all_y) - pad, max(all_y) + pad)
ax.grid(alpha=0.25)
ax.legend(loc="upper left", fontsize=12, framealpha=0.9)
fig.tight_layout()
fig.savefig(os.path.join(OUT, "atc_overlay_tupac_vs_bet.png"), dpi=170)
plt.close(fig)
print("saved atc_overlay_tupac_vs_bet.png")
area_tupac6 = math.pi * q_tupac6**2 * math.sqrt(max(np.linalg.det(Sigma6), 0))
area_bet6 = math.pi * q_bet6**2 * math.sqrt(max(np.linalg.det(Sigma6), 0))
print(f"area TUPAC={area_tupac6:.2f} m^2   area BET-TUPAC={area_bet6:.2f} m^2   "
      f"reduction={100*(1-area_bet6/area_tupac6):.1f}%")
