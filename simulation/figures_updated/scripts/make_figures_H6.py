import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))   # simulation/
OUT = os.path.join(ROOT, "figures_updated")

BIG = dict(label=19, title=20, tick=16, legend=15)
plt.rcParams.update({
    "axes.labelsize": BIG["label"], "axes.titlesize": BIG["title"],
    "xtick.labelsize": BIG["tick"], "ytick.labelsize": BIG["tick"],
    "legend.fontsize": BIG["legend"], "font.size": BIG["label"],
})

H = 6
ALPHA = 0.1

d = np.load(os.path.join(OUT, "atc_series_H6_1_2_3_4_5_6.npz"))
merged = {k: d[k] for k in d.files}

def pooled(field):
    ts, vals = [], []
    for k in range(1, H + 1):
        ts.append(merged[f"k{k}_t"]); vals.append(merged[f"k{k}_{field}"])
    ts = np.concatenate(ts); vals = np.concatenate(vals)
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
        if m.any(): out[b] = f(vals[m])
    return centers, out

def running_mean(ts, covs, n_points=400):
    cum = np.cumsum(covs) / np.arange(1, len(covs) + 1)
    sel = np.linspace(0, len(ts) - 1, min(n_points, len(ts))).astype(int)
    return ts[sel], cum[sel]

methods = [("TUPAC (KL)", "tupac", "#1f77b4"),
           ("split-conformal static", "static", "#2ca02c"),
           ("BET-TUPAC", "bet", "#d62728")]
zorder_map = {"tupac": 5, "bet": 4, "static": 3}
lw_map = {"tupac": 2.6, "bet": 2.2, "static": 2.0}

fig, axes = plt.subplots(1, 2, figsize=(13, 5.2))

for name, suf, color in methods:
    ts, covs = pooled(f"cov_{suf}")
    t_run, run_avg = running_mean(ts, covs.astype(float), n_points=400)
    axes[0].plot(t_run, run_avg, label=name, color=color, lw=lw_map[suf], alpha=0.85, zorder=zorder_map[suf])

    ts_a, areas = pooled(f"area_{suf}")
    finite = np.isfinite(areas)
    centers, meds = binned(ts_a[finite], areas[finite], n_bins=200, agg="median")
    zorder_area = 10 if suf == "bet" else zorder_map[suf]
    axes[1].plot(centers, meds, label=name, color=color, lw=lw_map[suf], alpha=0.85, zorder=zorder_area)

axes[0].axhline(1 - ALPHA, color="k", ls="--", lw=1.4, label=r"target $1-\alpha$")
axes[0].set_xlabel("mission virtual time (t)")
axes[0].set_ylabel("running average coverage")
axes[0].set_title(f"Coverage (H={H})")
axes[0].set_ylim(0.90, 1.005)
axes[0].grid(alpha=0.25)

axes[1].set_xlabel("mission virtual time (t)")
axes[1].set_ylabel(r"median region area [m$^2$]")
axes[1].set_title(f"Prediction-region area (H={H})")
axes[1].set_yscale("log")
axes[1].grid(alpha=0.25)

handles, labels = axes[0].get_legend_handles_labels()
fig.legend(handles, labels, loc="lower center", ncol=4, fontsize=BIG["legend"],
           bbox_to_anchor=(0.5, -0.02), frameon=False)
fig.tight_layout(rect=[0, 0.08, 1, 1])
fig.savefig(os.path.join(OUT, "atc_coverage_area_merged_H6.png"), dpi=170)
plt.close(fig)
print("saved atc_coverage_area_merged_H6.png")

for name, suf, _ in methods:
    ts, covs = pooled(f"cov_{suf}")
    ts_a, areas = pooled(f"area_{suf}")
    finite = np.isfinite(areas)
    print(f"{name:22s} mean_cov={covs.mean()*100:5.2f}%  median_area={np.median(areas[finite]):6.2f} m^2")
