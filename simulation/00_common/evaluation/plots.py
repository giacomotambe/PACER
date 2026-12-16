"""Figure del report SFM-SFM (§6 spec)."""
import os
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt   # noqa: E402

from coverage import load_calib, pooled_series, binned_coverage, cumulative_min_coverage  # noqa: E402
from metrics import ade_fde   # noqa: E402

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "01_tupac_sfm"))   # sweep SFM
FIGDIR = os.path.join(ROOT, "figures")
os.makedirs(FIGDIR, exist_ok=True)
ALPHA = 0.1


def _load_calib_kdep(k_dep):
    d = np.load(os.path.join(ROOT, f"results/calib_kdep{k_dep}.npz"))
    return d, int(d["H"])


def fig_coverage_vs_kdep(k_dep_grid):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    colors = {"TUPAC": "#1f77b4", "TUC": "#ff7f0e", "split-conformal statico": "#2ca02c"}
    rows = {"TUPAC": [], "TUC": [], "split-conformal statico": []}
    rows_min = {"TUPAC": [], "TUC": [], "split-conformal statico": []}
    for k_dep in k_dep_grid:
        d, H = _load_calib_kdep(k_dep)
        for method, field in [("TUPAC", "cov_tupac"), ("TUC", "cov_tuc"),
                                ("split-conformal statico", "cov_static")]:
            ts, covs = pooled_series(d, H, field)
            rows[method].append(covs.mean())
            _, _, run_min = cumulative_min_coverage(ts, covs)
            rows_min[method].append(run_min[-1])
    for method in rows:
        axes[0].plot(k_dep_grid, rows[method], marker="o", label=method, color=colors[method])
        axes[1].plot(k_dep_grid, rows_min[method], marker="o", label=method, color=colors[method])
    for ax in axes:
        ax.axhline(1 - ALPHA / 12, color="k", ls="--", lw=1, label="target implicito per-offset")
        ax.set_xlabel("k_dep (soglia di indipendenza; 6=quasi indipendenti → 0=massima dipendenza)")
        ax.invert_xaxis()
        ax.set_ylim(0.85, 1.01)
    axes[0].set_ylabel("copertura empirica media")
    axes[0].set_title("Copertura media vs livello di dipendenza")
    axes[1].set_ylabel("copertura minima cumulativa")
    axes[1].set_title("Copertura minima cumulativa vs livello di dipendenza")
    axes[0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(FIGDIR, "coverage_vs_kdep.png"), dpi=140)
    plt.close(fig)


def fig_area_vs_kdep(k_dep_grid):
    fig, ax = plt.subplots(figsize=(7, 4.5))
    rows = {"TUPAC": [], "split-conformal statico": []}
    for k_dep in k_dep_grid:
        d, H = _load_calib_kdep(k_dep)
        for method, field in [("TUPAC", "area_tupac"), ("split-conformal statico", "area_static")]:
            ts, areas = pooled_series(d, H, field)
            finite = np.isfinite(areas)
            rows[method].append(np.median(areas[finite]) if finite.any() else np.nan)
    ax.plot(k_dep_grid, rows["TUPAC"], marker="o", label="TUPAC", color="#1f77b4")
    ax.plot(k_dep_grid, rows["split-conformal statico"], marker="o",
            label="split-conformal statico", color="#2ca02c")
    ax.set_xlabel("k_dep (6=quasi indipendenti → 0=massima dipendenza)")
    ax.invert_xaxis()
    ax.set_ylabel("area mediana ellisse [m²]")
    ax.set_yscale("log")
    ax.set_title("Larghezza (area) della regione di predizione vs livello di dipendenza")
    ax.legend(fontsize=9)
    fig.tight_layout()
    fig.savefig(os.path.join(FIGDIR, "area_vs_kdep.png"), dpi=140)
    plt.close(fig)


def fig_coverage_over_time(k_dep):
    d, H = _load_calib_kdep(k_dep)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    colors = {"TUPAC": "#1f77b4", "TUC": "#ff7f0e", "split-conformal statico": "#2ca02c"}
    for method, field in [("TUPAC", "cov_tupac"), ("TUC", "cov_tuc"),
                            ("split-conformal statico", "cov_static")]:
        ts, covs = pooled_series(d, H, field)
        centers, means = binned_coverage(ts, covs, n_bins=30)
        axes[0].plot(centers, means, label=method, color=colors[method], lw=1.8)
        t_sel, cum_sel, run_min = cumulative_min_coverage(ts, covs)
        axes[1].plot(t_sel, run_min, label=method, color=colors[method], lw=1.8)
    for ax in axes:
        ax.axhline(1 - ALPHA / H, color="k", ls="--", lw=1)
        ax.set_xlabel("tempo virtuale (t)")
        ax.set_ylim(0.75, 1.02)
    axes[0].set_ylabel("copertura empirica (media a bin)")
    axes[0].set_title(f"Copertura nel tempo — k_dep={k_dep} (dipendenza fissata)")
    axes[1].set_ylabel("copertura cumulativa (minimo corrente)")
    axes[1].set_title(f"Copertura cumulativa (min) — k_dep={k_dep}")
    axes[0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(FIGDIR, f"coverage_over_time_kdep{k_dep}.png"), dpi=140)
    plt.close(fig)


def fig_ade_fde():
    data = np.load(os.path.join(ROOT, "results/ade_fde_baseline.npz"))
    ade, fde, ade_per_k = ade_fde(data["Mu"], data["Truth"])
    fig, ax = plt.subplots(figsize=(6, 4.5))
    ax.plot(range(1, len(ade_per_k) + 1), ade_per_k, marker="o", color="#d62728")
    ax.set_xlabel("offset di predizione k")
    ax.set_ylabel("errore euclideo medio [m]")
    ax.set_title(f"Accuratezza pura Social-STGCNN (test dip. minima) — ADE={ade:.3f} m, FDE={fde:.3f} m")
    fig.tight_layout()
    fig.savefig(os.path.join(FIGDIR, "ade_fde.png"), dpi=140)
    plt.close(fig)
    return ade, fde


if __name__ == "__main__":
    summary = json.load(open(os.path.join(ROOT, "results/sweep_summary.json")))
    k_dep_grid = [row["k_dep"] for row in summary]
    fig_coverage_vs_kdep(k_dep_grid)
    fig_area_vs_kdep(k_dep_grid)
    fig_coverage_over_time(0)
    fig_coverage_over_time(6)
    ade, fde = fig_ade_fde()
    print(f"figure salvate in {FIGDIR}  ADE={ade:.4f} FDE={fde:.4f}")
