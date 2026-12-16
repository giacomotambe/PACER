"""Confronto diretto TUPAC (KL, Teorema 2.2/2.3) vs BET-TUPAC (scommessa
predicibile, Teorema 2.3-B / §13 nota CMD) sulla stessa run ATC a 3 giorni +
ETH/UCY (results/scores.npz, h=heavy_tail per TUPAC/TUC/static — BET-TUPAC
non dipende da h(t), vedi nota: la martingala di scommessa incorpora la
uniformita' nel tempo senza bisogno di allocare un budget h(t) esplicito).
Genera tabelle (stdout, markdown) e figure in figures/."""
import os
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt   # noqa: E402

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")))
import percorsi  # noqa: E402  (librerie condivise, configurazione, modelli)
from coverage import load_calib, pooled_series, binned_coverage, cumulative_min_coverage  # noqa: E402

ROOT = os.path.abspath(os.path.dirname(__file__))
FIGDIR = os.path.join(ROOT, "figures")
os.makedirs(FIGDIR, exist_ok=True)
ALPHA = 0.1


def load_bet():
    d = np.load(os.path.join(ROOT, "results/calib_betting.npz"))
    return d, int(d["H"])


def summary_table():
    kl, H = load_calib("heavy_tail")
    bet, Hb = load_bet()
    assert H == Hb

    rows = []
    for method, src, cov_f, area_f in [
        ("TUPAC (KL)",        kl, "cov_tupac", "area_tupac"),
        ("TUC (Hoeffding)",   kl, "cov_tuc",   None),
        ("split-conformal statico", kl, "cov_static", "area_static"),
        ("BET-TUPAC",         bet, "cov_bet",  "area_bet"),
    ]:
        ts, covs = pooled_series(src, H, cov_f)
        _, _, run_min = cumulative_min_coverage(ts, covs, n_points=len(ts))
        mean_cov = covs.mean()
        min_cum_cov = run_min.min()
        if area_f is not None:
            _, areas = pooled_series(src, H, area_f)
            finite = np.isfinite(areas)
            med_area = np.median(areas[finite])
            frac_inf = 1.0 - finite.mean()
        else:
            med_area, frac_inf = float("nan"), float("nan")
        rows.append((method, mean_cov, min_cum_cov, med_area, frac_inf))
    return rows


def print_and_save_md(rows):
    header = "| Metodo | Copertura media | Min copertura cumulativa | Area mediana [m²] | Eventi non finiti |"
    sep = "|---|---|---|---|---|"
    lines = [header, sep]
    for method, mean_cov, min_cum, med_area, frac_inf in rows:
        area_s = f"{med_area:.1f}" if not np.isnan(med_area) else "—"
        inf_s = f"{frac_inf*100:.1f}%" if not np.isnan(frac_inf) else "—"
        lines.append(f"| {method} | {mean_cov*100:.2f}% | {min_cum*100:.1f}% | {area_s} | {inf_s} |")
    md = "\n".join(lines)
    print(md)
    with open(os.path.join(ROOT, "results/compare_betting_table.md"), "w") as f:
        f.write(md + "\n")
    return md


def fig_coverage_compare():
    kl, H = load_calib("heavy_tail")
    bet, _ = load_bet()
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    series = [
        ("TUPAC (KL)", kl, "cov_tupac", "#1f77b4"),
        ("TUC (Hoeffding)", kl, "cov_tuc", "#ff7f0e"),
        ("split-conformal statico", kl, "cov_static", "#2ca02c"),
        ("BET-TUPAC", bet, "cov_bet", "#d62728"),
    ]
    for method, src, field, color in series:
        ts, covs = pooled_series(src, H, field)
        centers, means = binned_coverage(ts, covs, n_bins=40)
        axes[0].plot(centers, means, label=method, color=color, lw=1.8)
        t_sel, cum_sel, run_min = cumulative_min_coverage(ts, covs)
        axes[1].plot(t_sel, run_min, label=method, color=color, lw=1.8)
    for ax in axes:
        ax.axhline(1 - ALPHA, color="k", ls="--", lw=1)
        ax.set_xlabel("tempo virtuale di missione (t)")
        ax.set_ylim(0.75, 1.02)
    axes[0].set_ylabel("copertura empirica (media a bin)")
    axes[0].set_title("Copertura istante-per-istante — TUPAC vs BET-TUPAC")
    axes[1].set_ylabel("copertura cumulativa (minimo corrente)")
    axes[1].set_title("Copertura cumulativa (min) — TUPAC vs BET-TUPAC")
    axes[0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(FIGDIR, "coverage_betting_compare.png"), dpi=140)
    plt.close(fig)


def fig_area_compare():
    kl, H = load_calib("heavy_tail")
    bet, _ = load_bet()
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for method, src, field, color in [
        ("TUPAC (KL)", kl, "area_tupac", "#1f77b4"),
        ("split-conformal statico", kl, "area_static", "#2ca02c"),
        ("BET-TUPAC", bet, "area_bet", "#d62728"),
    ]:
        ts, areas = pooled_series(src, H, field)
        finite = np.isfinite(areas)
        centers, meds = binned_coverage(ts[finite], areas[finite], n_bins=40, agg="median")
        ax.plot(centers, meds, label=method, color=color, lw=1.8)
    ax.set_xlabel("tempo virtuale di missione (t)")
    ax.set_ylabel("area mediana dell'ellisse [m²] (bin temporale)")
    ax.set_title("Larghezza (area) della regione — TUPAC vs BET-TUPAC")
    ax.legend(fontsize=9)
    ax.set_yscale("log")
    fig.tight_layout()
    fig.savefig(os.path.join(FIGDIR, "area_betting_compare.png"), dpi=140)
    plt.close(fig)


def fig_area_hist():
    """Distribuzione (istogramma) dell'area finita, TUPAC vs BET — mostra
    la coda pesante di TUPAC (bound KL, conservativo) rispetto a BET."""
    kl, H = load_calib("heavy_tail")
    bet, _ = load_bet()
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for method, src, field, color in [
        ("TUPAC (KL)", kl, "area_tupac", "#1f77b4"),
        ("BET-TUPAC", bet, "area_bet", "#d62728"),
    ]:
        _, areas = pooled_series(src, H, field)
        finite = areas[np.isfinite(areas)]
        ax.hist(finite, bins=60, range=(0, np.percentile(finite, 99)),
                alpha=0.5, label=method, color=color, density=True)
    ax.set_xlabel("area ellisse [m²]")
    ax.set_ylabel("densità")
    ax.set_title("Distribuzione dell'area della regione di predizione")
    ax.legend(fontsize=9)
    fig.tight_layout()
    fig.savefig(os.path.join(FIGDIR, "area_hist_betting_compare.png"), dpi=140)
    plt.close(fig)


if __name__ == "__main__":
    rows = summary_table()
    print_and_save_md(rows)
    fig_coverage_compare()
    fig_area_compare()
    fig_area_hist()
    print(f"\nfigure salvate in {FIGDIR}")
