"""Sweep k_dep completo ripetuto su open_field (§10/§11 report), confrontato
punto per punto con lo sweep originale sul corridoio (§5). Genera: le due
figure standard (coverage/area vs k_dep) per open_field, piu' una figura di
confronto diretto corridoio-vs-campo-aperto sulla stessa griglia k_dep."""
import os
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt   # noqa: E402

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
os.makedirs(os.path.join(ROOT, "figures"), exist_ok=True)
FIGDIR = os.path.join(ROOT, "figures")
ALPHA = 0.1


def summary(scenario_suffix):
    path = os.path.join(ROOT, f"results/sweep_summary{scenario_suffix}.json")
    return json.load(open(path))


def fig_open_field_standard():
    s = summary("_open_field")
    kg = [r["k_dep"] for r in s]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    axes[0].plot(kg, [r["cov_tupac"] for r in s], marker="o", label="TUPAC", color="#1f77b4")
    axes[0].plot(kg, [r["cov_tuc"] for r in s], marker="o", label="TUC", color="#ff7f0e")
    axes[0].plot(kg, [r["cov_static"] for r in s], marker="o", label="split-conformal statico", color="#2ca02c")
    axes[0].axhline(1 - ALPHA / 12, color="k", ls="--", lw=1, label="target implicito per-offset")
    axes[0].set_ylabel("copertura empirica media"); axes[0].set_ylim(0.85, 1.01)
    axes[0].set_title("Campo aperto — copertura media vs dipendenza")
    axes[0].legend(fontsize=8)

    axes[1].plot(kg, [r["area_tupac"] for r in s], marker="o", label="TUPAC", color="#1f77b4")
    axes[1].plot(kg, [r["area_static"] for r in s], marker="o", label="split-conformal statico", color="#2ca02c")
    axes[1].set_ylabel("area mediana ellisse [m²]")
    axes[1].set_title("Campo aperto — area regione di predizione vs dipendenza")
    axes[1].legend(fontsize=8)

    for ax in axes:
        ax.set_xlabel("k_dep (6=quasi indipendenti → 0=massima dipendenza)")
        ax.invert_xaxis()
    fig.tight_layout()
    fig.savefig(os.path.join(FIGDIR, "coverage_area_vs_kdep_open_field.png"), dpi=140)
    plt.close(fig)


def fig_compare_corridor_open_field():
    sc = summary("")            # corridoio, sweep originale §5
    so = summary("_open_field")
    kg = [r["k_dep"] for r in sc]

    fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))

    axes[0].plot(kg, [r["cov_tupac"] for r in sc], marker="o", color="#1f77b4", label="TUPAC — corridoio")
    axes[0].plot(kg, [r["cov_tupac"] for r in so], marker="s", color="#1f77b4", ls="--", label="TUPAC — campo aperto")
    axes[0].plot(kg, [r["cov_static"] for r in sc], marker="o", color="#2ca02c", label="statico — corridoio")
    axes[0].plot(kg, [r["cov_static"] for r in so], marker="s", color="#2ca02c", ls="--", label="statico — campo aperto")
    axes[0].axhline(1 - ALPHA / 12, color="k", ls=":", lw=1)
    axes[0].set_ylabel("copertura empirica media"); axes[0].set_ylim(0.85, 1.01)
    axes[0].set_title("Copertura vs dipendenza")
    axes[0].legend(fontsize=7)

    ratio_c = [r["area_tupac"] / r["area_static"] for r in sc]
    ratio_o = [r["area_tupac"] / r["area_static"] for r in so]
    axes[1].plot(kg, ratio_c, marker="o", color="#c0392b", label="corridoio")
    axes[1].plot(kg, ratio_o, marker="s", color="#27ae60", label="campo aperto")
    axes[1].set_ylabel("area TUPAC / area statico")
    axes[1].set_title("Rapporto d'area vs dipendenza")
    axes[1].legend(fontsize=8)

    # area normalizzata al proprio valore a k_dep=6, per confrontare la
    # CRESCITA relativa (le scale assolute sono molto diverse tra scenari)
    a_tup_c = np.array([r["area_tupac"] for r in sc]); a_tup_c /= a_tup_c[0]
    a_tup_o = np.array([r["area_tupac"] for r in so]); a_tup_o /= a_tup_o[0]
    a_stat_c = np.array([r["area_static"] for r in sc]); a_stat_c /= a_stat_c[0]
    a_stat_o = np.array([r["area_static"] for r in so]); a_stat_o /= a_stat_o[0]
    axes[2].plot(kg, a_tup_c, marker="o", color="#1f77b4", label="TUPAC — corridoio")
    axes[2].plot(kg, a_tup_o, marker="s", color="#1f77b4", ls="--", label="TUPAC — campo aperto")
    axes[2].plot(kg, a_stat_c, marker="o", color="#2ca02c", label="statico — corridoio")
    axes[2].plot(kg, a_stat_o, marker="s", color="#2ca02c", ls="--", label="statico — campo aperto")
    axes[2].axhline(1.0, color="k", ls=":", lw=1)
    axes[2].set_ylabel("area / area(k_dep=6)")
    axes[2].set_title("Crescita relativa dell'area vs dipendenza")
    axes[2].legend(fontsize=7)

    for ax in axes:
        ax.set_xlabel("k_dep (6=quasi indipendenti → 0=massima dipendenza)")
        ax.invert_xaxis()
        ax.grid(alpha=0.3)
    fig.suptitle("Corridoio vs campo aperto: stessa griglia $k_{dep}$", fontsize=12)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(os.path.join(FIGDIR, "kdep_compare_corridor_open_field.png"), dpi=140)
    plt.close(fig)


if __name__ == "__main__":
    fig_open_field_standard()
    fig_compare_corridor_open_field()
    print("figure salvate in", FIGDIR)
