"""Figure per l'esperimento "rompi TUPAC" a densita' crescente (corridoio SFM,
k_dep=0 fisso, predittore/D_cal fissi a densita' di baseline).
results/density_sweep_summary.json -> figures/density_sweep.png
"""
import os
import sys
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")))
import percorsi  # noqa: E402  (librerie condivise, configurazione, modelli)
percorsi.cartella_di(__file__)
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt   # noqa: E402

d = json.load(open("results/density_sweep_summary.json"))
S = d["summary"]
n_peds = [s["n_peds_test"] for s in S]
cov_t = [s["cov_tupac"] for s in S]
cov_c = [s["cov_tuc"] for s in S]
cov_s = [s["cov_static"] for s in S]
area_t = [s["area_tupac_median_finite"] for s in S]
area_s = [s["area_static_median"] for s in S]
nn_dist = [s["mean_nearest_neighbor_dist"] for s in S]
n_events = [s["n_events"] for s in S]
r_p95 = [s["r_p95"] for s in S]
r_max = [s["r_max"] for s in S]

target = 1 - 0.1 / 12

fig, axes = plt.subplots(2, 2, figsize=(12, 9))

ax = axes[0, 0]
ax.plot(n_peds, cov_t, "o-", color="#1f77b4", label="TUPAC (KL)")
ax.plot(n_peds, cov_c, "^--", color="#7f7f7f", label="TUC (Hoeffding)")
ax.plot(n_peds, cov_s, "s-", color="#2ca02c", label="statico")
ax.axhline(target, color="k", ls="--", lw=1, label=f"target implicito {target:.4f}")
ax.set_xlabel("pedoni nel corridoio di test (n_peds)")
ax.set_ylabel("copertura empirica")
ax.set_title("Copertura vs densita' del test\n(predittore + D_cal fissi a n_peds=6)")
ax.legend(fontsize=8)

ax = axes[0, 1]
ax.plot(n_peds, area_t, "o-", color="#1f77b4", label="area mediana TUPAC")
ax.plot(n_peds, area_s, "s-", color="#2ca02c", label="area mediana statico")
ax.set_yscale("log")
ax.set_xlabel("pedoni nel corridoio di test (n_peds)")
ax.set_ylabel("area regione [m²] (scala log)")
ax.set_title("Costo della copertura: area della regione esplode\n(TUPAC si difende allargando, non collassando)")
ax.legend(fontsize=8)

ax = axes[1, 0]
ax.plot(n_peds, nn_dist, "o-", color="#8e44ad", label="dist. media vicino piu' vicino")
ax2b = ax.twinx()
ax2b.plot(n_peds, r_p95, "^--", color="#d62728", label="score r, p95")
ax2b.plot(n_peds, r_max, "x:", color="#d62728", alpha=0.5, label="score r, max")
ax.set_xlabel("pedoni nel corridoio di test (n_peds)")
ax.set_ylabel("distanza media vicino piu' vicino [m]", color="#8e44ad")
ax2b.set_ylabel("score di non-conformita' r", color="#d62728")
ax.set_title("Intensita' dell'interazione sociale vs score osservati")
lines1, labels1 = ax.get_legend_handles_labels()
lines2, labels2 = ax2b.get_legend_handles_labels()
ax.legend(lines1 + lines2, labels1 + labels2, fontsize=7.5, loc="center right")

ax = axes[1, 1]
ax.plot(n_peds, n_events, "o-", color="#c0392b")
ax.set_xlabel("pedoni nel corridoio di test (n_peds)")
ax.set_ylabel("eventi nello stream di test (dopo filtro k_dep=0)")
ax.set_title("Finestre disponibili dopo il filtro\n(scende: piu' compenetrazioni fisiche ad alta densita')")

fig.suptitle("\"Rompere\" TUPAC: densita' crescente nel corridoio SFM, k_dep=0 fisso, "
              "predittore/D_cal fissi", fontsize=12)
fig.tight_layout(rect=[0, 0, 1, 0.96])
fig.savefig("figures/density_sweep.png", dpi=140)
print("salvato figures/density_sweep.png")

# Figura 2: decomposizione TUPAC vs statico, delta rispetto al target
fig2, ax = plt.subplots(figsize=(7, 4.7))
ax.plot(n_peds, np.array(cov_t) - target, "o-", color="#1f77b4", label="TUPAC - target")
ax.plot(n_peds, np.array(cov_s) - target, "s-", color="#2ca02c", label="statico - target")
ax.axhline(0, color="k", lw=1, ls=":")
ax.set_xlabel("pedoni nel corridoio di test (n_peds)")
ax.set_ylabel("copertura - target implicito")
ax.set_title("TUPAC perde meno copertura dello statico sotto lo stesso shift\n"
              "(ma entrambi finiscono sotto al target)")
ax.legend(fontsize=8)
fig2.tight_layout()
fig2.savefig("figures/density_sweep_delta.png", dpi=140)
print("salvato figures/density_sweep_delta.png")
