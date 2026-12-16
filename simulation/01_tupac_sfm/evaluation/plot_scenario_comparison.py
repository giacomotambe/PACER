"""Figura di confronto tra i 4 scenari SFM (corridor, corridor_soft, cross,
open_field): anisotropia sigma_y/sigma_x, area_ratio (TUPAC/statico), coda
degli score (p99.5, max) e copertura TUPAC/statico. Vedi report §11."""
import os
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
os.makedirs(os.path.join(ROOT, "figures"), exist_ok=True)
with open(os.path.join(ROOT, "results/scenario_comparison.json")) as f:
    R = json.load(f)

labels = {"corridor": "corridoio", "corridor_soft": "corridoio\n(dolce)",
          "cross": "incrocio", "open_field": "campo\naperto"}
names = [r["scenario"] for r in R]
x = list(range(len(R)))
colors = ["#c0392b", "#e67e22", "#2980b9", "#27ae60"]

fig, axes = plt.subplots(2, 2, figsize=(10, 8))

ax = axes[0, 0]
ax.bar(x, [r["sigma_y_over_x"] for r in R], color=colors)
ax.axhline(1.0, color="k", linestyle="--", linewidth=1, label="isotropo (=1)")
ax.set_ylabel(r"mediana $\sigma_y/\sigma_x$")
ax.set_title("Anisotropia della covarianza appresa")
ax.legend(fontsize=8)

ax = axes[0, 1]
ax.bar(x, [r["area_ratio"] for r in R], color=colors)
ax.set_ylabel("area TUPAC / area statico")
ax.set_title("Rapporto area regione di predizione")

ax = axes[1, 0]
w = 0.35
ax.bar([i - w/2 for i in x], [r["score_p99_5"] for r in R], w, label="p99.5", color="#8e44ad")
ax.bar([i + w/2 for i in x], [r["score_max"] for r in R], w, label="max", color="#34495e")
ax.set_ylabel("score di Mahalanobis")
ax.set_title("Severità della coda (p99.5 vs max)")
ax.legend(fontsize=8)

ax = axes[1, 1]
w = 0.35
ax.bar([i - w/2 for i in x], [r["cov_tupac"] for r in R], w, label="TUPAC", color="#16a085")
ax.bar([i + w/2 for i in x], [r["cov_static"] for r in R], w, label="statico", color="#d35400")
ax.axhline(0.9, color="k", linestyle="--", linewidth=1, label=r"target $1-\alpha$")
ax.set_ylabel("copertura media")
ax.set_ylim(0.85, 1.02)
ax.set_title("Copertura TUPAC vs statico")
ax.legend(fontsize=8)

for ax in axes.flat:
    ax.set_xticks(x)
    ax.set_xticklabels([labels[n] for n in names], fontsize=9)
    ax.grid(axis="y", alpha=0.3)

fig.suptitle("Confronto tra scenari SFM (pool di test denso, senza filtro $k_{dep}$)", fontsize=12)
fig.tight_layout(rect=[0, 0, 1, 0.96])
out = os.path.join(ROOT, "figures/scenario_comparison.png")
fig.savefig(out, dpi=140)
print("salvato", out)
