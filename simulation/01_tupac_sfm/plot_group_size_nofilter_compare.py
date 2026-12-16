"""§18: redo di §13 (group_size_sweep.py, dimensione del gruppo a densità
fissa) SENZA filtro k_dep sul lato test. Confronta con l'originale (con
filtro) per mostrare che la "risalita" ad alta group_size (la curva a U)
era in larga parte un artefatto di selezione, non (solo) la perdita del
conflitto bidirezionale.
results/group_size_sweep_summary.json (con filtro, §13 nota)
results/group_size_sweep_nofilter_summary.json (senza filtro, nuovo)
-> figures/group_size_nofilter_compare.png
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

df = json.load(open("results/group_size_sweep_summary.json"))["summary"]
dn = json.load(open("results/group_size_sweep_nofilter_summary.json"))["summary"]
gs = [s["group_size"] for s in dn]
target = 1 - 0.1 / 12

cov_t_f = [s["cov_tupac"] for s in df]
cov_t_n = [s["cov_tupac"] for s in dn]
cov_s_f = [s["cov_static"] for s in df]
cov_s_n = [s["cov_static"] for s in dn]
area_t_f = [s["area_tupac_median_finite"] for s in df]
area_t_n = [s["area_tupac_median_finite"] for s in dn]
area_s_f = [s["area_static_median"] for s in df]
area_s_n = [s["area_static_median"] for s in dn]
rp95_f = [s["r_p95"] for s in df]
rp95_n = [s["r_p95"] for s in dn]

fig, axes = plt.subplots(1, 3, figsize=(17, 4.8))
ax = axes[0]
ax.plot(gs, cov_t_f, "o--", color="#1f77b4", alpha=0.5, label="TUPAC, con filtro (§13)")
ax.plot(gs, cov_t_n, "o-", color="#1f77b4", label="TUPAC, senza filtro (§18)")
ax.plot(gs, cov_s_f, "s--", color="#2ca02c", alpha=0.5, label="statico, con filtro (§13)")
ax.plot(gs, cov_s_n, "s-", color="#2ca02c", label="statico, senza filtro (§18)")
ax.axhline(target, color="k", ls=":", lw=1)
ax.set_xscale("log")
ax.set_xlabel("group_size (densità fissa n_peds=50)")
ax.set_ylabel("copertura empirica")
ax.set_title("La risalita ad alta group_size sparisce\nsenza filtro: copertura resta piatta/bassa")
ax.legend(fontsize=7.5)

ax = axes[1]
ax.plot(gs, area_t_f, "o--", color="#1f77b4", alpha=0.5, label="TUPAC, con filtro (§13)")
ax.plot(gs, area_t_n, "o-", color="#1f77b4", label="TUPAC, senza filtro (§18)")
ax.plot(gs, area_s_f, "s--", color="#2ca02c", alpha=0.5, label="statico, con filtro (§13)")
ax.plot(gs, area_s_n, "s-", color="#2ca02c", label="statico, senza filtro (§18)")
ax.set_xscale("log")
ax.set_yscale("log")
ax.set_xlabel("group_size")
ax.set_ylabel("area mediana della regione [m²] (scala log)")
ax.set_title("Con filtro l'area crolla ad alta group_size\n(scenario apparentemente facile);\nsenza filtro resta grande")
ax.legend(fontsize=7.5)

ax = axes[2]
ax.plot(gs, rp95_f, "^--", color="#d62728", alpha=0.5, label="r p95, con filtro (§13)")
ax.plot(gs, rp95_n, "^-", color="#d62728", label="r p95, senza filtro (§18)")
ax.set_xscale("log")
ax.set_xlabel("group_size")
ax.set_ylabel("score r, percentile 95")
ax.set_title("La coda degli score si INVERTE:\ncon filtro cala, senza filtro cresce")
ax.legend(fontsize=8)

fig.suptitle("Redo §13 (group_size a densità fissa) senza filtro k_dep: la curva a U era un artefatto di selezione",
             fontsize=11)
fig.tight_layout(rect=[0, 0, 1, 0.94])
fig.savefig("figures/group_size_nofilter_compare.png", dpi=140)
print("salvato figures/group_size_nofilter_compare.png")
