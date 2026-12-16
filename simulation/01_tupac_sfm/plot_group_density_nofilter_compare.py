"""§16: redo di §12 (group_density_sweep.py, gruppi+densità) SENZA filtro
k_dep sul lato test. Confronta con l'originale (con filtro) per mostrare
che l'anomalia (copertura che risaliva a n_peds=100/180) era un artefatto
di selezione, non un vero recupero di TUPAC.
results/group_density_sweep_summary.json (con filtro, §12 nota)
results/group_density_sweep_nofilter_summary.json (senza filtro, nuovo)
-> figures/group_density_nofilter_compare.png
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

df = json.load(open("results/group_density_sweep_summary.json"))["summary"]
dn = json.load(open("results/group_density_sweep_nofilter_summary.json"))["summary"]
n = [s["n_peds_test"] for s in dn]
target = 1 - 0.1 / 12

cov_t_f = [s["cov_tupac"] for s in df]
cov_t_n = [s["cov_tupac"] for s in dn]
cov_s_f = [s["cov_static"] for s in df]
cov_s_n = [s["cov_static"] for s in dn]
surv_f = [s["n_windows"] / s["n_raw_windows"] * 100 for s in df]
surv_n = [s["n_windows"] / s["n_raw_windows"] * 100 for s in dn]

area_t_f = [s["area_tupac_median_finite"] for s in df]
area_t_n = [s["area_tupac_median_finite"] for s in dn]
area_s_f = [s["area_static_median"] for s in df]
area_s_n = [s["area_static_median"] for s in dn]

fig, axes = plt.subplots(1, 3, figsize=(17, 4.8))
ax = axes[0]
ax.plot(n, cov_t_f, "o--", color="#1f77b4", alpha=0.5, label="TUPAC, con filtro (§12)")
ax.plot(n, cov_t_n, "o-", color="#1f77b4", label="TUPAC, senza filtro (§16)")
ax.plot(n, cov_s_f, "s--", color="#2ca02c", alpha=0.5, label="statico, con filtro (§12)")
ax.plot(n, cov_s_n, "s-", color="#2ca02c", label="statico, senza filtro (§16)")
ax.axhline(target, color="k", ls=":", lw=1, label="target implicito")
ax.set_xlabel("pedoni nel corridoio di test (n_peds, gruppi di 3)")
ax.set_ylabel("copertura empirica")
ax.set_title("§12 (con filtro) vs §16 (senza filtro): la risalita\na n_peds=100/180 sparisce senza filtro")
ax.legend(fontsize=7.5)

ax = axes[1]
ax.plot(n, surv_f, "o--", color="#8e44ad", alpha=0.5, label="% superstite, con filtro (§12)")
ax.plot(n, surv_n, "o-", color="#8e44ad", label="% superstite, senza filtro (§16, capped a 1500)")
ax.set_yscale("log")
ax.set_xlabel("pedoni nel corridoio di test")
ax.set_ylabel("% finestre superstiti sul totale generato")
ax.set_title("Il filtro crolla all'1-2% proprio dove la\ncopertura risaliva: campione eroso e non rappresentativo")
ax.legend(fontsize=8)

ax = axes[2]
ax.plot(n, area_t_f, "o--", color="#1f77b4", alpha=0.5, label="TUPAC, con filtro (§12)")
ax.plot(n, area_t_n, "o-", color="#1f77b4", label="TUPAC, senza filtro (§16)")
ax.plot(n, area_s_f, "s--", color="#2ca02c", alpha=0.5, label="statico, con filtro (§12)")
ax.plot(n, area_s_n, "s-", color="#2ca02c", label="statico, senza filtro (§16)")
ax.set_yscale("log")
ax.set_xlabel("pedoni nel corridoio di test (gruppi di 3)")
ax.set_ylabel("area mediana della regione [m²] (scala log)")
ax.set_title("Area degli intervalli")
ax.legend(fontsize=7.5)

fig.suptitle("Redo §12 (gruppi+densità) senza filtro k_dep: conferma dell'artefatto di selezione", fontsize=11)
fig.tight_layout(rect=[0, 0, 1, 0.94])
fig.savefig("figures/group_density_nofilter_compare.png", dpi=140)
print("salvato figures/group_density_nofilter_compare.png")
