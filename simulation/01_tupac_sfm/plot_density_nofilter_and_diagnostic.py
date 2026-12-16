"""§16: ripetizione di §12 senza filtro k_dep (solo individui) + diagnostica
dipendenza-vs-difficolta'-marginale (rapporto area TUPAC/statico, frazione
di quantili infiniti) su §12, §15, §16.
-> figures/density_nofilter_compare.png, figures/dependency_diagnostic.png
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

di = json.load(open("results/density_sweep_summary.json"))["summary"]
dn = json.load(open("results/density_sweep_nofilter_summary.json"))["summary"]
dh = json.load(open("results/head_on_groups_summary.json"))["summary"]
di_by = {s["n_peds_test"]: s for s in di}
target = 1 - 0.1 / 12

# --- Figura 1: §12 filtrato vs §16 non filtrato ---
n = [s["n_peds_test"] for s in dn]
cov_t_f = [di_by[x]["cov_tupac"] for x in n]
cov_t_n = [s["cov_tupac"] for s in dn]
cov_s_f = [di_by[x]["cov_static"] for x in n]
cov_s_n = [s["cov_static"] for s in dn]
ev_f = [di_by[x]["n_events"] for x in n]
ev_n = [s["n_events"] for s in dn]

area_t_f = [di_by[x]["area_tupac_median_finite"] for x in n]
area_t_n = [s["area_tupac_median_finite"] for s in dn]
area_s_f = [di_by[x]["area_static_median"] for x in n]
area_s_n = [s["area_static_median"] for s in dn]

fig, axes = plt.subplots(1, 3, figsize=(17, 4.8))
ax = axes[0]
ax.plot(n, cov_t_f, "o--", color="#1f77b4", alpha=0.5, label="TUPAC, con filtro (§12)")
ax.plot(n, cov_t_n, "o-", color="#1f77b4", label="TUPAC, senza filtro (§16)")
ax.plot(n, cov_s_f, "s--", color="#2ca02c", alpha=0.5, label="statico, con filtro (§12)")
ax.plot(n, cov_s_n, "s-", color="#2ca02c", label="statico, senza filtro (§16)")
ax.axhline(target, color="k", ls=":", lw=1)
ax.set_xlabel("pedoni nel corridoio di test (n_peds)")
ax.set_ylabel("copertura empirica")
ax.set_title("§12 (con filtro) vs §16 (senza filtro), individui")
ax.legend(fontsize=7.5)

ax = axes[1]
ax.plot(n, ev_f, "o--", color="#8e44ad", alpha=0.5, label="eventi, con filtro (§12)")
ax.plot(n, ev_n, "o-", color="#8e44ad", label="eventi, senza filtro (§16, sempre 1500)")
ax.set_xlabel("pedoni nel corridoio di test (n_peds)")
ax.set_ylabel("eventi nello stream di test")
ax.set_title("Dimensione campione: il filtro erode\nil campione proprio ad alta densità")
ax.legend(fontsize=8)

ax = axes[2]
ax.plot(n, area_t_f, "o--", color="#1f77b4", alpha=0.5, label="TUPAC, con filtro (§12)")
ax.plot(n, area_t_n, "o-", color="#1f77b4", label="TUPAC, senza filtro (§16)")
ax.plot(n, area_s_f, "s--", color="#2ca02c", alpha=0.5, label="statico, con filtro (§12)")
ax.plot(n, area_s_n, "s-", color="#2ca02c", label="statico, senza filtro (§16)")
ax.set_yscale("log")
ax.set_xlabel("pedoni nel corridoio di test (n_peds)")
ax.set_ylabel("area mediana della regione [m²] (scala log)")
ax.set_title("Area degli intervalli")
ax.legend(fontsize=7.5)

fig.tight_layout()
fig.savefig("figures/density_nofilter_compare.png", dpi=140)
print("salvato figures/density_nofilter_compare.png")

# --- Figura 2: diagnostica dipendenza vs difficolta' marginale ---
fig2, axes2 = plt.subplots(1, 2, figsize=(12, 4.8))
ax = axes2[0]
for d, key, label, color in [
    (di, "n_peds_test", "§12 individui, con filtro", "#7f7f7f"),
    (dn, "n_peds_test", "§16 individui, senza filtro", "#1f77b4"),
    (dh, "total_peds", "§15 scontro frontale, senza filtro", "#d62728"),
]:
    xs = [s[key] for s in d]
    ratio = [s["area_tupac_median_finite"] / s["area_static_median"] for s in d]
    ax.plot(xs, ratio, "o-", color=color, label=label)
ax.set_xlabel("pedoni nel corridoio")
ax.set_ylabel("rapporto area mediana TUPAC / statico")
ax.set_title("Se il rapporto crescesse solo per la difficoltà marginale,\nresterebbe piatto: invece cresce — firma di un effetto\nspecifico di TUPAC (raffiche che restano nel pool)")
ax.legend(fontsize=7.5)

ax = axes2[1]
for d, key, label, color in [
    (di, "n_peds_test", "§12 individui, con filtro", "#7f7f7f"),
    (dn, "n_peds_test", "§16 individui, senza filtro", "#1f77b4"),
    (dh, "total_peds", "§15 scontro frontale, senza filtro", "#d62728"),
]:
    xs = [s[key] for s in d]
    frac_inf = [1 - s["n_finite_area_tupac"] / s["n_records"] for s in d]
    ax.plot(xs, frac_inf, "o-", color=color, label=label)
ax.set_ylim(-0.05, 1.05)
ax.set_xlabel("pedoni nel corridoio")
ax.set_ylabel("frazione di quantili TUPAC letteralmente infiniti")
ax.set_title("Sempre 0% in tutta la griglia: n0=8000\nresta sufficiente, non è un problema di dimensionamento")
ax.legend(fontsize=7.5)

fig2.tight_layout()
fig2.savefig("figures/dependency_diagnostic.png", dpi=140)
print("salvato figures/dependency_diagnostic.png")
