"""Scontro frontale tra 2 gruppi coesi, senza filtro k_dep (§15 report).
results/head_on_groups_summary.json (+ confronto con §12 individui)
-> figures/head_on_groups.png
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

dh = json.load(open("results/head_on_groups_summary.json"))["summary"]
di = json.load(open("results/density_sweep_summary.json"))["summary"]
di_by_n = {s["n_peds_test"]: s for s in di}

n = [s["total_peds"] for s in dh]
cov_t_h = [s["cov_tupac"] for s in dh]
cov_s_h = [s["cov_static"] for s in dh]
cov_t_i = [di_by_n[x]["cov_tupac"] if x in di_by_n else None for x in n]
cov_s_i = [di_by_n[x]["cov_static"] if x in di_by_n else None for x in n]
area_t = [s["area_tupac_median_finite"] for s in dh]
area_s = [s["area_static_median"] for s in dh]
r_p95 = [s["r_p95"] for s in dh]
r_max = [s["r_max"] for s in dh]
target = 1 - 0.1 / 12

fig, axes = plt.subplots(2, 2, figsize=(12, 9))

ax = axes[0, 0]
ax.plot(n, cov_t_h, "o-", color="#1f77b4", label="TUPAC, scontro frontale")
ax.plot(n, cov_s_h, "s-", color="#2ca02c", label="statico, scontro frontale")
xi = [x for x, v in zip(n, cov_t_i) if v is not None]
yi = [v for v in cov_t_i if v is not None]
ysi = [v for v in cov_s_i if v is not None]
ax.plot(xi, yi, "o--", color="#1f77b4", alpha=0.4, label="TUPAC, individui (§12)")
ax.plot(xi, ysi, "s--", color="#2ca02c", alpha=0.4, label="statico, individui (§12)")
ax.axhline(target, color="k", ls=":", lw=1, label="target implicito")
ax.set_xlabel("pedoni totali (2 gruppi uguali, direzioni opposte)")
ax.set_ylabel("copertura empirica")
ax.set_title("Copertura: scontro frontale vs individui\n(nessun filtro k_dep)")
ax.legend(fontsize=7.5)

ax = axes[0, 1]
ax.plot(n, area_t, "o-", color="#1f77b4", label="area mediana TUPAC")
ax.plot(n, area_s, "s-", color="#2ca02c", label="area mediana statico")
ax.set_yscale("log")
ax.set_xlabel("pedoni totali")
ax.set_ylabel("area regione [m²] (scala log)")
ax.set_title("Area della regione")

ax = axes[1, 0]
ax.plot(n, r_p95, "^-", color="#d62728", label="score r, p95")
ax.plot(n, r_max, "x--", color="#d62728", alpha=0.5, label="score r, max")
ax.set_xlabel("pedoni totali")
ax.set_ylabel("score di non-conformità r")
ax.set_title("Score osservati")
ax.legend(fontsize=8)

ax = axes[1, 1]
n_events = [s["n_events"] for s in dh]
n_raw = [s["n_raw_windows"] for s in dh]
ax.plot(n, n_raw, "o-", color="#8e44ad", label="finestre grezze generate")
ax.axhline(1500, color="k", ls=":", lw=1, label="tetto (sempre raggiunto: 1500 eventi a ogni livello)")
ax.set_yscale("log")
ax.set_xlabel("pedoni totali")
ax.set_ylabel("finestre (scala log)")
ax.set_title("Nessun filtro: il campione resta sempre\na 1500 eventi, nessun artefatto di selezione")
ax.legend(fontsize=7.5)

fig.suptitle("Scontro frontale tra 2 gruppi coesi, direzioni opposte forzate, SENZA filtro k_dep "
              "(predittore/D_cal fissi, riusati da §12)", fontsize=11)
fig.tight_layout(rect=[0, 0, 1, 0.95])
fig.savefig("figures/head_on_groups.png", dpi=140)
print("salvato figures/head_on_groups.png")
