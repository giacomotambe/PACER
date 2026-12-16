"""Confronto gruppi vs individui a parita' di densita' (§13 report).
results/group_density_sweep_summary.json + results/density_sweep_summary.json
-> figures/group_density_sweep.png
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

dg = json.load(open("results/group_density_sweep_summary.json"))["summary"]
di = json.load(open("results/density_sweep_summary.json"))["summary"]
di_by_n = {s["n_peds_test"]: s for s in di}

n_peds = [s["n_peds_test"] for s in dg]
cov_t_g = [s["cov_tupac"] for s in dg]
cov_s_g = [s["cov_static"] for s in dg]
cov_t_i = [di_by_n[n]["cov_tupac"] for n in n_peds]
cov_s_i = [di_by_n[n]["cov_static"] for n in n_peds]
surv_g = [100.0 * s["n_windows"] / s["n_raw_windows"] for s in dg]
surv_i = [100.0 * di_by_n[n]["n_windows"] / di_by_n[n]["n_raw_windows"] for n in n_peds]
n_events_g = [s["n_events"] for s in dg]
n_events_i = [di_by_n[n]["n_events"] for n in n_peds]
target = 1 - 0.1 / 12

fig, axes = plt.subplots(1, 3, figsize=(15, 4.6))

ax = axes[0]
ax.plot(n_peds, cov_t_g, "o-", color="#1f77b4", label="TUPAC, gruppi")
ax.plot(n_peds, cov_t_i, "o--", color="#1f77b4", alpha=0.5, label="TUPAC, individui (§12)")
ax.plot(n_peds, cov_s_g, "s-", color="#2ca02c", label="statico, gruppi")
ax.plot(n_peds, cov_s_i, "s--", color="#2ca02c", alpha=0.5, label="statico, individui (§12)")
ax.axhline(target, color="k", ls=":", lw=1, label="target implicito")
ax.set_xlabel("pedoni nel corridoio di test (n_peds)")
ax.set_ylabel("copertura empirica")
ax.set_title("Copertura: gruppi vs individui\na parità di densità")
ax.legend(fontsize=7)

ax = axes[1]
ax.plot(n_peds, surv_g, "o-", color="#c0392b", label="% finestre superstiti, gruppi")
ax.plot(n_peds, surv_i, "o--", color="#c0392b", alpha=0.5, label="% finestre superstiti, individui")
ax.set_yscale("log")
ax.set_xlabel("pedoni nel corridoio di test (n_peds)")
ax.set_ylabel("% finestre che passano il filtro k_dep=0\n(scala log)")
ax.set_title("Effetto di selezione del filtro:\ncrolla molto di più con i gruppi")
ax.legend(fontsize=7.5)

ax = axes[2]
ax.plot(n_peds, n_events_g, "o-", color="#8e44ad", label="eventi nello stream, gruppi")
ax.plot(n_peds, n_events_i, "o--", color="#8e44ad", alpha=0.5, label="eventi nello stream, individui")
ax.set_xlabel("pedoni nel corridoio di test (n_peds)")
ax.set_ylabel("eventi nello stream di test")
ax.set_title("Dimensione campione superstite\n(ad alta densità: gruppi ≈ 200 eventi soli)")
ax.legend(fontsize=7.5)

fig.suptitle("Gruppi coesi + densità crescente nel corridoio SFM (k_dep=0 fisso, "
              "predittore/D_cal fissi, riusati da §12)", fontsize=11)
fig.tight_layout(rect=[0, 0, 1, 0.93])
fig.savefig("figures/group_density_sweep.png", dpi=140)
print("salvato figures/group_density_sweep.png")
