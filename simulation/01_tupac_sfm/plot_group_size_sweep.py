"""Sweep su group_size a densita' fissa (§14 report). Mostra la curva a U:
danno massimo a gruppi piccoli/medi, recupero a gruppi grandi perche' il
corridoio perde la struttura bidirezionale (n_groups -> 1 -> tutti nella
stessa direzione).
results/group_size_sweep_summary.json -> figures/group_size_sweep.png
"""
import os
import sys
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")))
import percorsi  # noqa: E402  (librerie condivise, configurazione, modelli)
percorsi.cartella_di(__file__)
import json
import math
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt   # noqa: E402

d = json.load(open("results/group_size_sweep_summary.json"))
S = d["summary"]
gs = [s["group_size"] for s in S]
n_groups = [math.ceil(d["n_peds_test_fixed"] / g) for g in gs]
cov_t = [s["cov_tupac"] for s in S]
cov_s = [s["cov_static"] for s in S]
surv = [100.0 * s["n_windows"] / s["n_raw_windows"] for s in S]
r_p95 = [s["r_p95"] for s in S]
nn_dist = [s["mean_nearest_neighbor_dist"] for s in S]
target = 1 - 0.1 / 12

fig, axes = plt.subplots(2, 2, figsize=(12, 9))

ax = axes[0, 0]
ax.plot(gs, cov_t, "o-", color="#1f77b4", label="TUPAC")
ax.plot(gs, cov_s, "s-", color="#2ca02c", label="statico")
ax.axhline(target, color="k", ls=":", lw=1, label="target implicito")
ax.set_xlabel("pedoni per gruppo (group_size)")
ax.set_ylabel("copertura empirica")
ax.set_title("Copertura vs dimensione del gruppo\n(densità fissa n_peds=50) — curva a U")
ax.legend(fontsize=8)

ax = axes[0, 1]
ax2 = ax.twinx()
ax.plot(gs, n_groups, "o-", color="#8e44ad", label="n. gruppi (50/group_size)")
ax2.plot(gs, r_p95, "^--", color="#d62728", label="score r, p95")
ax.set_xlabel("pedoni per gruppo (group_size)")
ax.set_ylabel("numero di gruppi", color="#8e44ad")
ax2.set_ylabel("score r, p95", color="#d62728")
ax.set_title("Meccanismo: pochi gruppi grandi ⇒ quasi tutti\nnella stessa direzione ⇒ meno conflitto frontale")
lines1, labels1 = ax.get_legend_handles_labels()
lines2, labels2 = ax2.get_legend_handles_labels()
ax.legend(lines1 + lines2, labels1 + labels2, fontsize=7.5)

ax = axes[1, 0]
ax.plot(gs, surv, "o-", color="#c0392b")
ax.set_xlabel("pedoni per gruppo (group_size)")
ax.set_ylabel("% finestre superstiti al filtro k_dep=0")
ax.set_title("Sopravvivenza al filtro: minima a gruppi medi (3-10),\nrisale a gruppi grandi")

ax = axes[1, 1]
ax.plot(gs, nn_dist, "o-", color="#16a085")
ax.set_xlabel("pedoni per gruppo (group_size)")
ax.set_ylabel("dist. media vicino più vicino [m]")
ax.set_title("Prossimità fisica: cresce monotonicamente\n(non spiega da sola la risalita della copertura)")

fig.suptitle("Dimensione del gruppo crescente a densità FISSA (n_peds=50, k_dep=0, "
              "predittore/D_cal fissi, riusati da §12)", fontsize=12)
fig.tight_layout(rect=[0, 0, 1, 0.95])
fig.savefig("figures/group_size_sweep.png", dpi=140)
print("salvato figures/group_size_sweep.png")
