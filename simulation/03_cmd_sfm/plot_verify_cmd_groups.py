"""Verifica CMD sullo scenario a gruppi (group_size=3), sweep di densità.
results/verify_cmd_groups_summary.json -> figures/verify_cmd_groups.png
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

d = json.load(open("results/verify_cmd_groups_summary.json"))
levels = d["levels"]
n = [lv["n_peds"] for lv in levels]

fig, axes = plt.subplots(1, 3, figsize=(16, 4.6))

ax = axes[0]
p_cont = [lv["test_A_predictability"]["r2_continuous_p_perm"] for lv in levels]
p_bin_min = [min(lv["test_A_predictability"]["r2_binary_p_perm"].values()) for lv in levels]
ax.plot(n, p_cont, "o-", color="#1f77b4", label="p_perm, R² continuo")
ax.plot(n, p_bin_min, "s-", color="#ff7f0e", label="p_perm, min sui 3 indicatori")
ax.axhline(0.05, color="k", ls=":", lw=1, label="soglia 0.05")
ax.set_xlabel("n_peds (gruppi da 3)")
ax.set_ylabel("p-value (permutazione, N=300)")
ax.set_title("Test A: un solo p<0.05 su 16 test totali\n(atteso ~0.8 per puro caso)")
ax.legend(fontsize=7.5)

ax = axes[1]
for lag in range(1, 6):
    vals = [next(a["autocorr"] for a in lv["test_B_autocorrelation"] if a["lag"] == lag) for lv in levels]
    ax.plot(n, vals, "o-", label=f"lag {lag}")
band = levels[0]["test_B_autocorrelation"][0]["band_2se"]
ax.axhline(band, color="k", ls=":", lw=1)
ax.axhline(-band, color="k", ls=":", lw=1, label=f"banda ±{band:.3f} circa")
ax.axhline(0, color="gray", lw=0.7)
ax.set_xlabel("n_peds (gruppi da 3)")
ax.set_ylabel("autocorrelazione di R_s")
ax.set_title("Test B: tutti i lag entro banda,\na tutte le densità")
ax.legend(fontsize=7, ncol=2)

ax = axes[2]
ville_p = [lv["test_C_ville"]["empirical_P_sup_M_ge_1_over_delta"] for lv in levels]
ax.plot(n, ville_p, "o-", color="#d62728")
ax.axhline(0.1, color="k", ls=":", lw=1, label="nominale δ=0.1")
ax.set_ylim(-0.01, 0.15)
ax.set_xlabel("n_peds (gruppi da 3)")
ax.set_ylabel("P(sup_t M_t ≥ 1/δ) empirica")
ax.set_title("Test C: sempre 0.0000,\na tutte le densità testate")
ax.legend(fontsize=8)

fig.suptitle("Verifica CMD sullo scenario a gruppi coesi (group_size=3), sweep di densità n_peds=20..180", fontsize=11)
fig.tight_layout(rect=[0, 0, 1, 0.92])
fig.savefig("figures/verify_cmd_groups.png", dpi=140)
print("salvato figures/verify_cmd_groups.png")
