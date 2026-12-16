"""Verifica CMD su tutto il dataset ATC (10 giornate) — figura riassuntiva.
results/verify_cmd_atc_summary.json -> figures/verify_cmd_atc.png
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

d = json.load(open("results/verify_cmd_atc_summary.json"))
autocorr = d["test_B_autocorrelation"]
testA = d["test_A_predictability"]
ville = d["test_C_ville"]

fig, axes = plt.subplots(1, 2, figsize=(11, 4.6))

ax = axes[0]
lags = [a["lag"] for a in autocorr]
vals = [a["autocorr"] for a in autocorr]
band = autocorr[0]["band_2se"]
colors = ["#d62728" if a["significant"] else "#1f77b4" for a in autocorr]
ax.bar(lags, vals, color=colors)
ax.axhline(band, color="k", ls=":", lw=1)
ax.axhline(-band, color="k", ls=":", lw=1, label=f"banda ±{band:.3f}")
ax.axhline(0, color="gray", lw=0.8)
ax.set_xlabel("lag")
ax.set_ylabel("autocorrelazione di R_s")
ax.set_title("Test B: tutti i lag 1-5 lievemente oltre banda\n(possibile effetto giornata/sito, non confermato da A)")
ax.legend(fontsize=8)

ax = axes[1]
labels = ["continuo\n(R_s)"] + [f"indicatore\nr≤{k}" for k in testA["r2_binary_observed"]]
obs = [testA["r2_continuous_observed"]] + list(testA["r2_binary_observed"].values())
pvals = [testA["r2_continuous_p_perm"]] + list(testA["r2_binary_p_perm"].values())
bars = ax.bar(labels, obs, color="#1f77b4")
for b, p in zip(bars, pvals):
    ax.text(b.get_x() + b.get_width() / 2, b.get_height(), f"p={p:.2f}",
            ha="center", va="bottom", fontsize=8)
ax.set_ylabel("R² osservato (predicibilità di R_s da F_{s-1})")
ax.set_title(f"Test A (permutazione, N=300): nessun p<0.05\nTest C (Ville): {ville['empirical_P_sup_M_ge_1_over_delta']:.3f} ≤ δ={ville['nominal_delta']}")

fig.suptitle("Verifica empirica di (CMD) su tutto il dataset ATC (10 giornate, 798 traiettorie)", fontsize=11)
fig.tight_layout(rect=[0, 0, 1, 0.93])
fig.savefig("figures/verify_cmd_atc.png", dpi=140)
print("salvato figures/verify_cmd_atc.png")
