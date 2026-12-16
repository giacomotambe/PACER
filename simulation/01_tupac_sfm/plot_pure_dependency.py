"""§17: dipendenza pura a marginale fissata (block-bootstrap).
results/pure_dependency_summary.json -> figures/pure_dependency_sweep.png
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

d = json.load(open("results/pure_dependency_summary.json"))
s = d["summary"]
pool_mean = d["pool_r_mean"]
pool_std = d["pool_r_std"]

bl = [x["block_len"] for x in s]
r_mean = [x["r_marginal_mean"] for x in s]
r_std = [x["r_marginal_std"] for x in s]
n_distinct = [x["n_distinct_windows_used"] for x in s]
autocorr = [x["lag1_autocorr"] for x in s]
cov_t = [x["cov_tupac"] for x in s]
cov_tuc = [x["cov_tuc"] for x in s]
cov_s = [x["cov_static"] for x in s]

fig, axes = plt.subplots(2, 2, figsize=(12, 9))

ax = axes[0, 0]
ax.errorbar(bl, r_mean, yerr=r_std, fmt="o-", color="#1f77b4", capsize=3, label="marginale dello stream")
ax.axhline(pool_mean, color="k", ls=":", lw=1, label=f"marginale del pool fisso ({pool_mean:.2f})")
ax.set_xscale("log")
ax.set_xlabel("block_len")
ax.set_ylabel("score r (media ± std)")
ax.set_title("Marginale: stabile fino a block_len=100,\ndevia solo dove restano pochissime finestre distinte")
ax.legend(fontsize=8)

ax = axes[0, 1]
ax.plot(bl, n_distinct, "o-", color="#8e44ad")
ax.set_xscale("log")
ax.set_yscale("log")
ax.set_xlabel("block_len")
ax.set_ylabel("finestre distinte usate nello stream (di 1500 eventi)")
ax.set_title("A block_len alto restano pochissimi pescaggi\ni.i.d. (8, poi 5): la deviazione del pannello\nprecedente è rumore campionario, non uno shift vero")

ax = axes[1, 0]
ax.plot(bl, autocorr, "o-", color="#d62728")
ax.set_xscale("log")
ax.set_ylim(-0.05, 1.05)
ax.set_xlabel("block_len")
ax.set_ylabel("autocorrelazione lag-1 degli score")
ax.set_title("La dipendenza varia davvero: da ~0 (block_len=1)\na ~0.995 (block_len=300)")

ax = axes[1, 1]
ax.plot(bl, cov_t, "o-", color="#1f77b4", label="TUPAC")
ax.plot(bl, cov_tuc, "^-", color="#7f7f7f", label="TUC")
ax.plot(bl, cov_s, "s-", color="#2ca02c", label="statico")
ax.axhline(1 - 0.1 / 12, color="k", ls=":", lw=1, label="target implicito")
ax.set_xscale("log")
ax.set_ylim(0.95, 1.005)
ax.set_xlabel("block_len")
ax.set_ylabel("copertura empirica")
ax.set_title("Nessun degrado: la copertura resta alta o\nsale al crescere della sola dipendenza")
ax.legend(fontsize=8)

fig.suptitle("§17 — Dipendenza pura a marginale fissata (block-bootstrap, n_peds=50 ovunque, nessuno shift)", fontsize=11)
fig.tight_layout(rect=[0, 0, 1, 0.95])
fig.savefig("figures/pure_dependency_sweep.png", dpi=140)
print("salvato figures/pure_dependency_sweep.png")
