"""Evoluzione online di q_tupac(k) durante la missione (richiesta esplicita:
"fai l'aggiornamento online di q, usa TUPAC non quello statico") — mostra che
il quantile non resta congelato al valore di warm start ma viene ricalcolato
ad ogni evento di calibrazione maturato (bisect.insort + ricalcolo KL-
Bernoulli, stessa formula di calibration/online_loop.py::run_online).
results/mpc_ab_mission_threaded_log.npz -> figures/mpc_q_online_evolution.png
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

summary = json.load(open("results/mpc_ab_mission_threaded_summary.json"))
d = np.load("results/mpc_ab_mission_threaded_log.npz", allow_pickle=True)
q_evo = list(d["q_evolution"])
t = np.array([e["t"] for e in q_evo])
ks = sorted(int(k) for k in q_evo[0]["q"].keys())
n_scored = np.array([e["n_scored_cum"] for e in q_evo])
n_censored = np.array([e["n_censored_cum"] for e in q_evo])

fig, axes = plt.subplots(1, 2, figsize=(13, 5))

ax = axes[0]
cmap = plt.get_cmap("viridis")
for i, k in enumerate(ks):
    q_series = np.array([e["q"][str(k)] for e in q_evo])
    ax.plot(t, q_series, "-", color=cmap(i / max(len(ks) - 1, 1)), lw=1.6, label=f"k={k}")
    ax.axhline(summary["q_tupac_warmstart"][str(k)], color=cmap(i / max(len(ks) - 1, 1)),
               ls=":", lw=0.8, alpha=0.6)
ax.axvline(0, color="k", ls="--", lw=1, alpha=0.5)
ax.set_xlabel("tempo missione [s] (t<0 = warm-up)")
ax.set_ylabel("q_tupac(k) corrente (unità di Mahalanobis)")
ax.set_title("q_tupac(k) aggiornato online durante la missione\n"
             "(tratteggio = valore di warm start, s=n0, invariato)")
ax.legend(fontsize=8, ncol=2)

ax = axes[1]
ax.plot(t, n_scored, "-", color="#1f77b4", lw=1.8, label="eventi maturati e usati (scored)")
ax.plot(t, n_censored, "-", color="#d62728", lw=1.4, label="eventi censurati (pedone rigenerato prima)")
ax.axvline(0, color="k", ls="--", lw=1, alpha=0.5)
ax.set_xlabel("tempo missione [s] (t<0 = warm-up)")
ax.set_ylabel("conteggio cumulativo")
ax.set_title(f"Eventi di calibrazione online cumulativi\n"
             f"totale: {summary['n_online_calibration_scored']} scored, "
             f"{summary['n_online_calibration_censored']} censurati")
ax.legend(fontsize=8)

fig.suptitle("Aggiornamento online del quantile TUPAC durante la missione A→B "
             f"(n0={summary['n0_dcal']}, pool grande ⇒ variazione modesta ma reale in una sola missione)",
             fontsize=10.5)
fig.tight_layout(rect=[0, 0, 1, 0.93])
fig.savefig("figures/mpc_q_online_evolution.png", dpi=140)
print("salvato figures/mpc_q_online_evolution.png")
