"""Confronto diretto, stessa scena/seed: controllo a vincolo rigido
(results/mpc_ab_mission_threaded_log.npz) vs controllo a costo pedonale
soft (gaussiane ad area costante, results/mpc_ab_mission_soft_log.npz).
Codice NUOVO (non modifica plot_mpc_ab_mission.py). -> figures/mpc_soft_vs_hard.png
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

hard = json.load(open("../06_mpc_hard/results/mpc_ab_mission_threaded_summary.json"))
soft = json.load(open("results/mpc_ab_mission_soft_summary.json"))
dh = np.load("../06_mpc_hard/results/mpc_ab_mission_threaded_log.npz", allow_pickle=True)
ds = np.load("results/mpc_ab_mission_soft_log.npz", allow_pickle=True)

fig, axes = plt.subplots(1, 3, figsize=(17, 5.5))

for ax, d, title, key in [(axes[0], dh, "vincolo RIGIDO", "threaded"),
                            (axes[1], ds, "costo SOFT (gaussiane area costante)", "soft")]:
    frames = [f for f in d["frames"] if f["status"] != "warmup"]
    ax.add_patch(plt.Rectangle((0, 0), 18, 18, fill=False, edgecolor="k", lw=1))
    ax.plot(1, 1, "s", color="#2ca02c", ms=9, label="A")
    ax.plot(17, 17, "*", color="#d62728", ms=15, label="B")
    xy = np.array([f["robot_xy"] for f in frames])
    ax.plot(xy[:, 0], xy[:, 1], "-", color="#1f77b4", lw=1.8)
    last = frames[-1]
    ax.scatter(last["ped_xy"][:, 0], last["ped_xy"][:, 1], s=22, color="#7f8c8d", alpha=0.6,
               label="pedoni (ultimo frame)")
    ax.set_xlim(-1, 19); ax.set_ylim(-1, 19); ax.set_aspect("equal")
    ax.set_title(f"{title}\n{len(frames)} cicli, {len(frames)*0.4:.1f}s")
    ax.legend(fontsize=8, loc="lower right")

ax = axes[2]
th, ts = dh["min_real_dist"], ds["min_real_dist"]
ax.plot(np.arange(len(th)) * 0.4, th, "-", color="#d62728", lw=1.6, label=f"rigido (min={th.min():.2f}m)")
ax.plot(np.arange(len(ts)) * 0.4, ts, "-", color="#2ca02c", lw=1.6, label=f"soft (min={ts.min():.2f}m)")
ax.axhline(0.3, color="k", ls=":", lw=1, alpha=0.5, label="raggio corpo pedone (0.3m)")
ax.set_xlabel("tempo missione [s]")
ax.set_ylabel("distanza reale minima robot-pedoni [m]")
ax.set_title("Distanza reale nel tempo")
ax.legend(fontsize=8)

fig.suptitle(f"Stessa scena/seed — rigido: {hard['n_steps']} cicli, dist.min {hard['min_real_dist_overall']:.2f}m "
             f"— soft (lambda={soft['lambda']:.0f}): {soft['n_steps']} cicli, dist.min {soft['min_real_dist_overall']:.2f}m",
             fontsize=10.5)
fig.tight_layout(rect=[0, 0, 1, 0.93])
fig.savefig("figures/mpc_soft_vs_hard.png", dpi=140)
print("salvato figures/mpc_soft_vs_hard.png")
