"""Missione A->B uniciclo NMPC + vincolo rigido TUPAC (§6 spec_mpc_unicycle.md).
results/mpc_ab_mission_threaded_summary.json, results/mpc_ab_mission_threaded_log.npz
-> figures/mpc_ab_mission.png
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
from matplotlib.patches import Ellipse   # noqa: E402

summary = json.load(open("results/mpc_ab_mission_threaded_summary.json"))
d = np.load("results/mpc_ab_mission_threaded_log.npz", allow_pickle=True)
t, robot_xy = d["t"], d["robot_xy"]
min_real_dist, status = d["min_real_dist"], d["status"]
frames = [f for f in d["frames"] if f["status"] != "warmup"]   # solo fase di guida
snapshots = ([f for f in frames if f["step"] % 10 == 0]
             + [f for f in frames if f["obstacles"]][:6])
snapshots.sort(key=lambda f: f["step"])

fig, axes = plt.subplots(1, 2, figsize=(14, 6))

# --- pannello 1: mappa della missione ---
ax = axes[0]
S = 18.0
ax.add_patch(plt.Rectangle((0, 0), S, S, fill=False, edgecolor="k", lw=1))
ax.plot(*summary["A"], "s", color="#2ca02c", ms=10, label="A (partenza)")
ax.plot(*summary["B"], "*", color="#d62728", ms=16, label="B (obiettivo)")
ax.plot(robot_xy[:, 0], robot_xy[:, 1], "-", color="#1f77b4", lw=2, label="traiettoria robot")

n_snap = len(snapshots)
for si, snap in enumerate(snapshots):
    alpha_p = 0.15 + 0.55 * si / max(n_snap - 1, 1)
    ax.scatter(snap["ped_xy"][:, 0], snap["ped_xy"][:, 1], s=18, color="#7f7f7f", alpha=alpha_p)
    q1_snap = snap["q_by_k"][0]   # q_tupac(k=1) ATTUALE in quel ciclo (aggiornato online)
    for obs in snap["obstacles"]:
        mu, Sigma = obs["mu"][0], obs["Sigma"][0]
        vals, vecs = np.linalg.eigh(Sigma)
        vals = np.clip(vals, 1e-9, None)
        q1 = q1_snap
        angle = np.degrees(np.arctan2(vecs[1, 0], vecs[0, 0]))
        e = Ellipse(mu, width=2 * q1 * np.sqrt(vals[0]), height=2 * q1 * np.sqrt(vals[1]),
                    angle=angle, fill=True, facecolor="#ff7f0e", alpha=0.08, edgecolor="#ff7f0e", lw=0.5)
        ax.add_patch(e)
ax.scatter([], [], s=18, color="#7f7f7f", label="pedoni (istanti campionati)")
ax.add_patch(Ellipse((-5, -5), 0.1, 0.1, facecolor="#ff7f0e", alpha=0.3, edgecolor="#ff7f0e",
                      label="ellisse rigida TUPAC, offset k=1"))
ax.set_xlim(-1, S + 1)
ax.set_ylim(-1, S + 1)
ax.set_aspect("equal")
ax.set_xlabel("x [m]")
ax.set_ylabel("y [m]")
ax.set_title(f"Missione A→B, campo aperto {S:.0f}×{S:.0f} m, {summary['n_peds_scene']} pedoni\n"
             f"esito: {'raggiunto' if summary['reached_goal'] else 'NON raggiunto'} "
             f"in {summary['mission_time_s']:.1f}s ({summary['n_steps']} cicli)")
ax.legend(fontsize=8, loc="lower right")

# --- pannello 2: distanza reale e stato del vincolo nel tempo ---
ax = axes[1]
ax.plot(t, min_real_dist, "-", color="#1f77b4", lw=1.8, label="dist. euclidea reale min. robot-pedoni")
ax.axhline(0.3 + 0.0, color="k", ls=":", lw=1, label="raggio corpo pedone (0.3 m)")
colors = {"optimal": "#2ca02c", "fallback_stop": "#ff7f0e", "infeasible": "#d62728"}
for st, c in colors.items():
    mask = status == st
    if mask.any():
        ax.scatter(t[mask], min_real_dist[mask], s=26, color=c, zorder=3,
                    label=f"stato={st} (n={mask.sum()})")
ax.set_xlabel("tempo missione [s]")
ax.set_ylabel("distanza euclidea reale minima [m]")
ax.set_title("Distanza reale robot-pedoni e stato del vincolo rigido ad ogni ciclo\n"
             f"ottimo {summary['frac_optimal']*100:.0f}% · infeasible genuino {summary['frac_infeasible']*100:.0f}% "
             f"(nessuna azione soddisfa il vincolo quel ciclo)")
ax.legend(fontsize=8)

fig.suptitle("MPC uniciclo con vincolo rigido sull'area calibrata TUPAC dei pedoni (aggiornato online durante la missione)",
             fontsize=11)
fig.tight_layout(rect=[0, 0, 1, 0.94])
fig.savefig("figures/mpc_ab_mission.png", dpi=140)
print("salvato figures/mpc_ab_mission.png")
