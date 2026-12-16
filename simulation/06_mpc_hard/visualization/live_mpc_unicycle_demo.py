"""Demo animata online della missione A->B (richiesta esplicita utente,
"animazione online... il robot che si muove in mezzo ai pedoni"): stessa
missione di experiment/mpc_ab_mission.py (nessuna nuova simulazione qui,
solo rendering), un frame per ciclo di controllo (dt=0.4s). Mostra il robot
(triangolo orientato), i pedoni SFM (pallini + scia breve) e, per ogni
pedone trattato come vincolo, il "cono" di ellissi TUPAC k=1..N_mpc lungo la
sua traiettoria predetta — stesso stile grafico di
visualization/live_open_field_demo.py.
results/mpc_ab_mission_threaded_log.npz, results/mpc_ab_mission_threaded_summary.json
-> figures/mpc_ab_mission_live.gif
"""
import os
import sys
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt                 # noqa: E402
import matplotlib.animation as animation          # noqa: E402
import matplotlib.cm as cm                          # noqa: E402

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
os.makedirs(os.path.join(ROOT, "figures"), exist_ok=True)
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")))
import percorsi  # noqa: E402  (librerie condivise, configurazione, modelli)
from ellipse import covariance_ellipse_patch   # noqa: E402

STATUS_COLOR = {"optimal": "#2ca02c", "fallback_stop": "#ff7f0e", "infeasible": "#d62728",
                 "warmup": "#888888"}
STATUS_LABEL = {"optimal": "ottimo (vincolo rigido soddisfatto)",
                 "fallback_stop": "arresto di sicurezza (vincolo soddisfatto fermo)",
                 "infeasible": "INFEASIBLE (nessuna azione soddisfa il vincolo)",
                 "warmup": "warm-up: pedoni in moto, robot fermo in A (accumulo storico predittore)"}


def main():
    summary = json.load(open(os.path.join(ROOT, "results/mpc_ab_mission_threaded_summary.json")))
    d = np.load(os.path.join(ROOT, "results/mpc_ab_mission_threaded_log.npz"), allow_pickle=True)
    frames = list(d["frames"])
    n_drive = sum(1 for f in frames if f["status"] != "warmup")
    q_tupac_warmstart_by_k = d["q_tupac_warmstart_by_k"]
    N_mpc = len(q_tupac_warmstart_by_k)
    S = 18.0
    A, B = np.array(summary["A"]), np.array(summary["B"])
    TRAIL = 5
    cmap = plt.get_cmap("Reds")

    fig, ax = plt.subplots(figsize=(7.2, 7.2))

    def draw(fi):
        ax.clear()
        fr = frames[fi]
        ax.add_patch(plt.Rectangle((0, 0), S, S, fill=False, edgecolor="k", lw=1))
        ax.plot(*A, "s", color="#2ca02c", ms=9, label="A")
        ax.plot(*B, "*", color="#d62728", ms=15, label="B")

        # traiettoria robot fin qui
        past_xy = np.array([f["robot_xy"] for f in frames[:fi + 1]])
        ax.plot(past_xy[:, 0], past_xy[:, 1], "-", color="#1f77b4", lw=1.6, alpha=0.7)

        # scie pedoni (ultimi TRAIL frame, stesso indice = stesso "slot" nella scena)
        for j in range(max(0, fi - TRAIL), fi + 1):
            fade = 0.15 + 0.6 * (j - max(0, fi - TRAIL)) / max(1, min(fi, TRAIL))
            ax.scatter(frames[j]["ped_xy"][:, 0], frames[j]["ped_xy"][:, 1],
                       s=16, color="#7f8c8d", alpha=fade * 0.8)

        # cono di ellissi TUPAC per gli ostacoli attivi in questo frame
        for obs in fr["obstacles"]:
            mu_path, Sigma_path = obs["mu"], obs["Sigma"]
            ax.plot(mu_path[:, 0], mu_path[:, 1], "--", color="#d62728", lw=1.1, alpha=0.6)
            for k in range(N_mpc):
                qk = fr["q_by_k"][k]
                if not np.isfinite(qk):
                    continue
                e = covariance_ellipse_patch(mu_path[k], Sigma_path[k], r=qk,
                                              fc=cmap(0.25 + 0.55 * k / N_mpc), alpha=0.09,
                                              ec=cmap(0.4 + 0.5 * k / N_mpc), lw=0.5)
                ax.add_patch(e)

        # robot: triangolino orientato
        rx, ry = fr["robot_xy"]
        th = fr["robot_theta"]
        L = 0.55
        tri = np.array([[L, 0], [-L * 0.6, L * 0.55], [-L * 0.6, -L * 0.55]])
        rot = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
        tri = (tri @ rot.T) + np.array([rx, ry])
        ax.add_patch(plt.Polygon(tri, closed=True, facecolor=STATUS_COLOR[fr["status"]],
                                  edgecolor="k", lw=0.6, zorder=6))

        ax.set_xlim(-1, S + 1)
        ax.set_ylim(-1, S + 1)
        ax.set_aspect("equal")
        ax.set_xlabel("x [m]")
        ax.set_ylabel("y [m]")
        ax.legend(loc="lower left", fontsize=7.5)
        ciclo_str = (f"warm-up, {fr['step']}" if fr["status"] == "warmup"
                     else f"ciclo {fr['step']+1}/{n_drive}")
        ax.set_title(f"Missione A→B online — t={fr['t']:.1f}s ({ciclo_str})\n"
                     f"stato: {STATUS_LABEL[fr['status']]} · dist. reale min. pedoni: {fr['min_real_dist']:.2f} m",
                     fontsize=9.5, color=STATUS_COLOR[fr["status"]])
        fig.tight_layout()

    print(f"rendo {len(frames)} frame...")
    ani = animation.FuncAnimation(fig, draw, frames=len(frames), interval=1000 / 5)
    out = os.path.join(ROOT, "figures/mpc_ab_mission_live.gif")
    ani.save(out, writer=animation.PillowWriter(fps=5))
    plt.close(fig)
    print("salvato", out)


if __name__ == "__main__":
    main()
