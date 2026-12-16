"""Due GIF separate, stesso stile/velocita', per confrontare l'evoluzione
della traiettoria dei due controllori sulla STESSA scena/seed=777 (richiesta
esplicita: "due gif... metti a confronto i due metodi, sull'evoluzione
della traiettoria"): vincolo rigido (results/mpc_ab_mission_threaded_log.npz)
e costo soft a gaussiane ad area costante (results/mpc_ab_mission_soft_log.npz,
lambda=1500). Codice NUOVO — non modifica gli script di visualizzazione
esistenti (live_mpc_unicycle_full_slow.py resta per la sua gif originale).

Nota sull'ellisse disegnata per il soft: nei frame salvati da
mpc_ab_mission_soft.py, obs["Sigma"] e' gia' la covarianza SCALATA
Sigma_jk=(q_k/beta)^2*Sigma_hat_jk (mpc/pedestrian_cost.py) — il contorno a
raggio r=beta di QUESTA covarianza coincide esattamente con l'ellisse
TUPAC (raggio q_k su Sigma_hat, stesso confine fisico del vincolo rigido,
verificabile algebricamente: (p-mu)^T Sigma_jk^-1 (p-mu)=beta^2 equivale a
(p-mu)^T Sigma_hat^-1 (p-mu)=q_k^2). Si usa quindi r=BETA (costante, non
q_by_k) per il pannello soft, cosi' le due gif mostrano lo STESSO confine
fisico — il rigido lo impone come vincolo, il soft lo usa come riferimento
di scala del costo, non come limite.
-> figures/mpc_ab_mission_hard_evolution.gif, figures/mpc_ab_mission_soft_evolution.gif
"""
import os
import sys
import json
import numpy as np
from PIL import Image
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt   # noqa: E402
import matplotlib.cm as cm          # noqa: E402

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
os.makedirs(os.path.join(ROOT, "figures"), exist_ok=True)
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")))
import percorsi  # noqa: E402  (librerie condivise, configurazione, modelli)
from ellipse import covariance_ellipse_patch   # noqa: E402

S = 18.0
TRAIL = 5
BETA = 1.0   # stesso valore usato in experiment/mpc_ab_mission_soft.py


def frame_duration(status, dur_normal, dur_warmup, dur_special):
    if status in ("infeasible",):
        return dur_special
    if status == "warmup":
        return dur_warmup
    return dur_normal


def make_gif(log_path, summary_path, out_path, title, status_color, status_label,
              ellipse_r, dur_normal=0.9, dur_warmup=0.3, dur_special=2.5):
    summary = json.load(open(summary_path))
    d = np.load(log_path, allow_pickle=True)
    frames = list(d["frames"])
    n_drive = sum(1 for f in frames if f["status"] != "warmup")
    A, B = np.array(summary["A"]), np.array(summary["B"])
    cmap = plt.get_cmap("Reds")

    fig, ax = plt.subplots(figsize=(7.2, 7.2))

    def draw(i):
        fr = frames[i]
        ax.clear()
        ax.add_patch(plt.Rectangle((0, 0), S, S, fill=False, edgecolor="k", lw=1))
        ax.plot(*A, "s", color="#2ca02c", ms=9, label="A")
        ax.plot(*B, "*", color="#d62728", ms=15, label="B")

        past_xy = np.array([f["robot_xy"] for f in frames[:i + 1]])
        ax.plot(past_xy[:, 0], past_xy[:, 1], "-", color="#1f77b4", lw=1.9, alpha=0.9)

        for j in range(max(0, i - TRAIL), i + 1):
            fade = 0.15 + 0.6 * (j - max(0, i - TRAIL)) / max(1, min(i, TRAIL))
            ax.scatter(frames[j]["ped_xy"][:, 0], frames[j]["ped_xy"][:, 1],
                       s=20, color="#7f8c8d", alpha=fade)

        N_mpc = None
        for obs in fr["obstacles"]:
            mu_path, Sigma_path = obs["mu"], obs["Sigma"]
            N_mpc = len(mu_path)
            ax.plot(mu_path[:, 0], mu_path[:, 1], "--", color="#d62728", lw=1.1, alpha=0.6)
            for k in range(N_mpc):
                r = ellipse_r(fr, k)
                if r is None or not np.isfinite(r):
                    continue
                e = covariance_ellipse_patch(mu_path[k], Sigma_path[k], r=r,
                                              fc=cmap(0.25 + 0.55 * k / N_mpc), alpha=0.09,
                                              ec=cmap(0.4 + 0.5 * k / N_mpc), lw=0.5)
                ax.add_patch(e)

        rx, ry = fr["robot_xy"]
        th = fr["robot_theta"]
        L = 0.55
        tri = np.array([[L, 0], [-L * 0.6, L * 0.55], [-L * 0.6, -L * 0.55]])
        rot = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
        tri = (tri @ rot.T) + np.array([rx, ry])
        ax.add_patch(plt.Polygon(tri, closed=True, facecolor=status_color[fr["status"]],
                                  edgecolor="k", lw=0.7, zorder=6))

        ax.set_xlim(-1, S + 1)
        ax.set_ylim(-1, S + 1)
        ax.set_aspect("equal")
        ax.set_xlabel("x [m]")
        ax.set_ylabel("y [m]")
        ax.legend(loc="lower left", fontsize=7.5)

        is_special = fr["status"] == "infeasible"
        for spine in ax.spines.values():
            spine.set_edgecolor(status_color[fr["status"]])
            spine.set_linewidth(5 if is_special else 1.2)
        ciclo_str = (f"warm-up, t{fr['step']}" if fr["status"] == "warmup"
                     else f"ciclo {fr['step']+1}/{n_drive}")
        ax.set_title(f"{title} — t={fr['t']:.1f}s ({ciclo_str}) · "
                     f"dist. reale min. pedoni: {fr['min_real_dist']:.2f} m", fontsize=9.5)
        ax.text(0.5, 1.05, status_label[fr["status"]], transform=ax.transAxes,
                 ha="center", va="bottom", fontsize=9.5, color=status_color[fr["status"]])
        fig.tight_layout(rect=[0, 0, 1, 0.90])

    print(f"{out_path}: rendo {len(frames)} frame...")
    images, durations = [], []
    for i, fr in enumerate(frames):
        draw(i)
        fig.canvas.draw()
        buf = np.asarray(fig.canvas.buffer_rgba())
        images.append(buf[:, :, :3].copy())
        durations.append(frame_duration(fr["status"], dur_normal, dur_warmup, dur_special))
    durations[-1] = max(durations[-1], 1.0)
    plt.close(fig)

    pil_frames = [Image.fromarray(im) for im in images]
    durations_ms = [int(round(s * 1000)) for s in durations]
    pil_frames[0].save(out_path, save_all=True, append_images=pil_frames[1:],
                        duration=durations_ms, loop=0)
    print(f"   salvato ({len(images)} frame, durata totale {sum(durations):.1f}s)")


def main():
    STATUS_COLOR_HARD = {"optimal": "#2ca02c", "fallback_stop": "#ff7f0e",
                           "infeasible": "#d62728", "warmup": "#888888"}
    STATUS_LABEL_HARD = {"optimal": "ottimo (vincolo rigido soddisfatto)",
                           "fallback_stop": "arresto di sicurezza",
                           "infeasible": "INFEASIBLE — nessuna azione soddisfa il vincolo",
                           "warmup": "warm-up: robot fermo in A"}
    STATUS_COLOR_SOFT = {"optimal": "#2ca02c", "suboptimal": "#ff7f0e", "warmup": "#888888"}
    STATUS_LABEL_SOFT = {"optimal": "costo soft minimizzato (nessun vincolo — mai infeasible)",
                           "suboptimal": "solver non converso del tutto (comunque un'azione valida)",
                           "warmup": "warm-up: robot fermo in A"}

    make_gif(os.path.join(percorsi.SIM, "06_mpc_hard/results/mpc_ab_mission_threaded_log.npz"),
              os.path.join(percorsi.SIM, "06_mpc_hard/results/mpc_ab_mission_threaded_summary.json"),
              os.path.join(ROOT, "figures/mpc_ab_mission_hard_evolution.gif"),
              "VINCOLO RIGIDO", STATUS_COLOR_HARD, STATUS_LABEL_HARD,
              ellipse_r=lambda fr, k: fr["q_by_k"][k],
              dur_normal=0.45, dur_warmup=0.15, dur_special=1.3)

    make_gif(os.path.join(ROOT, "results/mpc_ab_mission_soft_log.npz"),
              os.path.join(ROOT, "results/mpc_ab_mission_soft_summary.json"),
              os.path.join(ROOT, "figures/mpc_ab_mission_soft_evolution.gif"),
              "COSTO SOFT (gaussiane area costante)", STATUS_COLOR_SOFT, STATUS_LABEL_SOFT,
              ellipse_r=lambda fr, k: BETA,
              dur_normal=0.45, dur_warmup=0.15, dur_special=1.3)


if __name__ == "__main__":
    main()
