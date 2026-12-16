"""Variante "lenta, traiettoria intera" della demo animata (richiesta
esplicita: "fallo piu' lento e fai vedere tutta la traiettoria"): tutti i 39
cicli della missione (non solo la finestra attorno ai cicli infeasible),
inquadratura sull'intero campo 18x18 (non zoomata), riproduzione rallentata
e i cicli infeasible restano a schermo piu' a lungo con banner/bordo rosso
(stessa idea di live_mpc_unicycle_infeasible_focus.py). Nessuna nuova
simulazione: stessi dati di results/mpc_ab_mission_threaded_log.npz.
-> figures/mpc_ab_mission_full_slow.gif
"""
import os
import sys
import json
import numpy as np
import imageio.v2 as imageio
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

STATUS_COLOR = {"optimal": "#2ca02c", "fallback_stop": "#ff7f0e", "infeasible": "#d62728",
                 "warmup": "#888888"}
STATUS_LABEL = {"optimal": "ottimo (vincolo rigido soddisfatto)",
                 "fallback_stop": "arresto di sicurezza (vincolo soddisfatto fermo)",
                 "infeasible": "INFEASIBLE — nessuna azione soddisfa il vincolo",
                 "warmup": "warm-up: pedoni in moto, robot fermo in A (accumulo storico predittore)"}

DUR_WARMUP = 0.35      # secondi per frame di warm-up (robot fermo)
DUR_NORMAL = 0.6      # secondi per frame normale (rallentato rispetto a 1/5=0.2s della prima gif)
DUR_INFEASIBLE = 2.2    # secondi per ciascun ciclo infeasible (fermo immagine ben visibile)
S = 18.0
TRAIL = 5


def frame_duration(status):
    if status == "infeasible":
        return DUR_INFEASIBLE
    if status == "warmup":
        return DUR_WARMUP
    return DUR_NORMAL


def main():
    summary = json.load(open(os.path.join(ROOT, "results/mpc_ab_mission_threaded_summary.json")))
    d = np.load(os.path.join(ROOT, "results/mpc_ab_mission_threaded_log.npz"), allow_pickle=True)
    frames = list(d["frames"])
    n_drive = sum(1 for f in frames if f["status"] != "warmup")
    q_tupac_warmstart_by_k = d["q_tupac_warmstart_by_k"]
    N_mpc = len(q_tupac_warmstart_by_k)
    A, B = np.array(summary["A"]), np.array(summary["B"])
    cmap = plt.get_cmap("Reds")

    fig, ax = plt.subplots(figsize=(7.4, 7.4))

    def draw(i):
        fr = frames[i]
        ax.clear()
        ax.add_patch(plt.Rectangle((0, 0), S, S, fill=False, edgecolor="k", lw=1))
        ax.plot(*A, "s", color="#2ca02c", ms=9, label="A")
        ax.plot(*B, "*", color="#d62728", ms=15, label="B")

        # traiettoria robot fin qui (intera missione, non solo la finestra)
        past_xy = np.array([f["robot_xy"] for f in frames[:i + 1]])
        ax.plot(past_xy[:, 0], past_xy[:, 1], "-", color="#1f77b4", lw=1.8, alpha=0.85)

        for j in range(max(0, i - TRAIL), i + 1):
            fade = 0.15 + 0.6 * (j - max(0, i - TRAIL)) / max(1, min(i, TRAIL))
            ax.scatter(frames[j]["ped_xy"][:, 0], frames[j]["ped_xy"][:, 1],
                       s=20, color="#7f8c8d", alpha=fade)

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

        rx, ry = fr["robot_xy"]
        th = fr["robot_theta"]
        L = 0.55
        tri = np.array([[L, 0], [-L * 0.6, L * 0.55], [-L * 0.6, -L * 0.55]])
        rot = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
        tri = (tri @ rot.T) + np.array([rx, ry])
        ax.add_patch(plt.Polygon(tri, closed=True, facecolor=STATUS_COLOR[fr["status"]],
                                  edgecolor="k", lw=0.7, zorder=6))

        ax.set_xlim(-1, S + 1)
        ax.set_ylim(-1, S + 1)
        ax.set_aspect("equal")
        ax.set_xlabel("x [m]")
        ax.set_ylabel("y [m]")
        ax.legend(loc="lower left", fontsize=7.5)

        is_infeasible = fr["status"] == "infeasible"
        for spine in ax.spines.values():
            spine.set_edgecolor(STATUS_COLOR[fr["status"]])
            spine.set_linewidth(5 if is_infeasible else 1.2)
        ciclo_str = (f"warm-up, t{fr['step']}" if fr["status"] == "warmup"
                     else f"ciclo {fr['step']+1}/{n_drive}")
        ax.set_title(f"Missione A→B online — t={fr['t']:.1f}s ({ciclo_str}) · "
                     f"dist. reale min. pedoni: {fr['min_real_dist']:.2f} m", fontsize=9.5)
        if is_infeasible:
            ax.text(0.5, 1.10, "VINCOLO RIGIDO NON SODDISFACIBILE\n"
                                 "(nessuna sequenza di comandi tiene il robot fuori\n"
                                 "da TUTTE le ellissi TUPAC in TUTTO l'orizzonte)",
                     transform=ax.transAxes, ha="center", va="bottom", fontsize=10,
                     color="white", fontweight="bold",
                     bbox=dict(fc=STATUS_COLOR["infeasible"], ec="none", pad=6))
        else:
            ax.text(0.5, 1.05, STATUS_LABEL[fr["status"]], transform=ax.transAxes,
                     ha="center", va="bottom", fontsize=9.5, color=STATUS_COLOR[fr["status"]])
        fig.tight_layout(rect=[0, 0, 1, 0.90])

    print(f"rendo {len(frames)} frame (traiettoria intera, rallentata)...")
    images, durations = [], []
    for i, fr in enumerate(frames):
        draw(i)
        fig.canvas.draw()
        buf = np.asarray(fig.canvas.buffer_rgba())
        images.append(buf[:, :, :3].copy())
        durations.append(frame_duration(fr["status"]))
    # ultimo frame (arrivo a B) tenuto un po' di piu'
    durations[-1] = max(durations[-1], 2.0)
    plt.close(fig)

    # imageio.mimsave ignora silenziosamente la lista "duration" con questa
    # versione della libreria (verificato leggendo le durate scritte nel gif
    # con PIL: 0/None per ogni frame). Corretto salvando con PIL diretto, che
    # rispetta la lista di durate per-frame in millisecondi.
    out = os.path.join(ROOT, "figures/mpc_ab_mission_full_slow.gif")
    pil_frames = [Image.fromarray(im) for im in images]
    durations_ms = [int(round(s * 1000)) for s in durations]
    pil_frames[0].save(out, save_all=True, append_images=pil_frames[1:],
                        duration=durations_ms, loop=0)
    print(f"salvato {out} ({len(images)} frame, durata totale {sum(durations):.1f}s)")


if __name__ == "__main__":
    main()
