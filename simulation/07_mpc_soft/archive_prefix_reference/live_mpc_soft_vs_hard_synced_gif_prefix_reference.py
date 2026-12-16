"""Le due evoluzioni (vincolo rigido vs costo soft) nello STESSO grafico,
side-by-side, sincronizzate ciclo per ciclo (richiesta esplicita: "mettile
nel solito grafico sincronizzate") — stessa scena/seed=777, stesso stile di
visualization/live_mpc_soft_vs_hard_gif.py (di cui riusa la logica di
disegno, NON la duplica: importa draw_panel invece di riscriverla).
Le due missioni hanno lunghezze diverse (52 vs 54 frame, warm-up+guida):
quella piu' corta si ferma e resta ferma (frame congelato, bordo
tratteggiato "arrivato/fermo") finche' l'altra non finisce, cosi' il
confronto resta sincronizzato sul tempo reale invece che tagliato alla
missione piu' corta.
-> figures/mpc_soft_vs_hard_evolution_prefix.gif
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
BETA = 1.0
DUR_NORMAL = 0.45
DUR_WARMUP = 0.15
DUR_SPECIAL = 1.3

STATUS_COLOR_HARD = {"optimal": "#2ca02c", "fallback_stop": "#ff7f0e",
                       "infeasible": "#d62728", "warmup": "#888888"}
STATUS_LABEL_HARD = {"optimal": "ottimo", "fallback_stop": "arresto sicurezza",
                       "infeasible": "INFEASIBLE", "warmup": "warm-up"}
STATUS_COLOR_SOFT = {"optimal": "#2ca02c", "suboptimal": "#ff7f0e", "warmup": "#888888"}
STATUS_LABEL_SOFT = {"optimal": "costo soft minimizzato", "suboptimal": "non converso del tutto",
                       "warmup": "warm-up"}


def draw_panel(ax, frames, i_show, A, B, title, status_color, status_label,
                ellipse_r, cmap, frozen):
    """i_show: indice del frame da disegnare (clampato all'ultimo se la
    missione e' gia' finita: frozen=True in quel caso)."""
    i = min(i_show, len(frames) - 1)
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
                   s=18, color="#7f8c8d", alpha=fade)

    if not frozen:
        for obs in fr["obstacles"]:
            mu_path, Sigma_path = obs["mu"], obs["Sigma"]
            N_mpc = len(mu_path)
            ax.plot(mu_path[:, 0], mu_path[:, 1], "--", color="#d62728", lw=1.0, alpha=0.6)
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
    color = "#9467bd" if frozen else status_color[fr["status"]]
    ax.add_patch(plt.Polygon(tri, closed=True, facecolor=color, edgecolor="k", lw=0.7, zorder=6))

    ax.set_xlim(-1, S + 1); ax.set_ylim(-1, S + 1); ax.set_aspect("equal")
    ax.set_xlabel("x [m]"); ax.set_ylabel("y [m]")
    ax.legend(loc="lower left", fontsize=7)

    border_style = "--" if frozen else "-"
    is_special = (not frozen) and fr["status"] == "infeasible"
    for spine in ax.spines.values():
        spine.set_edgecolor("#9467bd" if frozen else status_color[fr["status"]])
        spine.set_linewidth(5 if is_special else 1.2)
        spine.set_linestyle(border_style)

    ciclo_str = "ARRIVATO — in attesa dell'altra missione" if frozen else \
        (f"warm-up, t{fr['step']}" if fr["status"] == "warmup" else f"ciclo {fr['step']+1}")
    ax.set_title(f"{title} — {ciclo_str}\ndist. reale min.: {fr['min_real_dist']:.2f} m", fontsize=9)
    lbl = "arrivato, fermo" if frozen else status_label[fr["status"]]
    lblcol = "#9467bd" if frozen else status_color[fr["status"]]
    ax.text(0.5, 1.10, lbl, transform=ax.transAxes, ha="center", va="bottom",
             fontsize=9, color=lblcol)


def main():
    hard_summary = json.load(open(os.path.join(percorsi.SIM, "06_mpc_hard/results/mpc_ab_mission_threaded_summary.json")))
    soft_summary = json.load(open(os.path.join(ROOT, "results/mpc_ab_mission_soft_prefix_summary.json")))
    dh = np.load(os.path.join(percorsi.SIM, "06_mpc_hard/results/mpc_ab_mission_threaded_log.npz"), allow_pickle=True)
    ds = np.load(os.path.join(ROOT, "results/mpc_ab_mission_soft_prefix_log.npz"), allow_pickle=True)
    frames_h = list(dh["frames"])
    frames_s = list(ds["frames"])
    A, B = np.array(hard_summary["A"]), np.array(hard_summary["B"])
    cmap = plt.get_cmap("Reds")

    n_total = max(len(frames_h), len(frames_s))
    fig, axes = plt.subplots(1, 2, figsize=(13.6, 7.0))

    print(f"rendo {n_total} frame sincronizzati (rigido: {len(frames_h)}, soft: {len(frames_s)})...")
    images, durations = [], []
    for i in range(n_total):
        frozen_h = i >= len(frames_h)
        frozen_s = i >= len(frames_s)
        draw_panel(axes[0], frames_h, i, A, B, "VINCOLO RIGIDO", STATUS_COLOR_HARD,
                    STATUS_LABEL_HARD, ellipse_r=lambda fr, k: fr["q_by_k"][k],
                    cmap=cmap, frozen=frozen_h)
        draw_panel(axes[1], frames_s, i, A, B, "COSTO SOFT PRE-fix (bug §8.1)", STATUS_COLOR_SOFT,
                    STATUS_LABEL_SOFT, ellipse_r=lambda fr, k: BETA,
                    cmap=cmap, frozen=frozen_s)
        fig.suptitle(f"Stessa scena/seed=777 — sincronizzato ciclo per ciclo "
                     f"(rigido: {len(frames_h)} frame · soft: {len(frames_s)} frame)", fontsize=10.5)
        fig.tight_layout(rect=[0, 0, 1, 0.93])
        fig.canvas.draw()
        buf = np.asarray(fig.canvas.buffer_rgba())
        images.append(buf[:, :, :3].copy())

        fr_h = frames_h[min(i, len(frames_h) - 1)]
        fr_s = frames_s[min(i, len(frames_s) - 1)]
        both_normal = fr_h["status"] != "warmup" and fr_s["status"] != "warmup"
        special = (not frozen_h and fr_h["status"] == "infeasible")
        if special:
            durations.append(DUR_SPECIAL)
        elif not both_normal and not (frozen_h or frozen_s):
            durations.append(DUR_WARMUP)
        else:
            durations.append(DUR_NORMAL)
    durations[-1] = max(durations[-1], 1.2)
    plt.close(fig)

    out = os.path.join(ROOT, "figures/mpc_soft_vs_hard_evolution_prefix.gif")
    pil_frames = [Image.fromarray(im) for im in images]
    durations_ms = [int(round(s * 1000)) for s in durations]
    pil_frames[0].save(out, save_all=True, append_images=pil_frames[1:],
                        duration=durations_ms, loop=0)
    print(f"salvato {out} ({len(images)} frame, durata totale {sum(durations):.1f}s)")


if __name__ == "__main__":
    main()
