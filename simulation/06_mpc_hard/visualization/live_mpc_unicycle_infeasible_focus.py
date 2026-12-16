"""Variante della demo animata (richiesta esplicita: "voglio una gif dove si
vede il ciclo infeasible") che isola la finestra attorno ai 3 cicli
`infeasible` della missione (step 11-13, t=4.4-5.2s, vedi
report_mpc_unicycle.md §2): stessa scena/dati di
experiment/mpc_ab_mission.py (nessuna nuova simulazione), ma:
  - inquadratura zoomata sulla zona di incontro invece dell'intero campo
    18x18 (piu' dettaglio sul robot circondato dalle ellissi);
  - riproduzione rallentata (fps piu' basso) e i 3 frame infeasible sono
    ripetuti piu' volte (fermo immagine) cosi' restano visibili anche
    scorrendo la gif a velocita' normale, non solo 1 frame su 39;
  - banner rosso esplicito "VINCOLO RIGIDO NON SODDISFACIBILE" sui frame
    infeasible.
results/mpc_ab_mission_threaded_log.npz -> figures/mpc_ab_mission_infeasible_focus.gif
"""
import os
import sys
import json
import numpy as np
import imageio.v2 as imageio
from PIL import Image
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt                 # noqa: E402
import matplotlib.cm as cm                          # noqa: E402

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
os.makedirs(os.path.join(ROOT, "figures"), exist_ok=True)
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")))
import percorsi  # noqa: E402  (librerie condivise, configurazione, modelli)
from ellipse import covariance_ellipse_patch   # noqa: E402

STATUS_COLOR = {"optimal": "#2ca02c", "fallback_stop": "#ff7f0e", "infeasible": "#d62728"}
STATUS_LABEL = {"optimal": "ottimo (vincolo rigido soddisfatto)",
                 "fallback_stop": "arresto di sicurezza (vincolo soddisfatto fermo)",
                 "infeasible": "INFEASIBLE — nessuna azione soddisfa il vincolo"}

PAD = 6   # frame di margine prima/dopo il blocco di cicli infeasible
DUR_NORMAL = 1.5    # secondi per frame normale
DUR_INFEASIBLE = 4.0   # secondi per frame infeasible (fermo immagine piu' lungo)
MARGIN = 2.5


def main():
    summary = json.load(open(os.path.join(ROOT, "results/mpc_ab_mission_threaded_summary.json")))
    d = np.load(os.path.join(ROOT, "results/mpc_ab_mission_threaded_log.npz"), allow_pickle=True)
    all_frames = list(d["frames"])
    n_drive = sum(1 for f in all_frames if f["status"] != "warmup")
    q_tupac_warmstart_by_k = d["q_tupac_warmstart_by_k"]
    N_mpc = len(q_tupac_warmstart_by_k)
    cmap = plt.get_cmap("Reds")

    # finestra individuata dinamicamente attorno al blocco di cicli infeasible
    # (indipendente dal ritardo di partenza/warm-up, §richiesta utente): non
    # piu' un intervallo di step fisso, cerca gli indici veri nella lista.
    infeasible_idx = [i for i, f in enumerate(all_frames) if f["status"] == "infeasible"]
    assert infeasible_idx, "nessun ciclo infeasible in questa missione"
    w0 = max(0, min(infeasible_idx) - PAD)
    w1 = min(len(all_frames), max(infeasible_idx) + PAD + 1)
    frames = all_frames[w0:w1]

    # inquadratura zoomata: bounding box di robot + SOLI pedoni vicini (entro
    # 5m dal robot in quel momento, non l'intera scena) nella finestra, quadrata
    pts = []
    for f in frames:
        pts.append(f["robot_xy"])
        near = f["ped_xy"][np.linalg.norm(f["ped_xy"] - f["robot_xy"][None, :], axis=1) <= 5.0]
        if len(near):
            pts.append(near)
    pts = np.concatenate([np.atleast_2d(p) for p in pts], axis=0)
    xmin, ymin = pts.min(axis=0) - MARGIN
    xmax, ymax = pts.max(axis=0) + MARGIN
    cx, cy = (xmin + xmax) / 2, (ymin + ymax) / 2
    half = max(xmax - xmin, ymax - ymin) / 2
    xmin, xmax = cx - half, cx + half
    ymin, ymax = cy - half, cy + half

    fig, ax = plt.subplots(figsize=(7.2, 7.2))

    def draw(i):
        fr = frames[i]
        ax.clear()
        ax.add_patch(plt.Rectangle((0, 0), 18, 18, fill=False, edgecolor="k", lw=1))

        for j in range(max(0, i - 4), i + 1):
            fade = 0.2 + 0.6 * (j - max(0, i - 4)) / max(1, min(i, 4))
            ax.scatter(frames[j]["ped_xy"][:, 0], frames[j]["ped_xy"][:, 1],
                       s=26, color="#7f8c8d", alpha=fade)

        past_xy = np.array([f["robot_xy"] for f in frames[:i + 1]])
        ax.plot(past_xy[:, 0], past_xy[:, 1], "-", color="#1f77b4", lw=1.8, alpha=0.8)

        for obs in fr["obstacles"]:
            mu_path, Sigma_path = obs["mu"], obs["Sigma"]
            ax.plot(mu_path[:, 0], mu_path[:, 1], "--", color="#d62728", lw=1.2, alpha=0.6)
            for k in range(N_mpc):
                qk = fr["q_by_k"][k]
                if not np.isfinite(qk):
                    continue
                e = covariance_ellipse_patch(mu_path[k], Sigma_path[k], r=qk,
                                              fc=cmap(0.25 + 0.55 * k / N_mpc), alpha=0.11,
                                              ec=cmap(0.4 + 0.5 * k / N_mpc), lw=0.6)
                ax.add_patch(e)

        rx, ry = fr["robot_xy"]
        th = fr["robot_theta"]
        L = 0.5
        tri = np.array([[L, 0], [-L * 0.6, L * 0.55], [-L * 0.6, -L * 0.55]])
        rot = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
        tri = (tri @ rot.T) + np.array([rx, ry])
        ax.add_patch(plt.Polygon(tri, closed=True, facecolor=STATUS_COLOR[fr["status"]],
                                  edgecolor="k", lw=0.8, zorder=6))

        ax.set_xlim(xmin, xmax)
        ax.set_ylim(ymin, ymax)
        ax.set_aspect("equal")
        ax.set_xlabel("x [m]")
        ax.set_ylabel("y [m]")
        is_infeasible = fr["status"] == "infeasible"
        for spine in ax.spines.values():
            spine.set_edgecolor(STATUS_COLOR[fr["status"]])
            spine.set_linewidth(4 if is_infeasible else 1)
        ax.set_title(f"t={fr['t']:.1f}s (ciclo {fr['step']+1}/{n_drive}) · "
                     f"dist. reale min. pedoni: {fr['min_real_dist']:.2f} m",
                     fontsize=9.5)
        if is_infeasible:
            ax.text(0.5, 1.10, "VINCOLO RIGIDO NON SODDISFACIBILE\n"
                                 "(nessuna sequenza di comandi tiene il robot fuori\n"
                                 "da TUTTE le ellissi TUPAC in TUTTO l'orizzonte)",
                     transform=ax.transAxes, ha="center", va="bottom", fontsize=10,
                     color="white", fontweight="bold",
                     bbox=dict(fc=STATUS_COLOR["infeasible"], ec="none", pad=6))
        else:
            ax.text(0.5, 1.06, STATUS_LABEL[fr["status"]], transform=ax.transAxes,
                     ha="center", va="bottom", fontsize=9.5, color=STATUS_COLOR[fr["status"]])
        fig.tight_layout(rect=[0, 0, 1, 0.90])

    print(f"finestra indici {w0}-{w1}, {len(frames)} frame")
    images, durations = [], []
    for i, fr in enumerate(frames):
        draw(i)
        fig.canvas.draw()
        buf = np.asarray(fig.canvas.buffer_rgba())
        images.append(buf[:, :, :3].copy())
        durations.append(DUR_INFEASIBLE if fr["status"] == "infeasible" else DUR_NORMAL)
    plt.close(fig)

    # imageio.mimsave ignora silenziosamente la lista "duration" con questa
    # versione della libreria (scoperto verificando le durate scritte nel gif
    # con PIL: risultavano 0/None per ogni frame -> gif sempre a velocita'
    # di default, indipendentemente dai valori passati sopra). Corretto
    # salvando il gif direttamente con PIL, che rispetta la lista di durate
    # per-frame in millisecondi.
    out = os.path.join(ROOT, "figures/mpc_ab_mission_infeasible_focus.gif")
    pil_frames = [Image.fromarray(im) for im in images]
    durations_ms = [int(round(s * 1000)) for s in durations]
    pil_frames[0].save(out, save_all=True, append_images=pil_frames[1:],
                        duration=durations_ms, loop=0)
    print(f"salvato {out} ({len(images)} frame, durata totale {sum(durations):.1f}s)")


if __name__ == "__main__":
    main()
