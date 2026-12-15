"""Demo di Mondrian per distanza dal robot (rev. 2026-11-13, nota §3o).

Scenario: persone "timide" verso il robot (PACER_ROBOT_A=2, PACER_ROBOT_B=3: repulsione
del robot 2x piu' forte e con raggio 3x quello fra pedoni), come le persone vere di SiT.
Il predittore non vede il robot, quindi sbaglia di piu' proprio vicino a lui.
D_cal raccolto con lo stesso comportamento e il robot in movimento (PACER_DCAL=shy,
seed 500+, disgiunti dal test), come prevede il protocollo hardware.

Due fasi (la scena si sceglie con PACER_SCENE = open | sidewalk | crossing; per le scene
strutturate il D_cal e' dcal_*_shy_<scena>.npz, raccolto nella stessa scena):
  python demo_mondrian.py sim  N_PEDS SEED [LAPS]     -> videos/mondrian_<scena>_{bet,mbet}_N_SEED.json
                                                         (LAPS tratte A->B->A..., default 4)
  python demo_mondrian.py gif  N_PEDS SEED OUT.gif [STEP]  -> video affiancato BET | BET Mondrian

Nel video: anello tratteggiato = d_near = 2.5 m attorno al robot; persone e regioni in
verde se lontane, in viola se vicine al robot. Area piena = dove puo' trovarsi il corpo
della persona fra 0.4 s (k=1); contorno = fra 2.4 s (k=6). Cerchio rosso = la persona e'
uscita dalla regione k=6 emessa 2.4 s prima. In alto gli sforamenti cumulati per gruppo,
in basso q nel tempo a k=1 e k=6 (BET: un solo valore per tutti).
"""
import json
import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
SCENE = os.environ.get("PACER_SCENE", "open")
ENV = dict(PACER_ROBOT_A="2", PACER_ROBOT_B="3", PACER_GROUP="dist", PACER_TRACE="1",
           PACER_DCAL="shy" if SCENE == "open" else f"shy_{SCENE}")
TITLE = {"open": "open field, obiettivi casuali", "sidewalk": "marciapiede largo 6 m, persone nei due sensi",
         "crossing": "persone che attraversano il percorso del robot"}
COL = {0: "#2b8a3e", 1: "#9c36b5"}      # lontano / vicino
NAME = {"bet": "BET: un solo quantile per tutti", "mbet": "BET Mondrian: un quantile per gruppo"}


def _paths(n, seed):
    tag = "" if SCENE == "open" else f"{SCENE}_"
    return {m: os.path.join(HERE, "videos", f"mondrian_{tag}{m}_{n}_{seed}.json") for m in ("bet", "mbet")}


def sim(n, seed, laps="4"):
    os.environ.update(ENV, PACER_LAPS=str(laps))
    sys.path.insert(0, HERE)
    import run_benchmark as rb
    rb._init_worker()
    for m, out in _paths(n, seed).items():
        st = rb.run_episode(m, int(n), int(seed), evasive=True, reactive=True)
        with open(out, "w") as f:
            json.dump(st, f)
        print(f"{out}: reached={st['reached']} t_goal={st['t_goal']} contatti={st['coll_steps']}")


def _grp_of(fr, vid):
    grp = fr.get("grp", {})
    return int(grp.get(str(vid), grp.get(vid, 0)))


def _misses(tr, L, k):
    """Per frame fi: [(pos, gruppo)] delle persone attive uscite dalla regione all'offset k
    emessa al frame fi-k; sforamenti cumulati e previsioni valutate, per gruppo."""
    import numpy as np
    hits, cum, tot = [], [], []
    c, n = [0, 0], [0, 0]
    for fi in range(len(tr)):
        h = []
        if fi >= k:
            pos = dict(zip(tr[fi]["vids"], tr[fi]["peds"]))
            src = tr[fi - k]
            for o in src["obs"]:
                if o["unpred"] or o["vid"] not in pos or o["q2"][k - 1] <= 0:
                    continue
                g = _grp_of(src, o["vid"])
                Sinv = np.array(o["Sinv"][k - 1])
                lam = np.linalg.eigvalsh(np.linalg.inv(Sinv))[0]
                q = math.sqrt(o["q2"][k - 1]) - L / math.sqrt(lam)
                dv = np.subtract(pos[o["vid"]], o["mu"][k - 1])
                n[g] += 1
                if math.sqrt(dv @ Sinv @ dv) > q:
                    h.append((pos[o["vid"]], g))
                    c[g] += 1
        hits.append(h)
        cum.append(list(c))
        tot.append(list(n))
    return hits, cum, tot


def gif(n, seed, out, step=1):
    import numpy as np
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Polygon
    from PIL import Image
    sys.path.insert(0, HERE)
    import common as C

    eps = {m: json.load(open(p)) for m, p in _paths(n, seed).items()}
    L, R_PED, R_ROB, W = C.CLEARANCE_L, 0.3, C.ROBOT_BODY_R, 10.0
    T = max(len(e["trace"]) for e in eps.values())
    info = {m: {k: _misses(e["trace"], L, k) for k in (1, C.N_MPC)} for m, e in eps.items()}
    qser = {}
    for m, e in eps.items():
        rows, last = [], [[np.nan] * C.N_MPC] * 2
        for f in e["trace"]:
            last = f.get("q_grp", last)          # l'ultimo frame (arrivo) non ha q
            rows.append([last[g][kk] for g in (0, 1) for kk in (0, C.N_MPC - 1)])
        qser[m] = np.array(rows)                 # colonne: g0 k1, g0 k6, g1 k1, g1 k6

    fig = plt.figure(figsize=(12.4, 9.0), dpi=80)
    axs = [fig.add_axes([0.02, 0.29, 0.46, 0.555]), fig.add_axes([0.52, 0.29, 0.46, 0.555])]
    axq = [fig.add_axes([0.06, 0.075, 0.42, 0.14]), fig.add_axes([0.56, 0.075, 0.42, 0.14])]
    fig.text(0.5, 0.978, f"Mondrian per distanza dal robot - {TITLE[SCENE]} ({n} persone)",
             ha="center", fontsize=11.5, weight="bold")
    fig.text(0.5, 0.955, "le persone reagiscono al robot piu' di quanto il predittore si aspetti; "
             "D_cal raccolto nella stessa scena con il robot in movimento", ha="center", fontsize=9)
    fig.text(0.5, 0.012, "verde = persona lontana (>= 2.5 m)   viola = vicina (< 2.5 m, anello)   "
             "area piena = dove puo' essere il corpo fra 0.4 s (k=1)   contorno = fra 2.4 s (k=6)   "
             "cerchio rosso = uscita dalla regione k=6", ha="center", fontsize=8.3)

    def region(mu, Sinv, c2, pad):
        S = np.linalg.inv(np.array(Sinv))
        w, V = np.linalg.eigh(S)
        q = max(math.sqrt(c2) - L / math.sqrt(w[0]), 0.0)
        a, b = q * math.sqrt(w[1]), q * math.sqrt(w[0])
        th = np.linspace(0, 2 * math.pi, 60)
        loc = np.stack([a * np.cos(th), b * np.sin(th)], 1)
        nrm = np.stack([np.cos(th) / max(a, 1e-6), np.sin(th) / max(b, 1e-6)], 1)
        nrm /= np.linalg.norm(nrm, axis=1, keepdims=True)
        return (loc + pad * nrm) @ np.stack([V[:, 1], V[:, 0]], 1).T + np.asarray(mu)

    def pct(c, nn):
        return f"{c}/{nn} = {100 * c / nn:.1f}%" if nn else "-"

    frames = []
    for i in range(0, T, step):
        for ax, m in zip(axs, ("bet", "mbet")):
            ax.clear()
            tr = eps[m]["trace"]
            fi = min(i, len(tr) - 1)
            fr = tr[fi]
            x = np.array(fr["x"])
            cx = min(max(x[0], W / 2 - 0.5), 18.5 - W / 2)
            cy = min(max(x[1], W / 2 - 0.5), 18.5 - W / 2)
            if SCENE != "open":
                cy = C.A_POINT[1]                       # inquadratura centrata sulla strada
            ax.set_aspect("equal")
            ax.set_xticks(np.arange(-1, 20)); ax.set_yticks(np.arange(-1, 20))
            ax.tick_params(labelbottom=False, labelleft=False, length=0)
            ax.grid(True, color="#eef0f2", lw=0.6); ax.set_axisbelow(True)
            if SCENE == "open":
                ax.add_patch(plt.Rectangle((-0.5, -0.5), 19, 19, fc="none", ec="#495057", lw=1))
            elif SCENE == "sidewalk":
                y0, y1 = C.SIDEWALK_Y
                ax.add_patch(plt.Rectangle((-10, y0), 40, y1 - y0, fc="#f1f3f5", ec="none", zorder=0))
                ax.plot([-10, 30], [y0, y0], "-", color="#495057", lw=2.5)
                ax.plot([-10, 30], [y1, y1], "-", color="#495057", lw=2.5)
            else:
                x0, x1 = C.CROSS_X
                ax.add_patch(plt.Rectangle((-10, C.A_POINT[1] - 1.2), 40, 2.4, fc="#f1f3f5", ec="none", zorder=0))
                for xs in np.arange(x0, x1, 1.0):      # strisce pedonali
                    ax.add_patch(plt.Rectangle((xs, C.A_POINT[1] - 1.2), 0.5, 2.4, fc="#dee2e6", ec="none", zorder=0))
                ax.annotate("", xy=(x1 + 0.6, 1.0), xytext=(x1 + 0.6, 4.0),
                            arrowprops=dict(arrowstyle="<->", color="#adb5bd"))
            ax.plot(*C.A_POINT, "ks", ms=6); ax.plot(*C.B_POINT, "k*", ms=13)
            path = np.array([f["x"][:2] for f in tr[max(0, fi - 60): fi + 1]])
            ax.plot(path[:, 0], path[:, 1], "-", color="#1f6feb", lw=1.2, alpha=0.5)
            ax.add_patch(plt.Circle(x[:2], C.D_NEAR, fc="#9c36b5", alpha=0.06, ec="#9c36b5", ls="--", lw=1.2))
            for o in fr["obs"]:
                if o["unpred"]:
                    continue
                g = _grp_of(fr, o["vid"])
                if o["q2"][0] > 0:
                    ax.add_patch(Polygon(region(o["mu"][0], o["Sinv"][0], o["q2"][0], R_PED),
                                         fc=COL[g], ec=COL[g], alpha=0.22, lw=1))
                if o["q2"][-1] > 0:
                    ax.add_patch(Polygon(region(o["mu"][-1], o["Sinv"][-1], o["q2"][-1], R_PED),
                                         fc="none", ec=COL[g], alpha=0.7, lw=1.1))
            for p in fr["peds"]:
                g = int(math.hypot(p[0] - x[0], p[1] - x[1]) < C.D_NEAR)
                ax.add_patch(plt.Circle(p, R_PED, fc=COL[g], ec="k", lw=0.5, alpha=0.9, zorder=5))
            hits6 = info[m][C.N_MPC][0]
            for back in (0, 1, 2):
                if fi - back >= 0:
                    for p, g in hits6[fi - back]:
                        ax.add_patch(plt.Circle(p, R_PED + 0.22, fc="none", ec="#e03131", lw=2.6 - back,
                                                alpha=1 - 0.3 * back, zorder=7))
            ax.add_patch(plt.Circle(x[:2], R_ROB, fc="#1f6feb", ec="k", lw=0.9, zorder=6))
            ax.plot([x[0], x[0] + 0.5 * math.cos(x[2])], [x[1], x[1] + 0.5 * math.sin(x[2])], "w-", lw=2, zorder=7)
            ax.set_xlim(cx - W / 2, cx + W / 2); ax.set_ylim(cy - W / 2, cy + W / 2)
            c1, n1 = info[m][1][1][fi], info[m][1][2][fi]
            c6, n6 = info[m][C.N_MPC][1][fi], info[m][C.N_MPC][2][fi]
            ax.set_title(f"{NAME[m]}     t = {fr['t'] * 0.4:5.1f} s\n"
                         f"sforamenti k=1 (nominale 1.7%): vicini {pct(c1[1], n1[1])}   lontani {pct(c1[0], n1[0])}\n"
                         f"sforamenti k=6 (nominale 5%):    vicini {pct(c6[1], n6[1])}   lontani {pct(c6[0], n6[0])}",
                         fontsize=9.5, loc="left")
        for a, (col, kname) in zip(axq, ((0, "k=1 (0.4 s)"), (1, "k=6 (2.4 s)"))):
            a.clear()
            for m in ("bet", "mbet"):
                q = qser[m]
                tt = np.arange(len(q)) * 0.4
                j = min(i, len(q) - 1)
                if m == "bet":
                    a.plot(tt[:j + 1], q[:j + 1, col], color="#495057", lw=1.8, label="BET: q unico")
                else:
                    a.plot(tt[:j + 1], q[:j + 1, 2 + col], color=COL[1], lw=1.8, label="Mondrian: vicini")
                    a.plot(tt[:j + 1], q[:j + 1, col], color=COL[0], lw=1.8, label="Mondrian: lontani")
            allq = np.concatenate([qser[m][:, [col, 2 + col]].ravel() for m in qser])
            a.set_xlim(0, T * 0.4); a.set_ylim(np.nanmin(allq) - 0.3, np.nanmax(allq) + 0.3)
            a.set_xlabel("tempo [s]", fontsize=8.5); a.set_ylabel(f"q a {kname}", fontsize=8.5)
            a.tick_params(labelsize=8); a.grid(True, color="#eef0f2")
            a.legend(loc="lower right", fontsize=7.5, ncol=3, frameon=False)
        fig.canvas.draw()
        frames.append(Image.fromarray(np.asarray(fig.canvas.buffer_rgba())[..., :3]).quantize(colors=96))
    frames[0].save(out, save_all=True, append_images=frames[1:] + [frames[-1]] * 12,
                   duration=160 * step, loop=0)
    print(out, len(frames), "frame")


if __name__ == "__main__":
    if sys.argv[1] == "sim":
        sim(*sys.argv[2:5])
    else:
        gif(sys.argv[2], sys.argv[3], sys.argv[4], *(int(v) for v in sys.argv[5:6]))
