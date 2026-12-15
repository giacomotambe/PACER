"""Video di episodi del benchmark closed-loop (rev. 2026-11-11).

Due fasi:
  python make_video.py sim  METHOD N_PEDS SEED OUT.json   (rilancia l'episodio con PACER_TRACE=1;
                                                            le variabili PACER_* scelgono la configurazione)
  python make_video.py gif  OUT.gif TITLE1 A.json [TITLE2 B.json]   (GIF, un pannello per traccia)

Nel video: robot (blu, cerchio = corpo 0.3 m), pedoni (grigio, 0.3 m), vincolo MPC a k=1
(ellisse piena: il centro del robot non puo' entrarci; include gia' il margine L) e a k=6
(contorno tratteggiato), vincoli per pedoni senza predizione (arancione). Il pedone diventa
rosso quando la distanza scende sotto L = 0.6 m. Il titolo riporta lo stato del solutore.
"""
import json
import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))


def sim(method, n, seed, out):
    os.environ["PACER_TRACE"] = "1"
    sys.path.insert(0, HERE)
    import run_benchmark as rb
    rb._init_worker()
    st = rb.run_episode(method, int(n), int(seed), evasive=True, reactive=True)
    with open(out, "w") as f:
        json.dump(st, f)
    print(f"{out}: reached={st['reached']} t_goal={st['t_goal']} contatti={st['coll_steps']} "
          f"infeasible={st['n_infeasible']}/{st['n_cycles']}")


def gif(out, pairs):
    import numpy as np
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from PIL import Image
    import common as C

    from matplotlib.patches import Polygon

    eps = [(t, json.load(open(p))) for t, p in pairs]
    T = max(len(e["trace"]) for _, e in eps)
    frames = []
    W = 9.0                                  # finestra [m] centrata sul robot
    R_PED, R_ROB, L = 0.3, C.ROBOT_BODY_R, C.CLEARANCE_L
    fig, axes = plt.subplots(1, len(eps), figsize=(5.6 * len(eps), 6.5), dpi=90)
    axes = np.atleast_1d(axes)
    fig.subplots_adjust(left=0.01, right=0.99, top=0.885, bottom=0.10, wspace=0.04)
    insets = []
    for ax in axes:
        bb = ax.get_position()
        insets.append(fig.add_axes([bb.x0 + 0.005, bb.y1 - 0.2 * bb.height - 0.005, 0.2 * bb.width, 0.2 * bb.height]))
    fig.text(0.5, 0.045, "blu = robot (r 0.3 m)    grigio = persona (r 0.3 m, rossa a contatto)    griglia 1 m    "
             "riquadro = intero campo 18x18 m", ha="center", fontsize=8)
    fig.text(0.5, 0.015, "area piena = dove puo' trovarsi il corpo della persona fra 0.4 s (coverage k=1 + corpo)    "
             "tratteggio = idem fra 2.4 s (k=6)    arancione = persona senza predizione", ha="center", fontsize=8)

    def region(mu, Sinv, c2, unpred, pad):
        """Regione del CORPO della persona: ellisse di coverage (raggio q, ricavato dal
        vincolo c = q + L/sqrt(lam_min)) allargata del raggio della persona."""
        S = np.linalg.inv(np.array(Sinv))
        w, V = np.linalg.eigh(S)
        c = math.sqrt(c2)
        q = c - L if unpred else c - L / math.sqrt(w[0])
        q = max(q, 0.0)
        a, b = q * math.sqrt(w[1]), q * math.sqrt(w[0])
        th = np.linspace(0, 2 * math.pi, 72)
        loc = np.stack([a * np.cos(th), b * np.sin(th)], 1)
        nrm = np.stack([np.cos(th) / max(a, 1e-6), np.sin(th) / max(b, 1e-6)], 1)
        nrm /= np.linalg.norm(nrm, axis=1, keepdims=True)
        R = np.stack([V[:, 1], V[:, 0]], 1)
        pts = (loc + pad * nrm) @ R.T + np.asarray(mu)
        return pts

    def misses(tr):
        """Per ogni frame: posizioni dei pedoni (attivi, con predizione) usciti dalla
        loro regione di coverage a k=1 emessa al frame precedente, e conteggio cumulato."""
        out, cum, n = [], [], 0
        for fi in range(len(tr)):
            hits = []
            if fi > 0 and "vids" in tr[fi]:
                pos = dict(zip(tr[fi]["vids"], tr[fi]["peds"]))
                for o in tr[fi - 1]["obs"]:
                    if o["unpred"] or o.get("vid") not in pos or o["q2"][0] <= 0:
                        continue
                    S = np.linalg.inv(np.array(o["Sinv"][0]))
                    q = math.sqrt(o["q2"][0]) - L / math.sqrt(np.linalg.eigvalsh(S)[0])
                    dv = np.subtract(pos[o["vid"]], o["mu"][0])
                    if math.sqrt(dv @ np.array(o["Sinv"][0]) @ dv) > q:
                        hits.append(pos[o["vid"]])
            n += len(hits)
            out.append(hits); cum.append(n)
        return out, cum

    miss_info = [misses(ep["trace"]) for _, ep in eps]
    if any("vids" in ep["trace"][0] for _, ep in eps):
        fig.text(0.5, 0.075, "cerchio viola = persona uscita dalla sua regione prevista a k=1 (sforamento)",
                 ha="center", fontsize=8, color="#7b2cbf")

    for i in range(T):
        for ax, ins, (title, ep), (mhits, mcum) in zip(axes, insets, eps, miss_info):
            ax.clear(); ins.clear()
            tr = ep["trace"]
            fi = min(i, len(tr) - 1)
            fr, prv, nxt = tr[fi], tr[max(fi - 1, 0)], tr[min(fi + 1, len(tr) - 1)]
            x = np.array(fr["x"])
            cx = min(max(x[0], W / 2 - 0.5), 18.5 - W / 2)
            cy = min(max(x[1], W / 2 - 0.5), 18.5 - W / 2)
            ax.set_aspect("equal", adjustable="box")
            ax.set_xticks(np.arange(-1, 20)); ax.set_yticks(np.arange(-1, 20))
            ax.tick_params(labelbottom=False, labelleft=False, length=0)
            ax.grid(True, color="#e9ecef", lw=0.6); ax.set_axisbelow(True)
            for sp in ("left", "right", "top", "bottom"):
                ax.spines[sp].set_color("#adb5bd")
            ax.add_patch(plt.Rectangle((-0.5, -0.5), 19, 19, fc="none", ec="#495057", lw=1))
            ax.plot(*C.A_POINT, "ks", ms=7); ax.plot(*C.B_POINT, "g*", ms=16)
            path = np.array([f["x"][:2] for f in tr[: fi + 1]])
            ax.plot(path[:, 0], path[:, 1], "-", color="#1f6feb", lw=1.4, alpha=0.6)
            for o in fr["obs"]:
                col = "#f08c00" if o["unpred"] else "#e8590c"
                if o["q2"][0] > 0:
                    ax.add_patch(Polygon(region(o["mu"][0], o["Sinv"][0], o["q2"][0], o["unpred"], R_PED),
                                         fc=col, ec=col, alpha=0.25, lw=1))
                if o["q2"][-1] > 0:
                    ax.add_patch(Polygon(region(o["mu"][-1], o["Sinv"][-1], o["q2"][-1], o["unpred"], R_PED),
                                         fc="none", ec=col, ls="--", lw=0.9, alpha=0.6))
            for p, pp in zip(fr["peds"], prv["peds"]):
                d = math.hypot(p[0] - x[0], p[1] - x[1])
                touch = d < R_PED + R_ROB
                ax.add_patch(plt.Circle(p, R_PED, fc="#d62828" if touch else "#868e96", ec="k", lw=0.6, zorder=5))
                v = np.subtract(p, pp)
                if np.linalg.norm(v) > 1e-3 and np.linalg.norm(v) < 2.0:
                    u = v / np.linalg.norm(v)
                    ax.plot([p[0], p[0] + 0.45 * u[0]], [p[1], p[1] + 0.45 * u[1]], "k-", lw=1, zorder=6)
            for back in (0, 1):      # lo sforamento resta visibile per 2 frame
                if fi - back >= 0:
                    for p in mhits[fi - back]:
                        ax.add_patch(plt.Circle(p, R_PED + 0.18, fc="none", ec="#7b2cbf", lw=2.2 - back, zorder=7,
                                                alpha=1.0 - 0.5 * back))
            ax.add_patch(plt.Circle(x[:2], R_ROB, fc="#1f6feb", ec="k", lw=0.9, zorder=5))
            ax.plot([x[0], x[0] + 0.5 * math.cos(x[2])], [x[1], x[1] + 0.5 * math.sin(x[2])], "w-", lw=2, zorder=6)
            # barra di scala 1 m
            bx, by = cx + W / 2 - 1.4, cy - W / 2 + 0.35
            ax.plot([bx, bx + 1], [by, by], "k-", lw=2); ax.text(bx + 0.5, by + 0.12, "1 m", ha="center", fontsize=8)
            ax.set_xlim(cx - W / 2, cx + W / 2); ax.set_ylim(cy - W / 2, cy + W / 2)
            status = nxt["status_prev"] if i + 1 < len(tr) else ("goal" if ep["reached"] else "")
            dmin = min(math.hypot(p[0] - x[0], p[1] - x[1]) for p in fr["peds"]) - R_PED - R_ROB
            extra = f"\nq1 = {fr['q'][0]:.2f}   sforamenti k=1: {mcum[fi]}" if "q" in fr else ""
            ax.set_title(f"{title}\nt = {fr['t'] * 0.4:4.1f} s   {status}   gap minimo {max(dmin, 0):.2f} m{extra}",
                         fontsize=10)
            # minimappa
            ins.set_aspect("equal", adjustable="box"); ins.set_xlim(-0.5, 18.5); ins.set_ylim(-0.5, 18.5)
            ins.set_xticks([]); ins.set_yticks([]); ins.patch.set_alpha(0.85)
            P = np.array(fr["peds"]); ins.plot(P[:, 0], P[:, 1], ".", color="#868e96", ms=2)
            ins.plot(path[:, 0], path[:, 1], "-", color="#1f6feb", lw=0.8); ins.plot(x[0], x[1], "o", color="#1f6feb", ms=3)
            ins.add_patch(plt.Rectangle((cx - W / 2, cy - W / 2), W, W, fc="none", ec="k", lw=0.6))
            ins.plot(*C.B_POINT, "g*", ms=5)
            ins.set_xlim(-0.5, 18.5); ins.set_ylim(-0.5, 18.5)
        fig.canvas.draw()
        frames.append(Image.fromarray(np.asarray(fig.canvas.buffer_rgba())[..., :3]).quantize(colors=128))
    frames[0].save(out, save_all=True, append_images=frames[1:] + [frames[-1]] * 8, duration=200, loop=0)
    print(out, len(frames), "frame")


if __name__ == "__main__":
    if sys.argv[1] == "sim":
        sim(*sys.argv[2:6])
    else:
        rest = sys.argv[3:]
        gif(sys.argv[2], list(zip(rest[::2], rest[1::2])))
