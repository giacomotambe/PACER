"""Video MPPI + NMPC (rev. 2026-12-22): stesso episodio con il solo NMPC (base) e con MPPI f05
(track, W_TRACK 0.5, K=256, solo avvio MPPI), configurazione reach + scadenza 0.25 s + strato di movimento.

  python make_video_mppi.py sim VARIANT SCENE N_PEDS SEED MODE OUT.json
      VARIANT base | f05, SCENE open | sidewalk | crossing, MODE norm (reattivi) | stress (non reattivi,
      ERRATIC 0.05). Una sola tratta (PACER_LAPS=1). Le variabili vanno impostate prima dell'import:
      un processo per episodio.
  python make_video_mppi.py render OUT.mp4 BASE.json F05.json [TITOLO]

Nel video, per ogni pannello: vincolo dell'NMPC a k=1 (ellisse piena: il CENTRO del robot non puo'
entrarci, include gia' L = 0.6 m) e a k=6 (tratteggio); piano NMPC (blu, 6 passi da 0.4 s = 2.4 s);
a destra anche i campioni MPPI (viola chiaro), i piu' pesanti (viola, opacita' = peso) e il piano MPPI
(viola spesso, 4.8 s), che l'NMPC usa come soluzione iniziale e come riferimento nel costo.
"""
import json
import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))

COMMON = dict(
    PACER_ROBOT_A="2", PACER_ROBOT_B="3", PACER_GROUP="dist", PACER_ESTOP="cv", PACER_ACCEL="1", PACER_MPC="v2",
    PACER_VLIM="0", PACER_ESTOP_APED="0.0", PACER_SOCIAL="0", PACER_SOFT="1", PACER_W_SLACK="1000",
    PACER_PREV_FALLBACK="1", PACER_N_MPC="6", PACER_W_HEAD="0.3", PACER_ALPHA_LONG="0.1", PACER_SCORE_LOG="1",
    PACER_ESTOP_AWAY="1", PACER_ESTOP_ESCAPE="0", PACER_NEAR_FULL_DELTA="0", PACER_ALPHA_FAR="0.1",
    PACER_LONG_CAL="static", PACER_COLL_LOG="1", PACER_W_OCC="60", PACER_OCC_INFL="1.3",
    PACER_OCC_APPROACH="1", PACER_OCC_GOAL_R="1.5", PACER_V_NEAR="0.6", PACER_V_NEAR_R="1.5",
    PACER_V_NEAR_MODE="front", PACER_ACTIVE="reach", PACER_DEADLINE="0.25", PACER_LAPS="1",
    OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
F05 = dict(PACER_PLANNER="mppi", PACER_MPPI_MODE="track", PACER_W_TRACK="0.5", PACER_MPPI_K="256",
           PACER_MPPI_ONLY="1", PACER_MPPI_KEEP="25")


def sim(variant, scene, n, seed, mode, out):
    os.environ.update(COMMON)
    os.environ.update(PACER_SCENE=scene, PACER_DCAL="shyB" if scene == "open" else f"shyB_{scene}",
                      PACER_TRACE="1")
    if variant == "f05":
        os.environ.update(F05)
    if mode == "stress":
        os.environ["PACER_ERRATIC"] = "0.05"
    sys.path.insert(0, HERE)
    import run_benchmark as rb
    rb._init_worker(("mxbet",))
    st = rb.run_episode("mxbet", int(n), int(seed), evasive=True, reactive=(mode == "norm"))
    st.pop("score_log", None)
    st.update(variant=variant, mode=mode)
    with open(out, "w") as f:
        json.dump(st, f)
    print(f"{out}: reached={st['reached']} t_goal={st['t_goal']} contatti={st['coll_steps']} "
          f"infeasible={st['n_infeasible']}/{st['n_cycles']}")


def render(out, a_path, b_path, title=""):
    import numpy as np
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.animation import FFMpegWriter
    from matplotlib.patches import Polygon, Rectangle, Circle
    from matplotlib.collections import LineCollection

    eps = [json.load(open(p)) for p in (a_path, b_path)]
    scene = eps[0]["scene"]
    os.environ["PACER_SCENE"] = scene
    sys.path.insert(0, HERE)
    import common as C
    DT = 0.4
    R_PED, R_ROB = 0.3, C.ROBOT_BODY_R
    A, B = np.array(C.A_POINT), np.array(C.B_POINT)
    T = max(len(e["trace"]) for e in eps)
    WIN = 10.0
    names = ["Solo NMPC (base)", "MPPI + NMPC (f05)"]
    STATUS_IT = {"optimal": "piano ottimo", "fallback": "ripiego: frenata", "evasive": "ripiego evasivo",
                 "infeasible": "irrisolvibile: ripiego", "goal": "goal raggiunto"}

    def ellipse(mu, Sinv, c2, n=64):
        S = np.linalg.inv(np.array(Sinv)); w, V = np.linalg.eigh(S)
        c = math.sqrt(max(c2, 0.0))
        th = np.linspace(0, 2 * math.pi, n)
        loc = np.stack([c * math.sqrt(w[0]) * np.cos(th), c * math.sqrt(w[1]) * np.sin(th)], 1)
        return loc @ V.T + np.asarray(mu)

    def rollout(x, U):
        p = [np.array(x[:2], float)]; th = x[2]
        for v, w in U:
            p.append(p[-1] + v * DT * np.array([math.cos(th), math.sin(th)])); th += w * DT
        return np.array(p)

    def series(ep):
        tr = ep["trace"]
        v = np.array([f.get("u_cmd", [0, 0])[0] for f in tr])
        vm = np.array([f.get("v_max_now", np.nan) for f in tr])
        stt = [f.get("status", "") for f in tr]
        es = np.array([bool(f.get("estop", False)) for f in tr])
        return v, vm, stt, es

    S_ = [series(e) for e in eps]
    VMAX = 1.1 * max(float(np.nanmax(np.r_[s[0], s[1]])) for s in S_)
    fig = plt.figure(figsize=(16, 9), dpi=100)
    gs = fig.add_gridspec(2, 2, height_ratios=[4.2, 1.0], hspace=0.22, wspace=0.08,
                          left=0.04, right=0.99, top=0.90, bottom=0.12)
    ax_s = [fig.add_subplot(gs[0, i]) for i in range(2)]
    ax_t = [fig.add_subplot(gs[1, i]) for i in range(2)]
    fig.suptitle(title, fontsize=14, fontweight="bold")
    fig.text(0.5, 0.045, "blu = robot (r 0.3 m) e piano NMPC (6 passi, 2.4 s)    grigio = persona (rossa a contatto)    "
             "arancione pieno = zona vietata al centro del robot fra 0.4 s (regione calibrata + L)    "
             "tratteggio = idem fra 2.4 s", ha="center", fontsize=9)
    fig.text(0.5, 0.02, "viola chiaro = campioni MPPI    viola = campioni piu' pesanti    viola spesso = piano MPPI (4.8 s), "
             "riferimento per l'NMPC    stella verde = goal    video 2x tempo reale, griglia 1 m",
             ha="center", fontsize=9)

    def draw_scene(ax, ep, fi, show_mppi):
        tr = ep["trace"]; fr = tr[fi]; prv = tr[max(fi - 1, 0)]
        x = np.array(fr["x"])
        ax.clear()
        cx, cy = x[0], x[1]
        if scene == "sidewalk":
            cy = 9.0
        ax.set_xlim(cx - WIN / 2 * 1.25, cx + WIN / 2 * 1.25); ax.set_ylim(cy - WIN / 2, cy + WIN / 2)
        ax.set_aspect("equal", adjustable="box")
        ax.set_xticks(np.arange(-10, 30)); ax.set_yticks(np.arange(-10, 30))
        ax.tick_params(labelbottom=False, labelleft=False, length=0)
        ax.grid(True, color="#eceff1", lw=0.6); ax.set_axisbelow(True)
        x0b, x1b, y0b, y1b = C.scene_box()
        if scene == "sidewalk":
            for yb in (y0b, y1b):
                ax.axhline(yb, color="#495057", lw=2)
            ax.add_patch(Rectangle((-20, y1b), 60, 10, fc="#dee2e6", ec="none"))
            ax.add_patch(Rectangle((-20, y0b - 10), 60, 10, fc="#dee2e6", ec="none"))
        elif scene == "crossing":
            for xb in (x0b, x1b):
                ax.axvline(xb, color="#495057", lw=2)
            ax.add_patch(Rectangle((4, -20), 10, 60, fc="#fff9db", ec="none", zorder=0))
        else:
            ax.add_patch(Rectangle((0, 0), 18, 18, fc="none", ec="#495057", lw=2))
        ax.plot(*A, "ks", ms=7); ax.plot(*B, "*", color="#2b8a3e", ms=20, zorder=4)
        path = np.array([f["x"][:2] for f in tr[:fi + 1]])
        ax.plot(path[:, 0], path[:, 1], "-", color="#1f6feb", lw=1.5, alpha=0.5)
        for o in fr.get("obs", []):
            if o["q2"][0] > 0:
                ax.add_patch(Polygon(ellipse(o["mu"][0], o["Sinv"][0], o["q2"][0]), fc="#f76707", ec="#e8590c",
                                     alpha=0.22, lw=1, zorder=2))
            if o["q2"][-1] > 0:
                ax.add_patch(Polygon(ellipse(o["mu"][-1], o["Sinv"][-1], o["q2"][-1]), fc="none", ec="#e8590c",
                                     ls="--", lw=0.8, alpha=0.3, zorder=2))
        if show_mppi and fr.get("mppi_samples"):
            sm = fr["mppi_samples"]
            ax.add_collection(LineCollection([np.vstack([x[:2], np.array(p)]) for p in sm["rnd"]],
                                             colors="#b197fc", lw=0.6, alpha=0.35, zorder=3))
            ax.add_collection(LineCollection([np.vstack([x[:2], np.array(p)]) for p in sm["top"]],
                                             colors=[(0.44, 0.24, 0.8, 0.15 + 0.6 * w) for w in sm["top_w"]],
                                             lw=1.0, zorder=3))
        if show_mppi and fr.get("mppi_traj"):
            P = np.vstack([x[:2], np.array(fr["mppi_traj"])])
            ax.plot(P[:, 0], P[:, 1], "-", color="#5f3dc4", lw=3.2, alpha=0.9, zorder=4, solid_capstyle="round")
            ax.plot(P[2::2, 0], P[2::2, 1], "o", color="#5f3dc4", ms=3, zorder=4)
        if fr.get("plan"):
            Pn = rollout(x, fr["plan"])
            ax.plot(Pn[:, 0], Pn[:, 1], "-o", color="#1864ab", lw=2.0, ms=3.5, zorder=6)
        for p, pp in zip(fr["peds"], prv["peds"]):
            d = math.hypot(p[0] - x[0], p[1] - x[1])
            touch = d < R_PED + R_ROB
            ax.add_patch(Circle(p, R_PED, fc="#d62828" if touch else "#adb5bd", ec="k", lw=0.6, zorder=7))
            v = np.subtract(p, pp)
            if 1e-3 < np.linalg.norm(v) < 2.0:
                u = v / DT
                ax.annotate("", xy=(p[0] + 0.6 * u[0], p[1] + 0.6 * u[1]), xytext=p,
                            arrowprops=dict(arrowstyle="-|>", lw=0.9, color="#343a40"), zorder=8)
        es = fr.get("estop", False)
        ax.add_patch(Circle(x[:2], R_ROB, fc="#1f6feb", ec="#c92a2a" if es else "k", lw=2.5 if es else 1, zorder=9))
        ax.plot([x[0], x[0] + 0.5 * math.cos(x[2])], [x[1], x[1] + 0.5 * math.sin(x[2])], "w-", lw=2, zorder=10)
        ax.set_xlim(cx - WIN / 2 * 1.25, cx + WIN / 2 * 1.25); ax.set_ylim(cy - WIN / 2, cy + WIN / 2)

    def head(ep, fi, name):
        tr = ep["trace"]; fr = tr[fi]
        x = np.array(fr["x"])
        if fi == len(tr) - 1:
            st = "goal raggiunto" if ep["reached"] else "fine episodio"
        else:
            st = STATUS_IT.get(fr.get("status", ""), fr.get("status", ""))
            if fr.get("estop"):
                st += " + stop d'emergenza"
        v = fr.get("u_cmd", [0, 0])[0]
        dmin = min(math.hypot(p[0] - x[0], p[1] - x[1]) for p in fr["peds"]) - R_PED - R_ROB
        sol = f"   solve {fr['solve_ms']:.0f} ms" if "solve_ms" in fr else ""
        return (f"{name}\nt = {fr['t'] * DT:5.1f} s   v = {v:.2f} m/s   gap minimo {max(dmin, 0):.2f} m{sol}\n{st}")

    def draw_time(ax, ep, s, fi, name):
        v, vm, stt, es = s
        ax.clear()
        tt = np.arange(len(v)) * DT
        tmax = T * DT
        ax.set_xlim(0, tmax); ax.set_ylim(0, VMAX)
        for k, (st, e) in enumerate(zip(stt, es)):
            if e:
                ax.axvspan(k * DT, (k + 1) * DT, color="#ffc9c9", lw=0)
            elif st in ("fallback", "infeasible", "evasive"):
                ax.axvspan(k * DT, (k + 1) * DT, color="#ffe8cc", lw=0)
        ax.plot(tt[:fi + 1], vm[:fi + 1], "-", color="#868e96", lw=1, label="limite di velocita'")
        ax.plot(tt[:fi + 1], v[:fi + 1], "-", color="#1f6feb", lw=1.8, label="v comandata")
        ax.axvline(fi * DT, color="k", lw=0.8)
        ax.set_ylabel("v [m/s]", fontsize=9); ax.tick_params(labelsize=8)
        ax.set_xlabel("tempo [s]   (rosa = stop d'emergenza, arancio = ripiego)", fontsize=8)
        if ep["reached"]:
            ax.axvline(ep["t_goal"], color="#2b8a3e", lw=1.2, ls="--")
        ax.legend(loc="upper right", fontsize=7, frameon=False)

    writer = FFMpegWriter(fps=5, bitrate=4000)
    with writer.saving(fig, out, dpi=100):
        for i in list(range(T)) + [T - 1] * 10:
            for k, ep in enumerate(eps):
                fi = min(i, len(ep["trace"]) - 1)
                draw_scene(ax_s[k], ep, fi, show_mppi=(k == 1))
                ax_s[k].set_title(head(ep, fi, names[k]), fontsize=11, loc="left")
                draw_time(ax_t[k], ep, S_[k], fi, names[k])
            writer.grab_frame()
    print(out, T, "frame")


if __name__ == "__main__":
    if sys.argv[1] == "sim":
        sim(*sys.argv[2:8])
    else:
        render(sys.argv[2], sys.argv[3], sys.argv[4], sys.argv[5] if len(sys.argv) > 5 else "")
