"""Video MPC v1 + governatore vs MPC v2 (rev. 2026-11-17, nota PACER §3r).

Stesso seed, stessa scena, stesso robot ad accelerazione limitata (PACER_ACCEL=1) e stesso
stop sulla traiettoria (PACER_ESTOP=cv, a_ped 0), BET Mondrian per distanza:
  v1 = MPC v1 (SLSQP, vincoli solo ai campioni, nessun limite di accelerazione nel modello)
       + governatore sulle predizioni (PACER_VLIM=pred)
  v2 = MPC v2 (CasADi/IPOPT: accelerazione dalla velocita' misurata, vincoli fra i campioni,
       arresto terminale con passive safety, multi-start)

  python demo_v2.py sim v1|v2 SCENA N_PEDS SEED     -> videos/v2demo_<scena>_<cfg>_N_SEED.json
  python demo_v2.py mp4 SCENA N_PEDS SEED OUT.mp4   -> video affiancato v1 | v2

Nel video: area piena = dove puo' trovarsi il corpo della persona fra 0.4 s (k=1), contorno =
fra 2.4 s (k=6); linea con punti = piano MPC (6 passi da 0.4 s, colore = velocita'; il quadrato
e' la fine del piano: in v2 il robot e' fermo); anello rosso sul robot = stop di sicurezza;
sotto, velocita' chiesta dall'MPC e velocita' eseguita.
"""
import json
import math
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
FFMPEG = os.environ.get("FFMPEG_EXE", "C:/Users/Giacomo/AppData/Local/Programs/Python/Python312/Lib/"
                        "site-packages/imageio_ffmpeg/binaries/ffmpeg-win-x86_64-v9.0.2.exe")
CFG = {"v1": dict(PACER_MPC="v1", PACER_VLIM="pred"), "v2": dict(PACER_MPC="v2", PACER_VLIM="0"),
       # rev. 2026-11-19 (nota §3s): v2 senza limiti di tempo (come v19) contro v2 veloce (v26)
       "v19": dict(PACER_MPC="v2", PACER_VLIM="0", PACER_PRUNE="0", PACER_MAX_ITER="50",
                   PACER_MULTISTART="lazy", PACER_T_BUDGET="0", PACER_HYBRID="0", PACER_SOFT="0",
                   PACER_PREV_FALLBACK="0", PACER_DEADLINE="0"),
       "v26": dict(PACER_MPC="v2", PACER_VLIM="0", PACER_PRUNE="1", PACER_MAX_ITER="50",
                   PACER_MULTISTART="lazy", PACER_T_BUDGET="0.25", PACER_HYBRID="0", PACER_SOFT="0",
                   PACER_PREV_FALLBACK="0", PACER_DEADLINE="0"),
       # configurazione finale (rev. 2026-11-19, run v30)
       "final": dict(PACER_MPC="v2", PACER_VLIM="0", PACER_PRUNE="1", PACER_MAX_ITER="50",
                     PACER_MULTISTART="lazy", PACER_T_BUDGET="0.25", PACER_HYBRID="0", PACER_SOFT="1",
                     PACER_W_SLACK="1000", PACER_PREV_FALLBACK="1", PACER_DEADLINE="0")}
# stress (rev. 2026-11-20): persone non reattive + cambi improvvisi di obiettivo, controllore finale
_FINAL = dict(CFG["final"], PACER_ALPHA_LONG="0.1", PACER_W_HEAD="0.3", PACER_N_MPC="6", PACER_ERRATIC="0.05")
CFG["stress_none"] = dict(_FINAL, _method="none", _reactive="0")
CFG["stress_mfbet"] = dict(_FINAL, _method="mfbet", _reactive="0")
NAME = {"v1": "MPC v1 (SLSQP) + governatore", "v2": "MPC v2 (CasADi/IPOPT)",
        "v19": "MPC v2 originale (nessun limite di tempo)", "v26": "MPC v2 veloce (potatura + budget 0.25 s)",
        "final": "MPC v2 finale (vincoli morbidi + piano precedente come riserva)",
        "stress_none": "senza calibrazione (none), persone imprevedibili",
        "stress_mfbet": "mfbet (BET a capitale limitato), persone imprevedibili"}
# rev. 2026-11-23 (nota §3s, v50): standard precedente (v44 base) contro standard nuovo (mxg_B), stesso D_cal shyB
_BASE = dict(_FINAL, PACER_ERRATIC="0", PACER_ESTOP_AWAY="0", PACER_ESTOP_ESCAPE="0", PACER_ALPHA_FAR="",
             PACER_LONG_CAL="", PACER_NEAR_FULL_DELTA="0", PACER_SIGMA_POW="1.0", _dcal="shyB")
CFG["old"] = dict(_BASE, _method="mbet")
CFG["new"] = dict(_BASE, PACER_ESTOP_AWAY="1", PACER_ALPHA_FAR="0.1", PACER_LONG_CAL="static", _method="mxbet")
NAME["old"] = "standard precedente (mbet Mondrian, BET a ogni k, stop classico)"
NAME["new"] = "standard nuovo (BET a miscela a k=1, quantile a k>=2, alfa 0.1 lontani, stop AWAY)"
# rev. 2026-11-25 (v52): stesso standard nuovo, persone che ignorano il robot e non cambiano obiettivo
CFG["nonreact"] = dict(CFG["new"], _reactive="0")
NAME["nonreact"] = "standard nuovo, persone che IGNORANO il robot (non reattive)"
NAME["new"] = "standard nuovo, persone che reagiscono al robot"
# rev. 2026-11-26 (v60): standard nuovo + costo di occupazione (chi viene incontro, sfumato al goal)
# + selettore aspettare/aggirare a corsie fisse
CFG["v60s"] = dict(CFG["new"], PACER_W_OCC="60", PACER_OCC_INFL="1.3", PACER_OCC_APPROACH="1", PACER_OCC_GOAL_R="1.5",
                   PACER_STRATEGY="1", PACER_STRAT_FAST="1", PACER_STRAT_LANES="1", PACER_STRAT_TAU="2.5",
                   PACER_STRAT_R_FAR="1.2", PACER_STRAT_ACT="0.3", PACER_STRAT_TSUB="7.2")
NAME["v60s"] = "v60: non fermarsi sulla strada + scelta aspettare/aggirare"
NAME["new"] = "standard attuale"
PAIR = tuple(os.environ.get("DEMO_PAIR", "v1,v2").split(","))
TITLE = {"sidewalk": "marciapiede largo 6 m, persone nei due sensi",
         "crossing": "persone che attraversano il percorso del robot",
         "open": "open field, obiettivi casuali"}


def _path(scene, cfg, n, seed):
    return os.path.join(HERE, "videos", f"v2demo_{scene}_{cfg}_{n}_{seed}.json")


def sim(cfg, scene, n, seed):
    c = dict(CFG[cfg]); method = c.pop("_method", "mbet"); reactive = c.pop("_reactive", "1") == "1"; dcal = c.pop("_dcal", "shy")
    os.environ.update(c, PACER_SCENE=scene, PACER_TRACE="1", PACER_ACCEL="1", PACER_ESTOP="cv",
                      PACER_ESTOP_APED="0.0", PACER_ROBOT_A="2", PACER_ROBOT_B="3", PACER_GROUP="dist",
                      PACER_DCAL=dcal if scene == "open" else f"{dcal}_{scene}", PACER_LAPS=os.environ.get("DEMO_LAPS", "1"))
    sys.path.insert(0, HERE)
    import run_benchmark as rb
    rb._init_worker((method,))
    st = rb.run_episode(method, int(n), int(seed), evasive=True, reactive=reactive)
    st.pop("score_log", None)
    out = _path(scene, cfg, n, seed)
    with open(out, "w") as f:
        json.dump(st, f)
    print(f"{out}: reached={st['reached']} t_goal={st['t_goal']} contatti={st['coll_steps']} "
          f"stop={st.get('estop_events', 0)} infeasible={st['n_infeasible']}/{st['n_cycles']}")


def mp4(scene, n, seed, out, fps=8):
    import numpy as np
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Polygon
    from matplotlib.collections import LineCollection
    sys.path.insert(0, HERE)
    os.environ["PACER_SCENE"] = scene
    import common as C

    eps = {c: json.load(open(_path(scene, c, n, seed))) for c in PAIR}
    L, R_PED, R_ROB, DT = C.CLEARANCE_L, 0.3, C.ROBOT_BODY_R, 0.4
    T = max(len(e["trace"]) for e in eps.values())
    W = 11.0
    cmap = plt.get_cmap("viridis")
    vmax = C.V_MAX if hasattr(C, "V_MAX") else 1.6

    def region(mu, Sinv, c2, unpred, pad):
        S = np.linalg.inv(np.array(Sinv))
        w, V = np.linalg.eigh(S)
        c = math.sqrt(c2)
        q = max(c - L if unpred else c - L / math.sqrt(w[0]), 0.0)
        a, b = q * math.sqrt(w[1]), q * math.sqrt(w[0])
        th = np.linspace(0, 2 * math.pi, 60)
        loc = np.stack([a * np.cos(th), b * np.sin(th)], 1)
        nrm = np.stack([np.cos(th) / max(a, 1e-6), np.sin(th) / max(b, 1e-6)], 1)
        nrm /= np.linalg.norm(nrm, axis=1, keepdims=True)
        return (loc + pad * nrm) @ np.stack([V[:, 1], V[:, 0]], 1).T + np.asarray(mu)

    def rollout(x, plan):
        pts, spd = [np.array(x[:2])], []
        px, py, th = x
        for v, w in plan:
            px, py, th = px + v * math.cos(th) * DT, py + v * math.sin(th) * DT, th + w * DT
            pts.append(np.array([px, py])); spd.append(v)
        return np.array(pts), np.array(spd)

    # serie temporali per i grafici di velocita'
    ser = {}
    for c, e in eps.items():
        tr = e["trace"]
        ser[c] = dict(t=np.array([f["t"] * DT for f in tr]),
                      vm=np.array([f.get("u_mpc", [np.nan])[0] for f in tr]),
                      vc=np.array([f.get("u_cmd", [np.nan])[0] for f in tr]),
                      es=np.array([f.get("estop", False) for f in tr]),
                      inf=np.array([f.get("status") == "infeasible" for f in tr]))
        cum_s, cum_i, prev = [], [], False
        a = b = 0
        for es, inf in zip(ser[c]["es"], ser[c]["inf"]):
            a += int(es and not prev); prev = es; b += int(inf)
            cum_s.append(a); cum_i.append(b)
        ser[c]["cs"], ser[c]["ci"] = cum_s, cum_i
    tmax = T * DT

    fig = plt.figure(figsize=(14.4, 8.1), dpi=100)            # 1440x810
    axs = [fig.add_axes([0.015, 0.345, 0.475, 0.52]), fig.add_axes([0.51, 0.345, 0.475, 0.52])]
    axv = [fig.add_axes([0.05, 0.095, 0.43, 0.17]), fig.add_axes([0.545, 0.095, 0.43, 0.17])]
    fig.text(0.5, 0.975, f"{NAME[PAIR[0]].split(' (')[0]}  vs  {NAME[PAIR[1]].split(' (')[0]} - {TITLE[scene]} "
             f"({n} persone, seed {seed})",
             ha="center", fontsize=13, weight="bold")
    if PAIR[0].startswith("stress"):
        sub = ("stesso robot e controllore, stesso stop di sicurezza; persone NON reattive che cambiano obiettivo "
               "all'improvviso (~1 volta ogni 8 s)")
    elif PAIR[0] == "old":
        sub = ("stesso robot, stessa MPC v2, stesso D_cal; persone reattive. Cambiano la calibrazione delle regioni "
               "e lo stop di sicurezza")
    else:
        sub = ("stesso robot (accelerazione max 1.0 m/s2, frenata 1.5 m/s2), stesso stop di sicurezza "
               "sulla traiettoria, BET Mondrian per distanza")
    fig.text(0.5, 0.948, sub, ha="center", fontsize=9.5)
    fig.text(0.5, 0.012, "area piena = dove puo' essere il corpo della persona fra 0.4 s   contorno = fra 2.4 s   "
             "linea a punti = piano MPC ottimo 2.4 s (colore = velocita', quadrato = fine piano)   "
             "anello rosso = stop di sicurezza   persona rossa = contatto", ha="center", fontsize=8.5)

    proc = subprocess.Popen([FFMPEG, "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
                             "-s", "1440x810", "-r", str(fps), "-i", "-", "-c:v", "libx264", "-pix_fmt",
                             "yuv420p", "-crf", "23", out], stdin=subprocess.PIPE)
    for i in range(T + 2 * fps):
        for ax, av, c in zip(axs, axv, PAIR):
            ax.clear(); av.clear()
            e = eps[c]; tr = e["trace"]
            fi = min(i, len(tr) - 1)
            fr = tr[fi]
            x = np.array(fr["x"])
            cx = x[0]
            cy = C.A_POINT[1] if scene != "open" else x[1]
            ax.set_aspect("equal")
            ax.set_xticks(np.arange(-10, 40)); ax.set_yticks(np.arange(-10, 40))
            ax.tick_params(labelbottom=False, labelleft=False, length=0)
            ax.grid(True, color="#eef0f2", lw=0.6); ax.set_axisbelow(True)
            if scene == "sidewalk":
                y0, y1 = C.SIDEWALK_Y
                ax.add_patch(plt.Rectangle((-10, y0), 40, y1 - y0, fc="#f1f3f5", ec="none", zorder=0))
                ax.plot([-10, 30], [y0, y0], "-", color="#495057", lw=2.5)
                ax.plot([-10, 30], [y1, y1], "-", color="#495057", lw=2.5)
            elif scene == "crossing":
                x0, x1 = C.CROSS_X
                ax.add_patch(plt.Rectangle((-10, C.A_POINT[1] - 1.2), 40, 2.4, fc="#f1f3f5", ec="none", zorder=0))
                for xs in np.arange(x0, x1, 1.0):
                    ax.add_patch(plt.Rectangle((xs, C.A_POINT[1] - 1.2), 0.5, 2.4, fc="#dee2e6", ec="none",
                                               zorder=0))
            else:
                ax.add_patch(plt.Rectangle((-0.5, -0.5), 19, 19, fc="none", ec="#495057", lw=1))
            ax.plot(*C.A_POINT, "ks", ms=6); ax.plot(*C.B_POINT, "k*", ms=14)
            path = np.array([f["x"][:2] for f in tr[: fi + 1]])
            ax.plot(path[:, 0], path[:, 1], "-", color="#1f6feb", lw=1.2, alpha=0.45)
            for o in fr["obs"]:
                col = "#f08c00" if o["unpred"] else "#e8590c"
                if o["q2"][0] > 0:
                    ax.add_patch(Polygon(region(o["mu"][0], o["Sinv"][0], o["q2"][0], o["unpred"], R_PED),
                                         fc=col, ec=col, alpha=0.22, lw=1))
                if o["q2"][-1] > 0:
                    ax.add_patch(Polygon(region(o["mu"][-1], o["Sinv"][-1], o["q2"][-1], o["unpred"], R_PED),
                                         fc="none", ec=col, ls="--", lw=0.9, alpha=0.6))
            prv = tr[max(fi - 1, 0)]
            for p, pp in zip(fr["peds"], prv["peds"]):
                touch = math.hypot(p[0] - x[0], p[1] - x[1]) < R_PED + R_ROB
                ax.add_patch(plt.Circle(p, R_PED, fc="#d62828" if touch else "#868e96", ec="k", lw=0.5,
                                        zorder=5))
                v = np.subtract(p, pp)
                if 1e-3 < np.linalg.norm(v) < 2.0:
                    u = v / np.linalg.norm(v)
                    ax.plot([p[0], p[0] + 0.45 * u[0]], [p[1], p[1] + 0.45 * u[1]], "k-", lw=1, zorder=6)
            plan = fr.get("plan")
            if plan is not None and fr.get("status") in ("optimal", "prev", "deadline_prev"):     # i ripieghi non hanno un piano
                pts, spd = rollout(x, plan)
                seg = np.stack([pts[:-1], pts[1:]], 1)
                ax.add_collection(LineCollection(seg, colors=cmap(np.clip(spd / vmax, 0, 1)), lw=3, zorder=8))
                ax.scatter(pts[1:-1, 0], pts[1:-1, 1], s=14, c=cmap(np.clip(spd[:-1] / vmax, 0, 1)),
                           ec="k", lw=0.4, zorder=9)
                ax.plot(pts[-1, 0], pts[-1, 1], "s", ms=7, mfc=cmap(min(spd[-1] / vmax, 1)), mec="k", zorder=9)
            if fr.get("estop"):
                ax.add_patch(plt.Circle(x[:2], R_ROB + 0.25, fc="none", ec="#e03131", lw=3, zorder=7))
            ax.add_patch(plt.Circle(x[:2], R_ROB, fc="#1f6feb", ec="k", lw=0.9, zorder=10))
            ax.plot([x[0], x[0] + 0.5 * math.cos(x[2])], [x[1], x[1] + 0.5 * math.sin(x[2])], "w-", lw=2,
                    zorder=11)
            ax.set_xlim(cx - W / 2, cx + W / 2); ax.set_ylim(cy - W * 0.29, cy + W * 0.29)
            s = ser[c]
            vc = fr.get("u_cmd", [0.0])[0]
            if i >= len(tr) - 1:
                state = "ARRIVATO" if e["reached"] else "fine"
                state += f" in {e['t_goal']:.0f} s" if e.get("t_goal") is not None and e["reached"] else ""
            else:
                state = {"optimal": "ottimo", "prev": "piano precedente", "deadline_prev": "piano precedente", "fallback_stop": "ripiego: frena",
                         "fallback_evasive": "ripiego: evasione", "infeasible": "INFATTIBILE"}.get(
                    fr.get("status"), "")
                if fr.get("estop"):
                    state += "  +  STOP"
            ax.set_title(f"{NAME[c]}\nt = {fr['t'] * DT:5.1f} s   v = {vc:4.2f} m/s   {state}\n"
                         f"stop di sicurezza: {s['cs'][fi]}   cicli infattibili: {s['ci'][fi]}   "
                         f"contatti: {(str(e['coll_steps']) + ' (in moto ' + str(e.get('coll_moving', 0)) + ')') if i >= len(tr) - 1 else '-'}   "
                         f"calcolo MPC: {fr.get('solve_ms', float('nan')):4.0f} ms "
                         f"(medio {np.nanmean([q.get('solve_ms', np.nan) for q in tr[:fi + 1]]):3.0f})",
                         fontsize=10, loc="left")
            j = fi + 1
            av.plot(s["t"][:j], s["vm"][:j], color="#adb5bd", lw=1.4, label="chiesta dall'MPC")
            av.plot(s["t"][:j], s["vc"][:j], color="#1f6feb", lw=1.8, label="eseguita")
            es = s["es"][:j]
            if es.any():
                av.fill_between(s["t"][:j], 0, 1.8, where=es, color="#e03131", alpha=0.18, lw=0,
                                label="stop di sicurezza")
            av.set_xlim(0, tmax); av.set_ylim(0, 1.8)
            av.set_xlabel("tempo [s]", fontsize=8.5); av.set_ylabel("v [m/s]", fontsize=8.5)
            av.tick_params(labelsize=8); av.grid(True, color="#eef0f2")
            av.legend(loc="upper right", fontsize=7.5, ncol=3, frameon=False)
        fig.canvas.draw()
        proc.stdin.write(np.asarray(fig.canvas.buffer_rgba())[..., :3].tobytes())
    proc.stdin.close(); proc.wait()
    print(out, T, "frame")


if __name__ == "__main__":
    if sys.argv[1] == "sim":
        sim(*sys.argv[2:6])
    else:
        mp4(sys.argv[2], sys.argv[3], sys.argv[4], sys.argv[5])
