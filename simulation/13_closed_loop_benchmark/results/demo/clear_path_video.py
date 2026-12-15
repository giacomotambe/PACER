"""Video prima/dopo del frontale (rev. 2026-11-25): MPC v2 standard contro MPC v2 con costo di
occupazione (W_OCC 60) + passare dietro (W_AHEAD 100), pedone a velocita' costante che ignora il robot.
Uso: python clear_path_video.py [speed] [y0]  -> videos/frontale_prima_dopo_v<speed>.mp4"""
import math, os, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, FFMpegWriter
from matplotlib.patches import Circle
matplotlib.rcParams["animation.ffmpeg_path"] = os.environ.get("FFMPEG_EXE", "C:/Users/Giacomo/AppData/Local/Programs/Python/Python312/Lib/site-packages/imageio_ffmpeg/binaries/ffmpeg-win-x86_64-v9.0.2.exe")

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import clear_path_check as C   # noqa: E402

# uso alternativo: python clear_path_video.py --sc "<scenario di clear_path_check>" <variante sx> <variante dx>
SC = None
if len(sys.argv) > 1 and sys.argv[1] == "--sc":
    SC = [s_ for s_ in C.scenarios() if s_[0] == sys.argv[2]][0]
    VL, VR = sys.argv[3], sys.argv[4]
    SP, Y0 = 0.0, 0.0
else:
    SP = float(sys.argv[1]) if len(sys.argv) > 1 else 1.3
    Y0 = float(sys.argv[2]) if len(sys.argv) > 2 else 0.0
    VL, VR = "base", "occ60a100"
LABEL = {"base": "PRIMA: MPC v2 standard", "occ60a100": "DOPO: + occupazione + passare dietro",
         "occ60": "+ costo di occupazione", "strat": "DOPO: + scelta aspettare/aggirare",
         "strat_a100": "DOPO: + scelta aspettare/aggirare"}
GOAL = np.array([12.0, 0.0])


def run(cfg, T=18.0):
    C.M.configure(**cfg)
    x = np.array([0.0, 0.0, 0.0]); v = w = 0.0
    C.M._STRAT_PREV["c"] = (0.0, 0)
    if SC is None:
        p = np.array([9.0, Y0]); vp = np.array([-SP, 0.0])
    else:
        p = np.array(SC[1], float); vp = np.array(SC[2], float)
    uw = None; cmd = (0.0, 0.0); fr = []; plan = None; braked = False
    for s in range(int(T / C.DT_S)):
        if s % 20 == 0:
            obs = C.obstacles(p, vp)
            u0, ok, uf, _, st = C.M.solve_step(x, v, w, GOAL, obs, C.N, C.V_MAX, C.OM_MAX, u_warm=uw)
            uw = np.vstack([uf[1:], [[0.0, uf[-1, 1]]]])
            plan = C.M.rollout(x, uf); cv, cw = float(u0[0]), float(u0[1]); braked = False
            if C.unsafe_people(x, max(cv, 0.0), cw, p[None], vp[None], t_cmd=C.DT_C, a_dec=C.A_DEC, a_ped=0.0,
                               clearance_l=C.L, margin=0.1, away_only=True):
                cv, cw = C.brake_command(v, C.DT_C, C.A_DEC, cw, rotate_when_stopped=True)
                cv = min(cv, float(u0[0])); braked = True
            cmd = (cv, cw); reg = [(m, math.sqrt(q)) for m, q in zip(obs[0]["mu"], obs[0]["q2"])]
        v = min(cmd[0], v + C.A_ACC * C.DT_S) if cmd[0] >= v else max(cmd[0], v - C.A_DEC * C.DT_S)
        w = float(np.clip(cmd[1], w - C.ALPHA * C.DT_S, w + C.ALPHA * C.DT_S))
        x = x + np.array([v * math.cos(x[2]) * C.DT_S, v * math.sin(x[2]) * C.DT_S, w * C.DT_S])
        p = p + vp * C.DT_S
        done = np.linalg.norm(GOAL - x[:2]) < 0.3
        if s % 2 == 0:
            fr.append(dict(t=s * C.DT_S, x=x.copy(), v=v, p=p.copy(), plan=plan.copy(), reg=reg, brk=braked,
                           d=float(np.linalg.norm(p - x[:2])), done=done))
        if done:
            for _ in range(25):
                fr.append(dict(fr[-1]))
            break
    return fr


def cfg(name):
    c = dict(W_OCC=0.0, W_AHEAD=0.0, STRATEGY=False)
    c.update(C.VARIANTS[name])
    return c


A = run(cfg(VL))
B = run(cfg(VR))
n = max(len(A), len(B))
A += [A[-1]] * (n - len(A)); B += [B[-1]] * (n - len(B))

fig = plt.figure(figsize=(12.8, 7.2), dpi=100)
axs = [fig.add_axes([0.04, 0.38, 0.44, 0.52]), fig.add_axes([0.54, 0.38, 0.44, 0.52])]
axv = [fig.add_axes([0.04, 0.08, 0.44, 0.22]), fig.add_axes([0.54, 0.08, 0.44, 0.22])]
titles = [LABEL.get(VL, VL), LABEL.get(VR, VR)]
fig.suptitle((f"Pedone frontale a {SP} m/s che ignora il robot (offset {Y0:+.1f} m)" if SC is None else
              f"Pedone che ignora il robot: {SC[0]} (a {np.linalg.norm(SC[2]):.1f} m/s)"), fontsize=14)
ally = [f["x"][1] for f in A + B] + [f["p"][1] for f in A + B if -0.5 < f["p"][0] < 12.8]
YL = (min(-2.5, min(ally) - 1.0), max(2.5, max(ally) + 1.0))
art = []
for i, (ax, F) in enumerate(zip(axs, (A, B))):
    ax.set_xlim(-0.5, 12.8); ax.set_ylim(*YL); ax.set_aspect("equal"); ax.set_title(titles[i], fontsize=12)
    ax.plot(*GOAL, "g*", ms=16); ax.axhline(0, color="0.85", lw=1, zorder=0)
    path, = ax.plot([], [], "-", color="tab:blue", lw=1.5, alpha=0.6)
    pl, = ax.plot([], [], "o--", color="tab:blue", ms=3, lw=1, alpha=0.7)
    rob = Circle((0, 0), 0.3, color="tab:blue"); ax.add_patch(rob)
    hd, = ax.plot([], [], "w-", lw=2)
    ped = Circle((0, 0), 0.3, color="tab:red"); ax.add_patch(ped)
    regs = [Circle((0, 0), 1, fill=False, ec="tab:red", lw=0.8, alpha=0.5) for _ in range(C.N)]
    for r in regs:
        ax.add_patch(r)
    txt = ax.text(0.02, 0.96, "", transform=ax.transAxes, va="top", fontsize=11, family="monospace")
    av = axv[i]; av.set_xlim(0, n * 0.04); av.set_ylim(-0.05, 1.1); av.set_ylabel("v robot [m/s]")
    av.set_xlabel("t [s]")
    ts = [f["t"] for f in F]; vs = [f["v"] for f in F]
    av.plot(ts, vs, color="0.8")
    for f in F:
        if f["v"] < 0.05 and not f["done"]:
            av.axvspan(f["t"], f["t"] + 0.04, color="tab:red", alpha=0.25, lw=0)
    vl, = av.plot([], [], color="tab:blue", lw=2)
    art.append((path, pl, rob, hd, ped, regs, txt, vl, F))


def upd(k):
    for path, pl, rob, hd, ped, regs, txt, vl, F in art:
        f = F[k]
        xs = np.array([g["x"][:2] for g in F[:k + 1]])
        path.set_data(xs[:, 0], xs[:, 1])
        pl.set_data(f["plan"][:, 0], f["plan"][:, 1])
        rob.center = tuple(f["x"][:2])
        hd.set_data([f["x"][0], f["x"][0] + 0.3 * math.cos(f["x"][2])], [f["x"][1], f["x"][1] + 0.3 * math.sin(f["x"][2])])
        ped.center = tuple(f["p"])
        for r, (m, rad) in zip(regs, f["reg"]):
            r.center = tuple(m); r.set_radius(rad)
        mind = min(g["d"] for g in F[:k + 1])
        state = "ARRIVATO" if f["done"] else ("FERMO" if f["v"] < 0.05 else "in moto")
        txt.set_text(f"t {f['t']:4.1f} s  v {f['v']:.2f}  {state}\nd {f['d']:.2f} m  d min {mind:.2f} m"
                     + ("\nfiltro: FRENA" if f["brk"] else ""))
        vl.set_data([g["t"] for g in F[:k + 1]], [g["v"] for g in F[:k + 1]])
    return []


out = os.path.join(HERE, "..", "..", "videos", (f"frontale_prima_dopo_v{SP}_y{Y0:+.1f}.mp4" if SC is None else
                   "prima_dopo_" + SC[0].replace(" ", "_") + f"_{VL}_vs_{VR}.mp4"))
FuncAnimation(fig, upd, frames=n, blit=False).save(out, writer=FFMpegWriter(fps=25, bitrate=2500))
print(out, n)
