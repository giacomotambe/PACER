"""Riproduzione in Python degli esperimenti della sessione NUC (rev. 2026-11-26), senza ROS.

Riproduce la catena del NUC con i suoi tempi:
  - tracce dei pedoni campionate ogni TICK (0.4 s), velocita' dagli ultimi due campioni;
  - predizione a velocita' costante (al posto di Social-STGCNN + calibrazione: regione = disco di
    raggio L + q_k, q_k = Q0 + Q1 k) riferita al tick e portata all'istante del calcolo (shift);
  - goal dell'MPC = punto di lookahead sulla retta start->goal (pickLocalGoal, LOOKAHEAD m);
  - comando calcolato ogni CTRL_DT, LATENCY s dopo il tick, tenuto fino al successivo;
  - filtro di sicurezza ROS (safety_layer, away_only, posizioni estrapolate);
  - robot: uniciclo con limiti di accelerazione (mondo finto).
Gli scenari sono in SCENARIOS (da riempire con le definizioni della sessione NUC).

Uso: python nuc_like_sim.py [variante ...]   varianti: std, occ, v60 (default: tutte)"""
import json, math, os, sys, time
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "..", "06_mpc_hard", "mpc"))
sys.path.insert(0, os.environ.get("PACER_CORE", os.path.join(os.path.dirname(os.path.abspath(__file__)), *[".."] * 4, "pacer", "pacer_core")))
import unicycle_nmpc_v2 as M                                        # noqa: E402
from pacer_core.safety_layer import unsafe_people, brake_command    # noqa: E402

N = 6
DT_S = 0.02
TICK = 0.4
CTRL_DT = float(os.environ.get("NUC_CTRL_DT", "0.4"))
LATENCY = float(os.environ.get("NUC_LATENCY", "0.1"))
LOOKAHEAD = float(os.environ.get("NUC_LOOKAHEAD", "6.0"))
V_MAX, OM_MAX = 1.0, 2.0
A_ACC, A_DEC, ALPHA = 1.0, 1.5, 3.0
L = 0.6
Q0, Q1 = 0.1, 0.1
GOAL_TOL = 0.25

VARIANTS = {
    "std": dict(W_OCC=0.0, STRATEGY=False),
    "occ": dict(W_OCC=60.0, OCC_INFL=1.3, OCC_APPROACH=True, OCC_GOAL_R=0.0, STRATEGY=False),
    "v60": dict(W_OCC=60.0, OCC_INFL=1.3, OCC_APPROACH=True, OCC_GOAL_R=0.0, STRATEGY=True, STRAT_FAST=True,
                STRAT_LANES=True, STRAT_TAU=2.5, STRAT_R_FAR=1.2, STRAT_ACT=0.3, STRAT_TSUB=7.2),
}

# Scenari della sessione NUC (fake_world.py, 2026-11-26): pedoni p(t) = p0 + v t dall'avvio del
# mondo finto; il goal parte a t = 15 s, quindi qui i pedoni partono da p0 + 15 v.
T_GOAL = 15.0
_NUC = {
    "misto": {"ped1": [(5.0, -17.0), (0.0, 0.9)], "ped2": [(21.0, -0.8), (-0.8, 0.0)], "ped3": [(7.0, -0.7), (0.0, 0.0)]},
    "frontale 0.8": {"ped2": [(21.0, 0.5), (-0.8, 0.0)]},
    "frontale 1.3": {"ped2": [(30.0, 0.5), (-1.3, 0.0)]},
    "incrocio": {"ped1": [(5.0, -19.0), (0.0, 1.0)]},
    "crowd": {"ped1": [(3.0, -14.0), (0.0, 0.9)], "ped2": [(6.5, 12.0), (0.0, -0.7)], "ped3": [(25.0, 1.0), (-1.0, 0.0)],
              "ped4": [(-16.0, -0.5), (1.1, 0.0)], "ped5": [(8.0, -0.2), (0.0, 0.0)], "ped6": [(4.5, 16.0), (0.0, -0.8)],
              "ped7": [(30.0, -1.2), (-1.2, 0.0)]},
}
SCENARIOS = {nm: dict(start=(1.0, 0.5, 0.3), goal=(9.5, 0.5), T=30.0,
                      peds=[dict(id=k, p=tuple(np.add(p0, np.multiply(v, T_GOAL))), v=v) for k, (p0, v) in d.items()])
             for nm, d in _NUC.items()}
# pilastro (6.0, 1.6) r 0.3 visto dal lidar -> celle della costmap (0.3 m) -> statici dell'MPC (d_safe 0.5)
PILLAR = (6.0, 1.6, 0.3)
STATICS = [(PILLAR[0] + dx, PILLAR[1] + dy, 0.5) for dx in (-0.3, 0.0, 0.3) for dy in (-0.3, 0.0, 0.3)
           if math.hypot(dx, dy) <= PILLAR[2] + 1e-9]
K_HEADING = float(os.environ.get("NUC_K_HEADING", "1.0"))   # plugin: omega += k * errore di rotta verso il goal locale


def lookahead_goal(x, start, goal):
    """pickLocalGoal sulla retta start->goal campionata ogni 5 cm."""
    s, g = np.asarray(start[:2], float), np.asarray(goal, float)
    Lp = float(np.linalg.norm(g - s)); d = (g - s) / (Lp + 1e-9)
    ts = np.arange(0.0, Lp + 1e-9, 0.05)
    pts = s[None] + ts[:, None] * d[None]
    # come il plugin: dal punto del path piu' vicino al robot in avanti, primo a distanza >= LOOKAHEAD
    i0 = int(np.argmin(np.linalg.norm(pts - x[:2][None], axis=1)))
    for p in pts[i0:]:
        if np.linalg.norm(p - x[:2]) >= LOOKAHEAD:
            return p
    return g


def ped_pos(sc, t):
    out = []
    for pd in sc["peds"]:
        tt = max(0.0, t - pd.get("t0", 0.0))
        out.append(np.asarray(pd["p"], float) + np.asarray(pd["v"], float) * tt)
    return np.array(out)


def run(sc, variant, log=False):
    M.configure(**VARIANTS[variant])
    M._STRAT_PREV["c"] = (0.0, 0); M._LANE_ANCHOR.clear()
    x = np.array(sc["start"], float); v = w = 0.0
    goal = np.asarray(sc["goal"], float)
    tick_prev, tick_cur, t_tick = ped_pos(sc, -TICK), ped_pos(sc, 0.0), 0.0
    cmd = (0.0, 0.0); u_warm = None; t_next_ctrl = LATENCY
    r = dict(t_goal=None, cycles=0, stopped=0, brakes=0, status={}, solve_ms=[], min_d=9e9, min_who=None,
             min_state=None, contacts_moving=0, switches=0, events=[])
    prev_choice = None; in_c = False
    T = sc.get("T", 30.0)
    for s in range(int(T / DT_S)):
        t = s * DT_S
        if t + 1e-9 >= t_tick + TICK:
            tick_prev, tick_cur, t_tick = tick_cur, ped_pos(sc, t), t
        if t + 1e-9 >= t_next_ctrl:
            t_next_ctrl += CTRL_DT
            vel = (tick_cur - tick_prev) / TICK
            age = t - t_tick
            p_now = tick_cur + vel * age                                     # shift all'istante del calcolo
            obs = []
            for j in range(len(p_now)):
                mu = p_now[j][None] + np.arange(1, N + 1)[:, None] * vel[j][None] * M.DT
                obs.append(dict(mu0=p_now[j].copy(), mu=mu, Sigma_inv=np.repeat(np.eye(2)[None], N, 0),
                                q2=(L + Q0 + Q1 * np.arange(1, N + 1)) ** 2))
            lg = lookahead_goal(x, sc["start"], goal)
            t0 = time.perf_counter()
            u0, ok, uf, _, st = M.solve_step(x, v, w, lg, obs, N, V_MAX, OM_MAX, u_warm=u_warm,
                                             statics=[s_ for s_ in STATICS if math.hypot(s_[0] - x[0], s_[1] - x[1]) < 5.0])
            r["solve_ms"].append(1e3 * (time.perf_counter() - t0))
            r["status"][st] = r["status"].get(st, 0) + 1
            u_warm = np.vstack([uf[1:], [[0.0, uf[-1, 1]]]])
            cv, cw = float(u0[0]), float(u0[1])
            if K_HEADING > 0:
                err = (math.atan2(lg[1] - x[1], lg[0] - x[0]) - x[2] + math.pi) % (2 * math.pi) - math.pi
                cw = float(np.clip(cw + K_HEADING * err, -OM_MAX, OM_MAX))
            if unsafe_people(x, max(cv, 0.0), cw, p_now, vel, t_cmd=CTRL_DT, a_dec=A_DEC, a_ped=0.0,
                             clearance_l=L, margin=0.1, away_only=True):
                cv, cw = brake_command(v, CTRL_DT, A_DEC, cw, rotate_when_stopped=True)
                cv = min(cv, float(u0[0])); r["brakes"] += 1
            cmd = (cv, cw)
            r["cycles"] += 1; r["stopped"] += int(v < 0.05)
            if M.STRATEGY and M.select_strategy.last:
                ch = M.select_strategy.last.get("choice")
                if prev_choice is not None and ch != prev_choice:
                    r["switches"] += 1
                prev_choice = ch
                if log:
                    r["events"].append((round(t, 1), [round(a, 2) for a in x], round(v, 2), ch, st))
        v, w = cmd                                                         # mondo finto: comando applicato subito
        x = x + np.array([v * math.cos(x[2]) * DT_S, v * math.sin(x[2]) * DT_S, w * DT_S])
        P = ped_pos(sc, t + DT_S)
        d = np.linalg.norm(P - x[:2][None], axis=1)
        j = int(np.argmin(d))
        if d[j] < r["min_d"]:
            r["min_d"], r["min_who"] = float(d[j]), j + 1
            r["min_state"] = "FERMO" if v < 0.05 else f"moto {v:.2f}"
        c = d[j] < L
        if c and not in_c and v > 0.05:
            r["contacts_moving"] += 1
        in_c = c
        r["x_end"] = [round(float(a), 2) for a in x]
        if np.linalg.norm(goal - x[:2]) < GOAL_TOL:
            r["t_goal"] = round(t, 1)
            break
    return r


def fmt(r):
    sm = np.array(r["solve_ms"])
    return (f"{r['min_d']:5.2f} (ped{r['min_who']}) | {r['min_state']:9s} | {str(r['t_goal']):>5s} s | "
            f"{r['stopped']}/{r['cycles']} | brake {r['brakes']} | {r['status']} | "
            f"{np.median(sm):.0f}/{np.percentile(sm, 90):.0f}/{sm.max():.0f} ms | contatti moto {r['contacts_moving']} | "
            f"cambi {r['switches']}")


if __name__ == "__main__":
    vs = sys.argv[1:] or list(VARIANTS)
    out = {}
    for nm, sc in SCENARIOS.items():
        print(f"\n=== {nm}")
        for vnt in vs:
            r = run(sc, vnt, log=True)
            out.setdefault(nm, {})[vnt] = {k: v for k, v in r.items() if k != "solve_ms"}
            print(f"  {vnt:4s} {fmt(r)}", flush=True)
    json.dump(out, open(os.path.join(HERE, "nuc_like_sim.json"), "w"), indent=1, default=str)
