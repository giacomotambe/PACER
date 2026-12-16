"""Liberare la strada (rev. 2026-11-25): MPC v2 con e senza il costo di occupazione W_OCC contro un
pedone a velocita' costante che ignora il robot (frontale con offset, incrocio, sorpasso da dietro).

Predizione: velocita' costante (come vede il predittore un pedone dritto), regione = disco di raggio
L + q_k attorno a mu_k, q_k = 0.2 + 0.1 k. Filtro di sicurezza ROS (safety_layer, away_only) attivo
con i tempi ideali. Ciclo 0.4 s, robot uniciclo con limiti di accelerazione, v_max 1.0 (NUC).

Uso: python clear_path_check.py  [variante ...]   varianti: base, occ (default: tutte)"""
import json, math, os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "..", "06_mpc_hard", "mpc"))
sys.path.insert(0, os.environ.get("PACER_CORE", os.path.join(os.path.dirname(os.path.abspath(__file__)), *[".."] * 4, "pacer", "pacer_core")))
import unicycle_nmpc_v2 as M                       # noqa: E402
from pacer_core.safety_layer import unsafe_people, brake_command   # noqa: E402

DT_C, DT_S = 0.4, 0.02
N = int(os.environ.get("PACER_N_MPC", "6"))
V_MAX, OM_MAX = 1.0, 2.0
L = 0.6
Q = 0.2 + 0.1 * np.arange(1, N + 1)
A_ACC, A_DEC, ALPHA = M.A_ACC, M.A_DEC, M.ALPHA


def obstacles(p, v):
    mu = p[None] + np.arange(1, N + 1)[:, None] * v[None] * DT_C
    return [dict(mu0=p.copy(), mu=mu, Sigma_inv=np.repeat(np.eye(2)[None], N, 0), q2=(L + Q) ** 2)]


def episode(p0, vp, goal=(12.0, 0.0), T=25.0, filt=True):
    goal = np.array(goal, float)
    x = np.array([0.0, 0.0, 0.0]); v = w = 0.0
    p = np.array(p0, float); vp = np.array(vp, float)
    u_warm = None; cmd = (0.0, 0.0)
    r = dict(t_goal=None, stopped=0, cycles=0, min_d=9.9, c_mov=0, c_still=0, v_c=0.0, lat_pass=None,
             status={}, brakes=0, first_stop_d=None, solve_ms=[])
    in_c = False
    for s in range(int(T / DT_S)):
        t = s * DT_S
        if s % int(round(DT_C / DT_S)) == 0:
            obs = obstacles(p, vp)
            import time as _t; _t0 = _t.perf_counter()
            u0, ok, uf, _, st = M.solve_step(x, v, w, goal, obs, N, V_MAX, OM_MAX, u_warm=u_warm, path_dir=np.array([1.0, 0.0]), path_org=np.array([0.0, 0.0]))
            r["solve_ms"].append(1000 * (_t.perf_counter() - _t0))
            r["status"][st] = r["status"].get(st, 0) + 1
            if M.STRATEGY and M.select_strategy.last:
                ch = M.select_strategy.last["choice"]
                if ch != (0.0, 0):
                    key = f"{ch[0]:+.1f}/{ch[1]}"
                    r.setdefault("strat", {})[key] = r.setdefault("strat", {}).get(key, 0) + 1
            u_warm = np.vstack([uf[1:], [[0.0, uf[-1, 1]]]]) if uf is not None else None
            cv, cw = float(u0[0]), float(u0[1])
            if filt and unsafe_people(x, max(cv, 0.0), cw, p[None], vp[None], t_cmd=DT_C, a_dec=A_DEC, a_ped=0.0,
                                      clearance_l=L, margin=0.1, away_only=True):
                cv, cw = brake_command(v, DT_C, A_DEC, cw, rotate_when_stopped=True)
                cv = min(cv, float(u0[0])); r["brakes"] += 1
            cmd = (cv, cw)
            r["cycles"] += 1
            if v < 0.05:
                r["stopped"] += 1
                d0 = float(np.linalg.norm(p - x[:2]))
                if r["first_stop_d"] is None and t > 1.0 and d0 < 4:
                    r["first_stop_d"] = round(d0, 2)
        v = min(cmd[0], v + A_ACC * DT_S) if cmd[0] >= v else max(cmd[0], v - A_DEC * DT_S)
        w = float(np.clip(cmd[1], w - ALPHA * DT_S, w + ALPHA * DT_S))
        x = x + np.array([v * math.cos(x[2]) * DT_S, v * math.sin(x[2]) * DT_S, w * DT_S])
        p = p + vp * DT_S
        d = float(np.linalg.norm(p - x[:2]))
        if d < r["min_d"]:
            r["min_d"] = d
            r["lat_pass"] = round(abs(x[1]), 2)
        c = d < L
        if c and not in_c:
            if v > 0.05:
                r["c_mov"] += 1; r["v_c"] = max(r["v_c"], v)
            else:
                r["c_still"] += 1
        in_c = c
        if np.linalg.norm(goal - x[:2]) < 0.3:
            r["t_goal"] = round(t, 1)
            break
    return r


def scenarios():
    out = []
    for y in (0.0, 0.2, -0.3):
        for sp in (0.8, 1.3):
            out.append((f"frontale {sp} y{y:+.1f}", (9.0, y), (-sp, 0.0)))
    for ang in (90, 60, 120):
        for sp in (1.0,):
            for xm, lag in ((4.0, 0.0), (4.0, -0.8), (4.0, 0.8)):
                a = math.radians(ang)
                d = np.array([math.cos(a), math.sin(a)])
                tm = xm / 0.8 + lag
                p0 = np.array([xm, 0.0]) - d * sp * tm
                out.append((f"incrocio {ang} lag{lag:+.1f}", tuple(p0), tuple(d * sp)))
    out.append(("da dietro 1.5", (-3.0, 0.1), (1.5, 0.0)))
    out.append(("fermo in mezzo", (5.0, 0.1), (0.0, 0.0)))
    return out


VARIANTS = {
    "base": dict(W_OCC=0.0),
    "occ20": dict(W_OCC=20.0, OCC_INFL=1.3),
    "occ60": dict(W_OCC=60.0, OCC_INFL=1.3),
    "occ60i15": dict(W_OCC=60.0, OCC_INFL=1.5),
    "occ60a30": dict(W_OCC=60.0, OCC_INFL=1.3, W_AHEAD=30.0),
    "occ60a100": dict(W_OCC=60.0, OCC_INFL=1.3, W_AHEAD=100.0),
    "strat": dict(W_OCC=60.0, OCC_INFL=1.3, W_AHEAD=0.0, STRATEGY=True, STRAT_FAST=False),
    "strat_a100": dict(W_OCC=60.0, OCC_INFL=1.3, W_AHEAD=100.0, STRATEGY=True),
    "stratf": dict(W_OCC=60.0, OCC_INFL=1.3, W_AHEAD=0.0, STRATEGY=True, STRAT_FAST=True),
    "stratB": dict(W_OCC=60.0, OCC_INFL=1.3, W_AHEAD=0.0, STRATEGY=True, STRAT_FAST=True, STRAT_TAU=1.5,
                   STRAT_R_FAR=0.9, STRAT_ACT=0.3),
    "lanes": dict(W_OCC=60.0, OCC_INFL=1.3, W_AHEAD=0.0, STRATEGY=True, STRAT_FAST=True, STRAT_TAU=2.5,
                  STRAT_R_FAR=1.2, STRAT_ACT=0.3, STRAT_TSUB=7.2, STRAT_LANES=True),
    "occv": dict(W_OCC=60.0, OCC_INFL=1.3, OCC_V=0.5, W_AHEAD=0.0, STRATEGY=False),
    "lanesv": dict(W_OCC=60.0, OCC_INFL=1.3, OCC_V=0.5, W_AHEAD=0.0, STRATEGY=True, STRAT_FAST=True, STRAT_TAU=2.5,
                   STRAT_R_FAR=1.2, STRAT_ACT=0.3, STRAT_TSUB=7.2, STRAT_LANES=True),
    "occk2": dict(W_OCC=60.0, OCC_INFL=1.3, OCC_V=0.5, OCC_KMAX=2, W_AHEAD=0.0, STRATEGY=False),
    "occk3": dict(W_OCC=60.0, OCC_INFL=1.3, OCC_V=0.5, OCC_KMAX=3, W_AHEAD=0.0, STRATEGY=False),
    "occA": dict(W_OCC=60.0, OCC_INFL=1.3, OCC_APPROACH=True, W_AHEAD=0.0, STRATEGY=False),
    "lanesA": dict(W_OCC=60.0, OCC_INFL=1.3, OCC_APPROACH=True, W_AHEAD=0.0, STRATEGY=True, STRAT_FAST=True,
                   STRAT_TAU=2.5, STRAT_R_FAR=1.2, STRAT_ACT=0.3, STRAT_TSUB=7.2, STRAT_LANES=True),
    "stratC": dict(W_OCC=60.0, OCC_INFL=1.3, W_AHEAD=0.0, STRATEGY=True, STRAT_FAST=True, STRAT_TAU=1.0,
                   STRAT_R_FAR=0.9, STRAT_ACT=1.0),
}

if __name__ == "__main__":
    names = sys.argv[1:] or list(VARIANTS)
    res = {}
    for nm in names:
        M.configure(**VARIANTS[nm])
        res[nm] = {}
        print(f"\n=== {nm} N={N} ({N * DT_C:.1f} s) {VARIANTS[nm]}")
        print(f"  {'scenario':24s} {'goal':>5s} {'fermo':>5s} {'stop@d':>6s} {'min d':>6s} {'lat':>5s} {'c mov':>5s} {'c fer':>5s} {'brake':>5s} solve med/max  note")
        for name, p0, vp in scenarios():
            M._STRAT_PREV["c"] = (0.0, 0)
            r = episode(p0, vp)
            res[nm][name] = r
            print(f"  {name:24s} {str(r['t_goal']):>5s} {r['stopped']:5d} {str(r['first_stop_d']):>6s} {r['min_d']:6.2f} "
                  f"{str(r['lat_pass']):>5s} {r['c_mov']:5d} {r['c_still']:5d} {r['brakes']:5d} {np.median(r['solve_ms']):5.0f}/{max(r['solve_ms']):4.0f}ms  {r.get('strat', '') or {k: v for k, v in r['status'].items() if k != 'optimal'}}", flush=True)
    json.dump(res, open(os.path.join(HERE, "clear_path_check_" + "_".join(names) + f"_N{N}.json"), "w"), indent=1)
