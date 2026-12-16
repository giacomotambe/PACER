"""Controllo v52b (rev. 2026-11-25): il filtro di sicurezza ROS (pacer_core.safety_layer) con i TEMPI
del sistema ROS, contro pedoni che non cambiano comportamento (velocita' costante, ignorano il robot).

Caso peggiore: il controller sotto il filtro va dritto al goal (come se l'MPC non evitasse nessuno),
quindi tutta la sicurezza dipende dal filtro.

Tempi ROS: il bridge campiona le pose ogni 0.4 s (tick); il comando di Nav2 arriva L secondi dopo il
tick (predittore + MPC + servizio) e resta applicato fino al comando successivo. Il filtro vede la
posa del robot attuale (TF a 30 Hz) ma la posizione dei pedoni del tick.
Modi del filtro:
  ideal   posizione vera dei pedoni all'arrivo del comando (= benchmark, nessuna latenza)
  ros     posizione del tick, non estrapolata (codice attuale)
  extrap  posizione del tick + velocita' stimata * eta' del campione
  fast    come extrap, ma il filtro ricontrolla il comando a 20 Hz con le pose a 50 Hz
Uso: python ros_timing_check.py   (stampa tabella, scrive ros_timing_check.json)"""
import json, math, os, sys
import numpy as np

sys.path.insert(0, os.environ.get("PACER_CORE", os.path.join(os.path.dirname(os.path.abspath(__file__)), *[".."] * 4, "pacer", "pacer_core")))
from pacer_core.safety_layer import unsafe_people, brake_command

DT = 0.01; TICK = 0.4; A_DEC = 1.5; A_ACC = 1.0; V_DES = 1.0
L_CLEAR = 0.6


def episode(peds0, vels, mode, lat, away=True, T=14.0, goal=(30.0, 0.0)):
    """peds0, vels: (n,2) iniziali/costanti. Ritorna metriche di contatto."""
    peds0 = np.asarray(peds0, float); vels = np.asarray(vels, float)
    x = np.array([0.0, 0.0, 0.0]); v = 0.0
    cmd = (0.0, 0.0); v_last, t_last = 0.0, None
    raw_cmd = (0.0, 0.0)
    tick_pos = peds0.copy(); prev_tick = peds0 - vels * TICK; t_tick = 0.0
    res = dict(contact_moving=0, contact_still=0, min_d=math.inf, v_at_contact=0.0, dist=0.0, brakes=0)
    in_contact = False
    nsteps = int(T / DT)
    next_fast = 0.0
    for s in range(nsteps):
        t = s * DT
        p = peds0 + vels * t
        # tick del bridge
        if t + 1e-9 >= t_tick + TICK or s == 0:
            if s > 0:
                prev_tick, t_tick = tick_pos.copy(), t
            tick_pos = p.copy()
        # comando del controller (dritto al goal) arriva lat dopo il tick
        arrival = abs((t - t_tick) - lat) < DT / 2
        fast_check = mode == "fast" and t + 1e-9 >= next_fast
        if arrival or fast_check:
            if arrival:
                v_in, w_in = V_DES, 0.0
                raw = (v_in, w_in)
            else:
                v_in, w_in = raw_cmd
                next_fast = t + 0.05
            if arrival:
                raw_cmd = raw
                if mode == "fast":
                    next_fast = t + 0.05
            vel_est = (tick_pos - prev_tick) / TICK
            if mode == "ideal":
                pp = p
            elif mode == "ros":
                pp = tick_pos
            elif mode == "extrap":
                pp = tick_pos + vel_est * (t - t_tick)
            else:   # fast: pose a 50 Hz -> eta' <= 0.02 s
                pp = (peds0 + vels * (math.floor(t / 0.02) * 0.02)) + vel_est * (t - math.floor(t / 0.02) * 0.02)
            # nel modo fast il comando viene tenuto finche' arriva il prossimo: orizzonte = tempo al prossimo controllo
            t_cmd = 0.05 if mode == "fast" else TICK
            dt_since = (t - t_last) if t_last is not None else TICK
            idx = unsafe_people(x, max(v_in, 0.0), w_in, pp, vel_est, t_cmd=t_cmd, a_dec=A_DEC,
                                a_ped=0.0, clearance_l=L_CLEAR, margin=0.1, away_only=away)
            if idx:
                vo, wo = brake_command(v_last, dt_since, A_DEC, w_in, rotate_when_stopped=away)
                vo = min(vo, v_in)
                res["brakes"] += 1
            else:
                vo, wo = v_in, w_in
            cmd = (vo, wo); v_last, t_last = vo, t
        # base: limiti di accelerazione
        v = min(cmd[0], v + A_ACC * DT) if cmd[0] >= v else max(cmd[0], v - A_DEC * DT)
        x = x + np.array([v * math.cos(x[2]) * DT, v * math.sin(x[2]) * DT, cmd[1] * DT])
        res["dist"] += v * DT
        d = np.linalg.norm(p - x[:2], axis=1).min()
        res["min_d"] = min(res["min_d"], float(d))
        c = d < L_CLEAR
        if c and not in_contact:
            if v > 0.05:
                res["contact_moving"] += 1; res["v_at_contact"] = max(res["v_at_contact"], v)
            else:
                res["contact_still"] += 1
        in_contact = c
    return res


def scenarios(rng, n=400):
    """Pedone singolo a velocita' costante 0.8-1.6 m/s che incontra il robot: frontale (con offset
    laterale), incrocio a 30-150 gradi, sorpasso da dietro, persona ferma sulla traiettoria."""
    out = []
    for i in range(n):
        kind = ["frontale", "incrocio", "da dietro", "fermo"][i % 4]
        sp = rng.uniform(0.8, 1.6)
        if kind == "frontale":
            y = rng.uniform(-0.6, 0.6); x0 = rng.uniform(6, 12)
            out.append((kind, [(x0, y)], [(-sp, 0.0)]))
        elif kind == "incrocio":
            ang = math.radians(rng.uniform(30, 150)) * rng.choice([-1, 1])
            xm = rng.uniform(3, 8)                       # punto d'incontro sulla retta del robot
            tm = xm / V_DES + rng.uniform(-1.0, 1.0)     # quando ci arriva il pedone
            d = np.array([math.cos(ang), math.sin(ang)])
            p0 = np.array([xm, 0.0]) - d * sp * tm
            out.append((kind, [tuple(p0)], [tuple(d * sp)]))
        elif kind == "da dietro":
            sp = rng.uniform(1.3, 1.8)
            out.append((kind, [(-rng.uniform(2, 4), rng.uniform(-0.4, 0.4))], [(sp, 0.0)]))
        else:
            out.append((kind, [(rng.uniform(4, 10), rng.uniform(-0.5, 0.5))], [(0.0, 0.0)]))
    return out


if __name__ == "__main__":
    rng = np.random.default_rng(52)
    SC = scenarios(rng)
    rows = {}
    for mode, lat in [("ideal", 0.0), ("ros", 0.1), ("ros", 0.25), ("ros", 0.38), ("extrap", 0.25), ("extrap", 0.38),
                      ("fast", 0.25)]:
        key = f"{mode} L={lat:.2f}"
        agg = {}
        for kind, p0, v0 in SC:
            r = episode(p0, v0, mode, lat)
            a = agg.setdefault(kind, dict(n=0, moving=0, still=0, vmax=0.0, min_d=[]))
            a["n"] += 1; a["moving"] += int(r["contact_moving"] > 0); a["still"] += int(r["contact_still"] > 0)
            a["vmax"] = max(a["vmax"], r["v_at_contact"]); a["min_d"].append(r["min_d"])
        rows[key] = {k: dict(n=a["n"], moving=a["moving"], still=a["still"], vmax=round(a["vmax"], 2),
                             min_d_p5=round(float(np.percentile(a["min_d"], 5)), 2)) for k, a in agg.items()}
        print(key, "  ".join(f"{k}: moto {a['moving']}/{a['n']} (v<={a['vmax']:.2f}) fermo {a['still']}"
                             for k, a in rows[key].items()), flush=True)
    json.dump(rows, open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "ros_timing_check.json"), "w"), indent=1)
