"""NMPC uniciclo v2 (rev. 2026-11-17, nota di revisione §3r). Stessa idea di
unicycle_nmpc.py (vincoli rigidi sulle regioni calibrate), con quattro correzioni:

1. Limiti di accelerazione: v_k - v_{k-1} in [-A_DEC*dt, A_ACC*dt], |w_k - w_{k-1}| <= ALPHA*dt,
   a partire dalla velocita' misurata (v_mis, w_mis).
2. Vincoli fra i campioni: in ogni intervallo [t_k, t_{k+1}] (k = 0..N-1, con p_0 = posizione
   attuale e mu_0 = posizione attuale della persona) il vincolo vale in s = 1/3, 2/3, 1 con moto
   relativo lineare e la regione dell'offset k+1. Copre anche il primo tratto, quello che si
   esegue davvero. Fra due punti consecutivi (al massimo v_max*dt/3 = 0.21 m) l'intrusione
   possibile in una regione di raggio R e' R - sqrt(R^2 - 0.107^2) < 0.6 cm per R >= 1 m.
   Il punto s = 0 del primo intervallo (posizione attuale, non controllabile) e' escluso:
   un vincolo su di esso renderebbe il problema infattibile appena una persona e' vicina.
   I bordi (marciapiede) sono semipiani n.p >= d, non dischi.
   Passive safety: negli intervalli in cui il robot e' fermo (v_k < EPS_V) il vincolo verso le
   persone e' rilasciato linearmente: una persona che va addosso a un robot fermo non e' una
   collisione attiva. Senza questo rilascio l'arresto terminale e' infattibile davanti a un
   flusso contrario (marciapiede): il robot fermo cadrebbe nelle regioni future di chi arriva.
3. Vincolo terminale di arresto v_{N-1} = 0: ogni piano finisce con il robot fermo, e la
   frenata rispetta le regioni. Il piano traslato piu' uno stop in coda e' un candidato
   fattibile al ciclo dopo, salvo persone la cui nuova regione cade sul punto di arresto
   (fattibilita' ricorsiva nel senso della passive safety).
4. CasADi + IPOPT con derivate esatte e multi-start (piano precedente traslato, rettilineo,
   curva a sinistra, curva a destra): si tiene la soluzione fattibile di costo minimo.
   Ottimalita' locale; la sicurezza e' garantita dal controllo esplicito e dal ripiego.

Costo sociale opzionale (punto 5, PACER_SOCIAL): vedi social_terms().
Ostacoli statici (costmap Nav2, ROS2): costo soft relu(d_safe - d)^2 su tutto l'orizzonte,
fino a S_MAX punti, come in unicycle_nmpc.py. Parametri modificabili con configure() (nodo
ROS2) o con variabili d'ambiente (benchmark).

Interfaccia: solve_step(x0, v_mis, w_mis, goal, obstacles, N, v_max, omega_max, u_warm)
-> (u0, ok, u_full, margin, status), status in {optimal, fallback_stop, fallback_evasive,
infeasible}. obstacles: lista di dict {mu0: (2,), mu: (N,2), Sigma_inv: (N,2,2), q2: (N,)}
(q2 = 0 disattiva il vincolo a quell'offset).
"""
import os
import time

import numpy as np
import casadi as ca

DT = 0.4
A_ACC = float(os.environ.get("PACER_A_ACC", "1.0"))     # [m/s^2]
A_DEC = float(os.environ.get("PACER_A_DEC", "1.5"))     # [m/s^2], uguale a ESTOP_A
ALPHA = float(os.environ.get("PACER_ALPHA_W", "3.0"))   # [rad/s^2]
TERMINAL_STOP = os.environ.get("PACER_TERMINAL", "1") == "1"
# multi-start: "lazy" = alternative solo se la prima soluzione non e' fattibile; "full" = sempre
MULTISTART = os.environ.get("PACER_MULTISTART", "lazy")
WEIGHTS = (6.0, 0.15, 0.02, 0.05)   # goal finale, goal lungo il piano, |u|^2, |du|^2 (come v1)
BUCKETS = (8, 16, 32, 64)            # numero di ostacoli: solutori compilati per taglia fissa
SUBS = (1.0 / 3.0, 2.0 / 3.0, 1.0)   # punti di controllo in ogni intervallo
EPS_V = 0.05                         # [m/s] sotto questa velocita' il robot e' "fermo"
H_MAX = 4                            # semipiani (bordi)
S_MAX = 32                           # ostacoli statici (costo soft)
W_STATIC = float(os.environ.get("PACER_W_STATIC", "4000.0"))

_CACHE = {}
_DUMP = os.environ.get("PACER_DUMP")   # file pickle dei problemi (profilazione offline)


def set_dt(dt):
    global DT
    DT = dt
    _CACHE.clear()


def configure(**kw):
    """Imposta i parametri del modulo (nomi come le costanti: A_ACC, A_DEC, ALPHA,
    TERMINAL_STOP, MULTISTART, WEIGHTS, SOCIAL, W_COMFORT, D_COMFORT, W_SIDE, W_FRONT,
    W_PATH, W_STATIC, EPS_V) e svuota la cache dei solutori."""
    g = globals()
    for k, v in kw.items():
        if k not in g:
            raise KeyError(f"parametro sconosciuto: {k}")
        g[k] = v
    _CACHE.clear()


def _build(N, J, social):
    """Solutore IPOPT per N passi e J ostacoli (taglia fissa, slot vuoti con q2 = 0)."""
    U = ca.SX.sym("U", 2 * N)
    npar = 3 + 2 + 2 + 4 + J * (2 + N * 2 + N * 4 + N) + 3 * H_MAX + 3 * S_MAX + (1 if social else 0)
    P = ca.SX.sym("P", npar)
    x0, um, goal = P[0:3], P[3:5], P[5:7]
    path_dir, path_org = P[7:9], P[9:11]   # retta del percorso globale (costo sociale, punto 5)
    off = 11
    px, py, th = x0[0], x0[1], x0[2]
    pos = [ca.vertcat(px, py)]
    for k in range(N):
        v, w = U[2 * k], U[2 * k + 1]
        px = px + v * ca.cos(th) * DT
        py = py + v * ca.sin(th) * DT
        th = th + w * DT
        pos.append(ca.vertcat(px, py))
    w_goal, w_stage, w_u, w_du = WEIGHTS
    J_cost = w_goal * ca.sumsqr(pos[-1] - goal)
    for k in range(1, N + 1):
        J_cost += w_stage * ca.sumsqr(pos[k] - goal)
    J_cost += w_u * ca.sumsqr(U)
    for k in range(1, N):
        J_cost += w_du * ca.sumsqr(U[2 * k:2 * k + 2] - U[2 * k - 2:2 * k])

    g, lbg, ubg = [], [], []
    # 1) limiti di accelerazione (lineari)
    prev_v, prev_w = um[0], um[1]
    for k in range(N):
        g += [U[2 * k] - prev_v, U[2 * k + 1] - prev_w]
        lbg += [-A_DEC * DT, -ALPHA * DT]
        ubg += [A_ACC * DT, ALPHA * DT]
        prev_v, prev_w = U[2 * k], U[2 * k + 1]
    n_rate = len(g)
    # 2) vincoli sui segmenti, uno per ostacolo e intervallo
    soc_obs = []
    for j in range(J):
        mu0 = P[off:off + 2]; off += 2
        mu = ca.reshape(P[off:off + 2 * N], 2, N); off += 2 * N
        Si = P[off:off + 4 * N]; off += 4 * N
        q2 = P[off:off + N]; off += N
        prev_mu = mu0
        for k in range(N):
            S = ca.reshape(Si[4 * k:4 * k + 4], 2, 2)
            a = pos[k] - prev_mu
            b = (pos[k + 1] - mu[:, k]) - a
            moving = 1 - ca.fmax(0, 1 - U[2 * k] / EPS_V)     # 0 da fermo, 1 sopra EPS_V
            for sf in SUBS:
                r = a + sf * b
                g.append(ca.mtimes([r.T, S, r]) - q2[k] * moving)
                lbg.append(0.0); ubg.append(ca.inf)
            prev_mu = mu[:, k]
        soc_obs.append((mu, Si, q2))
    for h in range(H_MAX):
        nx, ny, d = P[off], P[off + 1], P[off + 2]; off += 3
        for k in range(N):
            for sf in SUBS:
                p = pos[k] + sf * (pos[k + 1] - pos[k])
                g.append(nx * p[0] + ny * p[1] - d)
                lbg.append(0.0); ubg.append(ca.inf)
    for s_ in range(S_MAX):
        sx, sy, ds = P[off], P[off + 1], P[off + 2]; off += 3
        for k in range(1, N + 1):
            dd = ca.sqrt((pos[k][0] - sx) ** 2 + (pos[k][1] - sy) ** 2 + 1e-9)
            J_cost += W_STATIC * ca.fmax(0, ds - dd) ** 2
    if social:
        J_cost += social_terms(pos, U, soc_obs, path_dir, path_org, P[off], N)
    nlp = {"x": U, "p": P, "f": J_cost, "g": ca.vertcat(*g)}
    opts = {"ipopt.print_level": 0, "print_time": 0, "ipopt.max_iter": 50, "ipopt.tol": 1e-5,
            "ipopt.acceptable_tol": 1e-3, "ipopt.acceptable_iter": 5, "ipopt.sb": "yes"}
    solver = ca.nlpsol("mpc", "ipopt", nlp, opts)
    gfun = ca.Function("g", [U, P], [ca.vertcat(*g)])
    return solver, gfun, np.array(lbg), np.array(ubg), n_rate


# --- costo sociale (punto 5) -------------------------------------------------------------
W_COMFORT = float(os.environ.get("PACER_W_COMFORT", "2.0"))
D_COMFORT = float(os.environ.get("PACER_D_COMFORT", "1.2"))   # [m] distanza sociale desiderata
W_SIDE = float(os.environ.get("PACER_W_SIDE", "0.5"))
W_FRONT = float(os.environ.get("PACER_W_FRONT", "1.0"))
W_PATH = float(os.environ.get("PACER_W_PATH", "0.5"))


def social_terms(pos, U, obs, path_dir, path_org, on, N):
    """Termini soft, moltiplicati per il flag `on` (parametro, 0 o 1):
    - comfort: penalita' quadratica se la distanza dal centro predetto e' sotto D_COMFORT;
    - lato: circolazione a destra. Incrociando o sorpassando, chi tiene la destra lascia la
      persona alla propria sinistra, cioe' il robot sta alla SINISTRA della persona rispetto
      alla direzione di lei: si penalizza il robot alla destra della persona (prodotto
      vettoriale < 0), solo entro circa 3 m;
    - fronte: penalita' per stare davanti alla persona entro 2 m nella sua direzione di moto;
    - percorso: penalita' sullo scostamento laterale dalla retta del percorso globale
      (path_org, path_dir)."""
    c = 0
    for mu, Si, q2 in obs:
        active = ca.if_else(q2[0] > 0, 1, 0)       # slot vuoti e vincoli spenti non contano
        for k in range(N):
            r = pos[k + 1] - mu[:, k]
            d2 = ca.sumsqr(r)
            c += W_COMFORT * active * ca.fmax(0, D_COMFORT ** 2 - d2) ** 2
            dk = mu[:, k] - (mu[:, k - 1] if k > 0 else mu[:, k])
            if k == 0:
                dk = mu[:, 1] - mu[:, 0]
            nd = dk / ca.sqrt(ca.sumsqr(dk) + 1e-6)
            cross = nd[0] * r[1] - nd[1] * r[0]          # > 0: robot alla sinistra della persona
            near = ca.exp(-d2 / 9.0)
            c += W_SIDE * active * near * ca.fmax(0, -cross) ** 2
            along = nd[0] * r[0] + nd[1] * r[1]          # > 0: robot davanti alla persona
            c += W_FRONT * active * ca.exp(-d2 / 4.0) * ca.fmax(0, along) ** 2
    # scostamento laterale dalla retta del percorso globale
    for k in range(1, N + 1):
        r = pos[k] - path_org
        lat = path_dir[0] * r[1] - path_dir[1] * r[0]
        c += W_PATH * lat ** 2
    return on * c


SOCIAL = os.environ.get("PACER_SOCIAL", "0") == "1"


def _get(N, J):
    Jb = next((b for b in BUCKETS if b >= J), J)
    key = (N, Jb, SOCIAL, DT)
    if key not in _CACHE:
        _CACHE[key] = _build(N, Jb, SOCIAL)
    return _CACHE[key], Jb


def _params(x0, um, goal, obstacles, N, Jb, path_dir, path_org, halfplanes=(), statics=()):
    parts = [np.asarray(x0, float), np.asarray(um, float), np.asarray(goal, float),
             np.asarray(path_dir, float), np.asarray(path_org, float)]
    for o in obstacles:
        # mu (N,2) riga per riga = colonne della reshape column-major di CasADi
        parts += [np.asarray(o["mu0"], float), np.asarray(o["mu"][:N], float).ravel(),
                  np.asarray(o["Sigma_inv"][:N], float).transpose(0, 2, 1).reshape(-1),
                  np.asarray(o["q2"][:N], float)]
    far = np.array([1e4, 1e4])
    for _ in range(Jb - len(obstacles)):
        parts += [far, np.tile(far, N), np.tile(np.eye(2).ravel(), N), np.zeros(N)]
    hp = list(halfplanes)[:H_MAX]
    for nx, ny, d in hp:
        parts.append(np.array([nx, ny, d], float))
    for _ in range(H_MAX - len(hp)):
        parts.append(np.array([0.0, 0.0, -1.0]))      # 0 >= -1: sempre soddisfatto
    st = list(statics)
    if len(st) > S_MAX:       # tiene i piu' vicini al robot
        st.sort(key=lambda o: (o[0] - x0[0]) ** 2 + (o[1] - x0[1]) ** 2)
        st = st[:S_MAX]
    for sx, sy, ds in st:
        parts.append(np.array([sx, sy, ds], float))
    for _ in range(S_MAX - len(st)):
        parts.append(np.array([1e4, 1e4, 0.0]))       # d_safe = 0: nessun costo
    if SOCIAL:
        parts.append(np.array([1.0]))
    return np.concatenate(parts)


def rollout(x0, u):
    px, py, th = x0
    out = []
    for v, w in u:
        px += v * np.cos(th) * DT; py += v * np.sin(th) * DT; th += w * DT
        out.append((px, py))
    return np.array(out)


def _inits(x0, um, goal, N, v_max, omega_max, u_warm):
    """Inizializzazioni del multi-start, tutte compatibili con i limiti di accelerazione."""
    v0, w0 = um
    cands = []
    if u_warm is not None and len(u_warm) == N:
        cands.append(np.array(u_warm, float))
    head = np.arctan2(goal[1] - x0[1], goal[0] - x0[0]) - x0[2]
    head = (head + np.pi) % (2 * np.pi) - np.pi
    turns = [float(np.clip(head / (N * DT), -omega_max, omega_max))]
    if MULTISTART != "0":
        turns += [0.8 * omega_max, -0.8 * omega_max]
    for wt in turns:
        u = np.zeros((N, 2)); v, w = v0, w0
        for k in range(N):
            # accelera verso 0.7 v_max, poi frena per l'arresto terminale
            k_left = N - 1 - k
            v_cap = A_DEC * DT * k_left if TERMINAL_STOP else v_max
            v = float(np.clip(min(0.7 * v_max, v_cap), v - A_DEC * DT, v + A_ACC * DT))
            v = max(0.0, min(v, v_max))
            w = float(np.clip(wt, w - ALPHA * DT, w + ALPHA * DT))
            u[k] = (v, w)
        cands.append(u)
    if MULTISTART == "0":
        cands = cands[:1]
    return cands


def solve_step(x0, v_mis, w_mis, goal, obstacles, N, v_max, omega_max, u_warm=None,
               feas_tol=1e-4, path_dir=None, path_org=None, halfplanes=(), statics=()):
    """statics: lista di (x, y, d_safe) per il costo soft degli ostacoli statici.
    path_org/path_dir: retta del percorso globale (default: dal robot verso il goal)."""
    if _DUMP:
        import pickle
        with open(_DUMP, "ab") as fh:
            pickle.dump(dict(x0=np.asarray(x0, float), v_mis=v_mis, w_mis=w_mis, goal=np.asarray(goal, float),
                             obstacles=obstacles, N=N, v_max=v_max, omega_max=omega_max, u_warm=u_warm,
                             path_dir=path_dir, path_org=path_org, halfplanes=list(halfplanes),
                             statics=list(statics)), fh)
    t0 = time.perf_counter()
    goal = np.asarray(goal, float)
    if path_dir is None:
        d = goal - np.asarray(x0[:2], float)
        path_dir = d / (np.linalg.norm(d) + 1e-9)
    if path_org is None:
        path_org = np.asarray(x0[:2], float)
    (solver, gfun, lbg, ubg, n_rate), Jb = _get(N, len(obstacles))
    P = _params(x0, (v_mis, w_mis), goal, obstacles, N, Jb, path_dir, path_org, halfplanes, statics)
    lbx = np.tile([0.0, -omega_max], N).astype(float)
    ubx = np.tile([v_max, omega_max], N).astype(float)
    if TERMINAL_STOP:
        ubx[2 * (N - 1)] = 0.0
    best = None
    for i_init, u_init in enumerate(_inits(x0, (v_mis, w_mis), goal, N, v_max, omega_max, u_warm)):
        if MULTISTART == "lazy" and best is not None and i_init >= 1:
            break
        x_init = np.clip(u_init.ravel(), lbx, ubx)
        try:
            sol = solver(x0=x_init, p=P, lbx=lbx, ubx=ubx, lbg=lbg, ubg=ubg)
        except RuntimeError:
            continue
        u = np.array(sol["x"]).ravel()
        gv = np.array(gfun(u, P)).ravel()
        viol = max(float(np.max(lbg - gv)), float(np.max(np.where(np.isfinite(ubg), gv - ubg, -np.inf))),
                   float(np.max(np.maximum(lbx - u, u - ubx))))
        if viol <= feas_tol:
            f = float(sol["f"])
            if best is None or f < best[0]:
                best = (f, u, float(np.min(gv[n_rate:])) if len(gv) > n_rate else np.inf)
    solve_step.last_time = time.perf_counter() - t0
    if best is not None:
        u_full = best[1].reshape(N, 2)
        return u_full[0].copy(), True, u_full, best[2], "optimal"
    return _fallback(x0, v_mis, w_mis, goal, obstacles, N, v_max, omega_max, P, gfun, n_rate, feas_tol)


solve_step.last_time = 0.0


def _brake_plan(v1, w1, N):
    u = np.zeros((N, 2)); v = v1
    u[0] = (v1, w1)
    for k in range(1, N):
        v = max(0.0, v - A_DEC * DT)
        u[k] = (v, 0.0)
    return u


def _fallback(x0, v_mis, w_mis, goal, obstacles, N, v_max, omega_max, P, gfun, n_rate, tol):
    """Nessuna soluzione fattibile: frenata massima (rispetta i limiti); se il suo primo
    intervallo viola un vincolo, griglia di primi comandi ammissibili seguiti da frenata,
    controllando il primo intervallo (l'unico nella garanzia per-istante)."""
    J = len(obstacles)

    def first_margin(u):
        gv = np.array(gfun(u.ravel(), P)).ravel()[n_rate:]
        ns = len(SUBS)
        Jb = (len(gv) - H_MAX * N * ns) // (N * ns)
        gob = gv[:Jb * N * ns].reshape(Jb, N, ns)[:J, 0, :]      # primo intervallo, ostacoli veri
        ghp = gv[Jb * N * ns:].reshape(H_MAX, N, ns)[:, 0, :]
        return float(min(np.min(gob) if J else np.inf, np.min(ghp)))

    vb = max(0.0, v_mis - A_DEC * DT)
    wb = float(np.clip(0.0, w_mis - ALPHA * DT, w_mis + ALPHA * DT))
    u = _brake_plan(vb, wb, N)
    m = first_margin(u)
    if m >= -tol:
        return u[0].copy(), True, u, m, "fallback_stop"
    best_ok, best_bad = None, None
    for v in np.linspace(max(0.0, v_mis - A_DEC * DT), min(v_max, v_mis + A_ACC * DT), 7):
        for w in np.linspace(max(-omega_max, w_mis - ALPHA * DT), min(omega_max, w_mis + ALPHA * DT), 9):
            u = _brake_plan(v, w, N)
            m = first_margin(u)
            if m >= -tol:
                d = float(np.linalg.norm(rollout(x0, u[:1])[0] - goal))
                if best_ok is None or d < best_ok[0]:
                    best_ok = (d, u, m)
            elif best_bad is None or m > best_bad[0]:
                best_bad = (m, u, m)
    if best_ok is not None:
        return best_ok[1][0].copy(), True, best_ok[1], best_ok[2], "fallback_evasive"
    return best_bad[1][0].copy(), False, best_bad[1], best_bad[2], "infeasible"
