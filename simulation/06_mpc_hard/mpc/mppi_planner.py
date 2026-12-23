"""Pianificatore MPPI di alto livello per l'MPC v2 (rev. 2026-12-22, prova a due livelli).

L'MPPI campiona K sequenze di comandi (v, w) dell'uniciclo su un orizzonte T_P piu' lungo di
quello dell'MPC, le valuta con un costo che contiene le stesse regioni calibrate dei vincoli
dell'MPC (in versione soft e gonfiata) e restituisce un piano. L'MPC resta l'unico responsabile
dei vincoli: il piano MPPI entra solo come soluzione iniziale (modo "warm") o anche come
riferimento nel costo (modo "track", peso W_TRACK in unicycle_nmpc_v2). Garanzia invariata.

Costo di un campione (unita' ~ secondi):
  progresso: W_GOAL * dt * |p - goal| / v_max a ogni passo + W_TERM * |p_M - goal| / v_max
  persone:   regione vera (r' S r < q2, come il vincolo dell'MPC) con robot in moto: W_HARD * dt;
             regione gonfiata di INFL (raggio): W_SOFT * dt * relu(1 - m / INFL^2)^2;
             robot fermo (v < EPS_V): stessi termini x STILL (passive safety)
             oltre l'orizzonte del predittore la persona prosegue a velocita' costante con la
             regione dell'ultimo offset; i termini sono scontati con exp(-(t - N DT) / TAU)
  bordi:     W_HARD * dt * relu(d - n.p) (semipiani)
  comandi:   W_DU * sum |du|^2 (liscezza)
"""
import os

import numpy as np

K = int(os.environ.get("PACER_MPPI_K", "512"))
DT_P = float(os.environ.get("PACER_MPPI_DT", "0.2"))
T_P = float(os.environ.get("PACER_MPPI_T", "4.8"))
ITERS = int(os.environ.get("PACER_MPPI_ITERS", "2"))
LAMBDA = float(os.environ.get("PACER_MPPI_LAMBDA", "1.0"))   # temperatura relativa (vedi _weights)
SIG_V = float(os.environ.get("PACER_MPPI_SIG_V", "0.35"))    # [m/s]
SIG_W = float(os.environ.get("PACER_MPPI_SIG_W", "0.9"))     # [rad/s]
W_GOAL = float(os.environ.get("PACER_MPPI_W_GOAL", "1.0"))
W_TERM = float(os.environ.get("PACER_MPPI_W_TERM", "2.0"))
W_HARD = float(os.environ.get("PACER_MPPI_W_HARD", "200.0"))
W_SOFT = float(os.environ.get("PACER_MPPI_W_SOFT", "20.0"))
INFL = float(os.environ.get("PACER_MPPI_INFL", "1.3"))
STILL = float(os.environ.get("PACER_MPPI_STILL", "0.05"))
TAU = float(os.environ.get("PACER_MPPI_TAU", "1.5"))         # [s] sconto oltre l'orizzonte del predittore
W_DU = float(os.environ.get("PACER_MPPI_W_DU", "0.05"))
# piani fermi (rev. 2026-12-22, prove 3 e 4 del rapporto sulla letteratura):
# RISK=prob: oltre T_HARD le regioni calibrate escono dal costo MPPI e al loro posto entra la probabilita'
#   di contatto stimata dal predittore, W_PROB * dt * sum_j exp(-m_j / 2), con m_j distanza di Mahalanobis
#   (covarianza del predittore, senza quantile) del bordo del robot (L = CLR) dal centro della persona
# W_IDLE: costo [s/s] di ogni istante fermo (tempo perso); il cost-to-go terminale e' W_TERM (sopra)
RISK = os.environ.get("PACER_MPPI_RISK", "region")
T_HARD = float(os.environ.get("PACER_MPPI_T_HARD", "0.8"))
W_PROB = float(os.environ.get("PACER_MPPI_W_PROB", "30.0"))
CLR = float(os.environ.get("PACER_MPPI_CLR", "0.6"))
W_IDLE = float(os.environ.get("PACER_MPPI_W_IDLE", "0.0"))
KEEP = int(os.environ.get("PACER_MPPI_KEEP", "0"))   # campioni da conservare per i video (0 = nessuno)
EPS_V = 0.05

_STATE = {}      # nominale del ciclo prima: U (M, 2), goal, stato atteso al ciclo dopo


def reset():
    _STATE.clear()


def _ped_tensors(obstacles, N, DT, ts):
    """Per ogni ostacolo e istante ts: centro (J, M, 2), S (J, M, 2, 2), q2 (J, M), sconto (M,)."""
    tk = DT * np.arange(0, N + 1)
    MU, SI, Q2 = [], [], []
    kk = np.clip(np.ceil(ts / DT - 1e-9).astype(int), 1, N) - 1     # offset (0-based) della regione
    for o in obstacles:
        q2 = np.asarray(o["q2"][:N], float)
        if not np.any(q2 > 0):
            continue
        mu = np.vstack([np.asarray(o["mu0"], float)[None], np.asarray(o["mu"][:N], float)])
        Si = np.asarray(o["Sigma_inv"][:N], float)
        vel = (mu[-1] - mu[-2]) / DT
        ext = np.maximum(ts - tk[-1], 0.0)
        px = np.interp(ts, tk, mu[:, 0]) + ext * vel[0]
        py = np.interp(ts, tk, mu[:, 1]) + ext * vel[1]
        # offset spenti (q2 = 0, p.es. pedoni senza predizione dopo k=1): oltre l'ultimo acceso niente
        last = int(np.nonzero(q2 > 0)[0][-1])
        q2k = np.where(kk <= last, q2[np.minimum(kk, N - 1)], 0.0)
        if last == N - 1:
            q2k = np.where(ts > tk[-1], q2[-1], q2k)
        MU.append(np.stack([px, py], 1)); SI.append(Si[kk]); Q2.append(q2k)
    disc = np.where(ts > N * DT, np.exp(-(ts - N * DT) / TAU), 1.0)
    if not MU:
        return np.zeros((0, len(ts), 2)), np.zeros((0, len(ts), 2, 2)), np.zeros((0, len(ts))), disc
    return np.array(MU), np.array(SI), np.array(Q2), disc


def _rollout(x0, v_mis, w_mis, U, v_max, om_max, a_acc, a_dec, alpha):
    """U (K, M, 2) richiesti -> comandi ammissibili (limiti e accelerazioni) e posizioni (K, M, 2)."""
    Kc, M, _ = U.shape
    v = np.full(Kc, max(v_mis, 0.0)); w = np.full(Kc, float(w_mis))
    px = np.full(Kc, x0[0]); py = np.full(Kc, x0[1]); th = np.full(Kc, x0[2])
    Ua = np.empty_like(U); P = np.empty((Kc, M, 2))
    for m in range(M):
        v = np.clip(np.clip(U[:, m, 0], v - a_dec * DT_P, v + a_acc * DT_P), 0.0, v_max)
        w = np.clip(np.clip(U[:, m, 1], w - alpha * DT_P, w + alpha * DT_P), -om_max, om_max)
        px = px + v * np.cos(th) * DT_P; py = py + v * np.sin(th) * DT_P; th = th + w * DT_P
        Ua[:, m, 0] = v; Ua[:, m, 1] = w; P[:, m, 0] = px; P[:, m, 1] = py
    return Ua, P


def _cost(P, Ua, goal, v_max, peds, halfplanes):
    MU, SI, Q2, disc = peds
    dg = np.linalg.norm(P - goal[None, None], axis=2)                        # (K, M)
    c = W_GOAL * DT_P * dg.sum(1) / v_max + W_TERM * dg[:, -1] / v_max
    if W_IDLE > 0:
        c += W_IDLE * DT_P * (Ua[:, :, 0] <= EPS_V).sum(1)
    du = np.diff(Ua, axis=1)
    c += W_DU * (du ** 2).sum((1, 2))
    moving = np.where(Ua[:, :, 0] > EPS_V, 1.0, STILL)                       # (K, M)
    n_hard = np.zeros(len(P))
    if len(MU):
        r = P[:, None] - MU[None]                                            # (K, J, M, 2)
        m = np.einsum("kjmi,jmil,kjml->kjm", r, SI, r)
        q2 = Q2[None]
        on = q2 > 0
        mq = np.where(on, m / np.maximum(q2, 1e-12), np.inf)
        hard = (mq < 1.0).any(1)                                             # (K, M)
        soft = (np.maximum(0.0, 1.0 - mq / INFL ** 2) ** 2).sum(1)
        if RISK == "prob":
            near = (DT_P * np.arange(1, P.shape[1] + 1)) <= T_HARD + 1e-9         # (M,) regioni solo all'inizio
            dist = np.linalg.norm(r, axis=3)
            m_eff = m * np.maximum(0.0, 1.0 - CLR / np.maximum(dist, 1e-6)) ** 2
            prob = np.where(on, np.exp(-0.5 * m_eff), 0.0).sum(1)              # (K, M)
            risk = np.where(near[None], W_HARD * hard + W_SOFT * soft, W_PROB * prob)
            c += DT_P * (risk * moving * disc[None]).sum(1)
            n_hard = (hard & near[None] & (Ua[:, :, 0] > EPS_V)).sum(1)
        else:
            c += DT_P * ((W_HARD * hard + W_SOFT * soft) * moving * disc[None]).sum(1)
            n_hard = (hard & (Ua[:, :, 0] > EPS_V)).sum(1)
    for nx, ny, d in halfplanes:
        c += W_HARD * DT_P * np.maximum(0.0, d - (nx * P[:, :, 0] + ny * P[:, :, 1])).sum(1)
    return c, n_hard


def _weights(c):
    cmin = float(c.min())
    lam = LAMBDA * max(float(np.percentile(c, 10)) - cmin, 1e-3)
    w = np.exp(-(c - cmin) / lam)
    return w / w.sum()


def _heading_seq(x0, goal, v_max, om_max, M):
    """Sequenza di riferimento: girarsi verso il goal e andare a v_max (campioni 'diretti')."""
    U = np.zeros((M, 2)); th = x0[2]; p = np.array(x0[:2], float)
    for m in range(M):
        err = (np.arctan2(goal[1] - p[1], goal[0] - p[0]) - th + np.pi) % (2 * np.pi) - np.pi
        w = float(np.clip(2.0 * err, -om_max, om_max))
        v = v_max * max(0.0, np.cos(err))
        U[m] = (v, w)
        th += w * DT_P; p = p + v * DT_P * np.array([np.cos(th), np.sin(th)])
    return U


def plan(x0, v_mis, w_mis, goal, obstacles, N, DT, v_max, om_max, a_acc, a_dec, alpha,
         halfplanes=(), seed=None):
    """Ritorna dict(u (N, 2) a passo DT, ref (N, 2) posizioni a t = DT..N DT, traj (M, 2), cost, n_hard,
    best_used)."""
    x0 = np.asarray(x0, float); goal = np.asarray(goal, float)
    M = int(round(T_P / DT_P)); s = max(1, int(round(DT / DT_P)))
    ts = DT_P * np.arange(1, M + 1)
    peds = _ped_tensors(obstacles, N, DT, ts)
    rng = np.random.default_rng(seed)
    # nominale: quello del ciclo prima traslato di un passo DT, se il robot e' dove ci si aspettava
    st = _STATE
    if (st and np.allclose(st["goal"], goal) and np.linalg.norm(st["x_next"][:2] - x0[:2]) < 0.5
            and st["U"].shape[0] == M):
        U_nom = np.vstack([st["U"][s:], np.repeat(st["U"][-1:], s, 0)])
    else:
        U_nom = _heading_seq(x0, goal, v_max, om_max, M)
    U_head = _heading_seq(x0, goal, v_max, om_max, M)
    sig = np.array([SIG_V, SIG_W])
    best = None
    for it in range(ITERS):
        n1 = K // 2; n2 = K // 4; n3 = K - n1 - n2
        eps = rng.normal(size=(K, M, 2)) * sig
        # rumore correlato nel tempo (media mobile su 3 passi): comandi piu' lisci
        eps = (eps + np.roll(eps, 1, axis=1) + np.roll(eps, 2, axis=1)) / np.sqrt(3.0)
        U = np.empty((K, M, 2))
        U[:n1] = U_nom[None] + eps[:n1]
        U[n1:n1 + n2] = U_head[None] + eps[n1:n1 + n2]
        U[n1 + n2:] = U_nom[None] + 2.5 * eps[n1 + n2:]                # esplorazione larga
        U[0] = U_nom; U[1] = U_head; U[2] = 0.0                       # nominale, diretto, frenata
        Ua, P = _rollout(x0, v_mis, w_mis, U, v_max, om_max, a_acc, a_dec, alpha)
        c, nh = _cost(P, Ua, goal, v_max, peds, halfplanes)
        i_b = int(np.argmin(c))
        if best is None or c[i_b] < best[0]:
            best = (float(c[i_b]), Ua[i_b].copy(), int(nh[i_b]))
        wts = _weights(c)
        U_nom = np.einsum("k,kmi->mi", wts, Ua)
    if KEEP > 0:      # video: campioni dell'ultima iterazione, i KEEP piu' pesanti e altrettanti a caso
        i_top = np.argsort(wts)[-KEEP:]
        i_rnd = rng.choice(K, size=min(KEEP, K), replace=False)
        plan.samples = dict(top=P[i_top].tolist(), top_w=(wts[i_top] / wts.max()).tolist(), rnd=P[i_rnd].tolist())
    Ua_n, P_n = _rollout(x0, v_mis, w_mis, U_nom[None], v_max, om_max, a_acc, a_dec, alpha)
    c_n, nh_n = _cost(P_n, Ua_n, goal, v_max, peds, halfplanes)
    # la media pesata di campioni che passano da lati diversi puo' finire addosso a una persona:
    # in quel caso si usa il campione migliore
    best_used = bool(c_n[0] > best[0] + 1e-9 and (nh_n[0] > 0 or c_n[0] > 1.2 * best[0]))
    U_out = best[1] if best_used else Ua_n[0]
    Ua_o, P_o = _rollout(x0, v_mis, w_mis, U_out[None], v_max, om_max, a_acc, a_dec, alpha)
    U_out, P_o = Ua_o[0], P_o[0]
    c_o, nh_o = _cost(P_o[None], U_out[None], goal, v_max, peds, halfplanes)
    # comandi a passo DT (media dei sotto-passi) e riferimento alle posizioni a t = k DT
    u = U_out[:N * s].reshape(N, s, 2).mean(1) if M >= N * s else np.zeros((N, 2))
    ref = P_o[s - 1::s][:N]
    th1 = x0[2] + U_out[:s, 1].sum() * DT_P
    _STATE.update(U=U_out.copy(), goal=goal.copy(), x_next=np.array([P_o[s - 1, 0], P_o[s - 1, 1], th1]))
    stop = bool(U_out[:, 0].max() < 0.1)       # piano "fermati": mai sopra 0.1 m/s su tutto l'orizzonte
    plan.last = dict(cost=float(c_o[0]), n_hard=int(nh_o[0]), best_used=best_used, n_peds=len(peds[0]), stop=stop)
    return dict(u=u, ref=ref, traj=P_o, cost=float(c_o[0]), n_hard=int(nh_o[0]), best_used=best_used, stop=stop)


plan.last = None
plan.samples = None


def warm_start(u, v_mis, w_mis, v_max, om_max, a_acc, a_dec, alpha, DT, terminal_stop=True):
    """Piano MPPI (N, 2) reso compatibile con i limiti dell'MPC (accelerazioni, arresto terminale)."""
    N = len(u); out = np.zeros((N, 2)); v, w = max(v_mis, 0.0), float(w_mis)
    for k in range(N):
        cap = a_dec * DT * (N - 1 - k) if terminal_stop else v_max
        v = float(np.clip(min(u[k, 0], cap), v - a_dec * DT, v + a_acc * DT))
        v = max(0.0, min(v, v_max))
        w = float(np.clip(np.clip(u[k, 1], w - alpha * DT, w + alpha * DT), -om_max, om_max))
        out[k] = (v, w)
    return out
