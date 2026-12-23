"""Percorsi e import condivisi del benchmark closed-loop (rev. 2026-11-03).

Riusa senza modificarli i moduli di 00_common (SFM, predittore, score,
QUANTILE_TUPAC) e di 06_mpc_hard/mpc (pedoni live, NMPC SLSQP)."""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
CODE = os.path.abspath(os.path.join(HERE, ".."))
RESULTS = os.path.join(HERE, "results")

for sub in ("00_common/sfm", "00_common/predictor", "00_common/calibration", "06_mpc_hard/mpc"):
    p = os.path.join(CODE, sub)
    if p not in sys.path:
        sys.path.insert(0, p)

CONFIG = os.path.join(CODE, "00_common", "config.yaml")
PREDICTOR = os.path.join(RESULTS, "predictor_open_field.pt")
# D_cal: "" = SFM senza robot (prepare.py); "robot" = closed loop con robot reattivo
# (build_dcal_robot.py, rev. 2026-11-12, nota §3l)
DCAL_TAG = os.environ.get("PACER_DCAL", "")
# rev. 2026-11-13: tag generico, results/dcal_pools_<tag>.npz (es. "shy" per la demo Mondrian, §3o)
DCAL = os.path.join(RESULTS, f"dcal_pools_{DCAL_TAG}.npz" if DCAL_TAG else "dcal_pools.npz")

# Parametri della missione (uguali a 06_mpc_hard salvo dove indicato)
N_MPC = int(os.environ.get("PACER_N_MPC", "6"))   # orizzonte MPC = offset calibrati (alpha e delta divisi per N_MPC)
K_NEIGH = 6                # pedoni attivi massimi (J_bar del Teorema 3)
CUTOFF_M = 7.0             # raggio di interazione [m]
# Insieme attivo (rev. 2026-12-21). "knn" = i K_NEIGH piu' vicini entro CUTOFF_M (configurazione
# congelata dei run finali). "reach" = chi puo' intralciare il robot, senza tetto:
#   (a) garanzia: tutti entro rho_1 = L + R_robot(1) + V_PED_CAP*dt, cioe' chi puo' toccare il robot
#       al passo successivo comunque si muova (Assunzione ass:active);
#   (b) pianificazione: chi ha una regione predetta (raggio c_k = q_k + L/sqrt(lambda_min), estensione
#       c_k*sqrt(lambda_max)) raggiungibile dal robot entro l'orizzonte, stesso criterio di _prune.
ACTIVE_MODE = os.environ.get("PACER_ACTIVE", "knn")
if ACTIVE_MODE not in ("knn", "reach"):
    raise ValueError(f"PACER_ACTIVE sconosciuto: {ACTIVE_MODE}")
ACTIVE_MARGIN = 0.10       # [m] margine del criterio (b), come PRUNE_MARGIN
V_MAX, OMEGA_MAX = 1.6, 2.0
# Scena (rev. 2026-11-13, demo Mondrian §3o): "open" = open field con obiettivi casuali
# (benchmark v1-v13); "sidewalk" = marciapiede largo 6 m (y in [6, 12]) con persone nei due
# sensi lungo x; "crossing" = robot lungo y = 9, persone che attraversano in direzione y
# nella fascia x in [4, 14]. Nelle scene strutturate il robot va da (1, 9) a (17, 9).
SCENE = os.environ.get("PACER_SCENE", "open")
if SCENE not in ("open", "sidewalk", "crossing"):
    raise ValueError(f"PACER_SCENE sconosciuta: {SCENE}")
SIDEWALK_Y = (6.0, 12.0)
CROSS_X = (4.0, 14.0)
FLOW_EXT = 6.0     # i flussi entrano ed escono a 6 m oltre il campo 0..18 (fuori dalla missione)


def scene_box(S=18.0):
    """(xmin, xmax, ymin, ymax) dei muri SFM della scena."""
    if SCENE == "sidewalk":
        return (-FLOW_EXT - 0.5, S + FLOW_EXT + 0.5, *SIDEWALK_Y)
    if SCENE == "crossing":
        return (0.0, S, -FLOW_EXT - 0.5, S + FLOW_EXT + 0.5)
    return (0.0, S, 0.0, S)
A_POINT = (1.0, 1.0) if SCENE == "open" else (1.0, 9.0)
B_POINT = (17.0, 17.0) if SCENE == "open" else (17.0, 9.0)
GOAL_TOL = 0.5
MAX_STEPS = 260
CLEARANCE_L = 0.6          # L = raggio robot 0.3 + corpo pedone 0.3 [m]
ALPHA_TOT = float(os.environ.get("PACER_ALPHA_TOT", "0.1"))  # rischio totale sull'orizzonte (sweep via env)
DELTA = 0.1
ERRATIC = float(os.environ.get("PACER_ERRATIC", "0"))   # prob. per ciclo di cambio improvviso di obiettivo (stress)
SPLIT = os.environ.get("PACER_SPLIT", "front")   # default front dal 2026-11-11 (run v7); "uniform" per riprodurre v4-v6
ALPHA_LONG = float(os.environ.get("PACER_ALPHA_LONG", "0.1"))  # alpha_k per k>=2 con SPLIT=front (0.1 dal 2026-11-19, run v34)
SPAWN_CLEAR = 4.0         # [m] rigenerazione pedoni lontano dal robot
ROBOT_BODY_R = 0.3        # [m] raggio del robot come agente SFM (pedoni reattivi)
V_PED_CAP = 2.5           # [m/s] cap di velocita' del simulatore SFM (live_pedestrians.py)

# Mondrian (rev. 2026-11-12, nota §3j): gruppo = pedone isolato (0) / con almeno un vicino
# entro R_NEAR (1), calcolato sulla finestra del predittore all'ultimo istante osservato.
# Gruppi fissati a priori dalla diagnosi v9; D_cal per gruppo in results/dcal_groups.npz
R_NEAR = 2.0
DCAL_GROUPS = os.path.join(RESULTS, f"dcal_groups_{DCAL_TAG}.npz" if DCAL_TAG else "dcal_groups.npz")
N_GROUPS = 2
# feature di gruppo (rev. 2026-11-12, nota §3n): "near" = vicini nella finestra (§3k),
# "dist" = distanza dal robot < D_NEAR all'istante di emissione (funziona su SiT, §3m)
GROUP_FEAT = os.environ.get("PACER_GROUP", "near")
D_NEAR = 2.5
# Demo Mondrian (rev. 2026-11-13, nota §3o): persone "timide" verso il robot, come su SiT.
# La repulsione del robot sui pedoni SFM diventa A*ROBOT_A_MULT * exp((r - d) / (B*ROBOT_B_MULT)):
# reazione piu' forte e da piu' lontano di quella fra pedoni. Default 1 = benchmark v4-v12.
ROBOT_A_MULT = float(os.environ.get("PACER_ROBOT_A", "1"))
ROBOT_B_MULT = float(os.environ.get("PACER_ROBOT_B", "1"))
# missione lunga: il robot va A->B->A... per LAPS tratte (demo Mondrian, il tracker del
# gruppo vicino ha bisogno di molti score per adattarsi). Default 1 = benchmark.
LAPS = int(os.environ.get("PACER_LAPS", "1"))
# Stop d'emergenza (rev. 2026-11-16, nota §3q): strato deterministico sotto l'MPC. Se una
# persona e' entro d_stop dal robot, il robot frena con decelerazione ESTOP_A (velocita'
# angolare 0) invece di applicare il comando MPC. Raggio dipendente dalle velocita' di
# avvicinamento (componente radiale di robot e persona):
#   d_stop = L + margine + v_r*t_lat + v_r^2/(2a) + v_p*(t_lat + v/a)
# con t_lat = un ciclo (la posizione e' campionata ogni dt). Garantisce passive safety
# (contatto solo a robot fermo) se v_p resta costante durante la frenata.
# PACER_ESTOP: "0" spento, "1" raggio radiale (v15-v16), "cv" traiettoria (v17, sotto)
ESTOP_MODE = os.environ.get("PACER_ESTOP", "0")
ESTOP = ESTOP_MODE != "0"
# Stop "cv" (rev. 2026-11-17, nota §3q): dopo aver applicato il comando per un ciclo il robot
# deve potersi fermare (decelerazione ESTOP_A, in linea retta) senza toccare nessuna persona,
# che si muove a velocita' costante con una deviazione fino a ESTOP_APED*tau^2/2 (accelerazione
# limitata). Se il comando non lo permette, frenata d'emergenza. Le persone che camminano
# parallele o si allontanano non attivano lo stop, a differenza del raggio radiale.
ESTOP_APED = float(os.environ.get("PACER_ESTOP_APED", "1.0"))    # [m/s^2]
ESTOP_A = float(os.environ.get("PACER_ESTOP_A", "1.5"))           # [m/s^2] decelerazione reale
ESTOP_MARGIN = float(os.environ.get("PACER_ESTOP_MARGIN", "0.1"))  # [m]
ESTOP_TLAT = float(os.environ.get("PACER_ESTOP_TLAT", "0.4"))      # [s] = un ciclo


# Limite di velocita' nell'MPC (rev. 2026-11-16, nota §3q): v_max del ciclo = la velocita'
# piu' alta per cui nessuna persona entra nel raggio di stop al ciclo successivo, con un
# margine VLIM_BUF in piu'. La componente di avvicinamento del robot usa l'angolo verso la
# persona ridotto della rotazione massima in un ciclo (omega_max*dt): le persone dietro
# al robot non lo limitano, quelle davanti si'.
# PACER_VLIM: "0" spento, "1" limite radiale (v16), "pred" governatore sulle predizioni (v17):
# il comando MPC (v, omega) viene ridotto in v finche', dopo un ciclo, la frenata del robot resta
# fuori da tutte le regioni vietate calibrate (le stesse dell'MPC, offset k = 2..N). Solo le
# persone la cui regione predetta incrocia lo spazio di frenata limitano la velocita'.
VLIM_MODE = os.environ.get("PACER_VLIM", "0")
VLIM = VLIM_MODE == "1"
VLIM_PRED = VLIM_MODE == "pred"
VLIM_BUF = float(os.environ.get("PACER_VLIM_BUF", "0.2"))   # [m]


def vlim_cap(d, ang, v_ped_r, dt):
    """Velocita' massima ammessa verso una persona a distanza d, angolo ang rispetto
    alla direzione del robot, velocita' di avvicinamento della persona v_ped_r."""
    import math as _m
    c = max(0.0, _m.cos(max(0.0, abs(ang) - OMEGA_MAX * dt)))
    a = ESTOP_A
    A2 = c * c / (2 * a)
    B1 = c * ESTOP_TLAT + v_ped_r / a
    C0 = CLEARANCE_L + ESTOP_MARGIN + VLIM_BUF + v_ped_r * ESTOP_TLAT - d
    if B1 <= 0 and A2 <= 0:
        return float("inf")
    if C0 >= 0:
        return 0.0
    if A2 <= 1e-12:
        return -C0 / B1
    return (-B1 + _m.sqrt(B1 * B1 - 4 * A2 * C0)) / (2 * A2)


# MPC v2 (rev. 2026-11-17, nota §3r): PACER_MPC = "v1" (SLSQP, unicycle_nmpc.py) o "v2"
# (CasADi/IPOPT, limiti di accelerazione, vincoli sui segmenti, arresto terminale, multi-start).
# PACER_ACCEL = "1": anche il robot simulato rispetta i limiti di accelerazione (default con v2).
MPC_VER = os.environ.get("PACER_MPC", "v1")
ACCEL_PLANT = os.environ.get("PACER_ACCEL", "1" if MPC_VER == "v2" else "0") == "1"
A_ACC = float(os.environ.get("PACER_A_ACC", "1.0"))
ALPHA_W = float(os.environ.get("PACER_ALPHA_W", "3.0"))


def braking_path(x, v, om, dt, taus):
    """Posizioni del robot ai tempi taus: comando (v, om) per un ciclo dt, poi frenata
    rettilinea con decelerazione ESTOP_A. Ritorna (len(taus), 2) e la velocita' a ciascun tempo."""
    import numpy as _np
    taus = _np.asarray(taus, float)
    th = x[2] + om * _np.minimum(taus, dt)
    out = _np.zeros((len(taus), 2)); spd = _np.zeros(len(taus))
    # primo ciclo: integrazione esatta dell'arco (om costante)
    t1 = _np.minimum(taus, dt)
    if abs(om) > 1e-6:
        out[:, 0] = x[0] + v / om * (_np.sin(x[2] + om * t1) - _np.sin(x[2]))
        out[:, 1] = x[1] - v / om * (_np.cos(x[2] + om * t1) - _np.cos(x[2]))
    else:
        out[:, 0] = x[0] + v * t1 * _np.cos(x[2])
        out[:, 1] = x[1] + v * t1 * _np.sin(x[2])
    tb = _np.maximum(taus - dt, 0.0)
    tstop = v / ESTOP_A
    tb_c = _np.minimum(tb, tstop)
    s = v * tb_c - ESTOP_A * tb_c ** 2 / 2
    out[:, 0] += s * _np.cos(th); out[:, 1] += s * _np.sin(th)
    spd = _np.where(taus <= dt, v, _np.maximum(v - ESTOP_A * tb, 0.0))
    return out, spd


ESTOP_AWAY = os.environ.get("PACER_ESTOP_AWAY", "0") == "1"   # rev. 2026-11-22, vedi estop_cv_violators
ESTOP_ESCAPE = os.environ.get("PACER_ESTOP_ESCAPE", "0") == "1"   # parte 3 di ESTOP_AWAY (uscita dal livelock); off: v48b/c, contatti in moto sotto stress


def estop_cv_violators(x, v, om, dt, ped_pos, ped_vel):
    """Indici delle persone che il robot non riuscirebbe a evitare frenando dopo il comando
    (v, om), con persone a velocita' costante +- deviazione ESTOP_APED*tau^2/2."""
    import numpy as _np
    if v <= 1e-3:
        return []
    T = dt + v / ESTOP_A
    taus = _np.arange(0.05, T + 1e-9, 0.05)
    r, spd = braking_path(x, v, om, dt, taus)
    moving = spd > 1e-3
    taus, r = taus[moving], r[moving]
    p = ped_pos[None, :, :] + taus[:, None, None] * ped_vel[None, :, :]
    d = _np.linalg.norm(p - r[:, None, :], axis=2)
    thr = CLEARANCE_L + ESTOP_MARGIN + ESTOP_APED * taus[:, None] ** 2 / 2
    bad = d < thr
    if ESTOP_AWAY:
        # rev. 2026-11-22 (§3s, deadlock in open seed 1010006): conta solo se il moto del robot porta piu'
        # vicino alla persona di quanto ci arriverebbe lei con il robot fermo; se c'e' contatto, sara' la
        # persona a venire addosso al robot che si allontana o resta fermo (sicurezza passiva)
        d_stay = _np.linalg.norm(p - _np.asarray(x[:2])[None, None], axis=2)
        bad &= d < d_stay - 1e-6
    return list(_np.nonzero(bad.any(axis=0))[0])


def pred_governor(x, v, om, dt, obstacles, n_mpc, n_iter=12):
    """Velocita' massima <= v (stesso om) per cui la frenata dopo un ciclo resta fuori dalle
    regioni vietate degli ostacoli (mu, Sigma_inv, q2) agli offset k = 1..n_mpc."""
    import numpy as _np
    if not obstacles:
        return v
    taus = dt * _np.arange(1, n_mpc + 1)
    MU = _np.stack([o["mu"] for o in obstacles])              # (J, N, 2)
    SI = _np.stack([o["Sigma_inv"] for o in obstacles])       # (J, N, 2, 2)
    Q2 = _np.stack([_np.asarray(o["q2"], float) for o in obstacles])   # (J, N)

    def ok(vv):
        r, spd = braking_path(x, vv, om, dt, taus)
        e = r[None] - MU
        m = _np.einsum("jki,jkil,jkl->jk", e, SI, e)
        act = Q2 > 0
        # dopo l'arresto la frenata e' finita: niente vincolo (sicurezza passiva)
        act &= (spd > 1e-3)[None, :] | (_np.arange(n_mpc) == 0)[None, :]
        return not (act & (m < Q2)).any()

    if ok(v):
        return v
    lo, hi = 0.0, v
    for _ in range(n_iter):
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if ok(mid) else (lo, mid)
    return lo


def estop_radius(v_robot_r, v_ped_r, v_robot):
    """Raggio d'intervento verso una persona; v_*_r = velocita' di avvicinamento (>= 0)."""
    t_brake = v_robot / ESTOP_A
    return (CLEARANCE_L + ESTOP_MARGIN + v_robot_r * ESTOP_TLAT + v_robot_r ** 2 / (2 * ESTOP_A)
            + v_ped_r * (ESTOP_TLAT + t_brake))


def group_of(n_near):
    return 0 if n_near == 0 else 1

# Pedoni nel raggio ma senza predizione (storico < obs_len), rev. 2026-11-11:
#   'reach' = disco L + V_PED_CAP*dt attorno alla posizione attuale, solo k=1 (Assunzione 3)
#   'cv1'   = disco L + CV_Q[0] attorno alla predizione a velocita' costante, solo k=1
#   'cv'    = come cv1 ma su tutti gli offset k=1..N_MPC con raggio L + CV_Q[k-1]
UNPRED_MODE = os.environ.get("PACER_UNPRED", "cv")   # default cv dal 2026-11-11 (run v8)
# quantile 0.999 dell'errore della velocita' costante a k passi (stima con 2 punti),
# misurato su 120 run SFM open-field (5/10/20 pedoni, seed 1e6..1e6+39, ~1.5e5
# campioni per k), seed disgiunti dal benchmark (1005000+)
CV_Q = [0.47, 1.00, 1.52, 2.08, 2.72, 3.38]


def n_near_window(obs_abs, primary_idx=0, r=None):
    """Altri pedoni della finestra del predittore entro r dal primario all'ultimo istante osservato."""
    import numpy as _np
    r = R_NEAR if r is None else r
    last = obs_abs[-1]
    return int(_np.sum(_np.linalg.norm(last - last[primary_idx][None], axis=1) < r)) - 1

# Score normalizzato per persona (rev. 2026-11-20, nota §3s): h = media degli ultimi 3 score k=1 della
# persona (-1 se non ce ne sono), s = max(1, h / NORM_C) ** NORM_P. Solo informazione passata.
NORM_C = float(os.environ.get("PACER_NORM_C", "2.0"))
NORM_P = float(os.environ.get("PACER_NORM_P", "1.0"))


def norm_scale(h):
    import numpy as np
    h = np.asarray(h, dtype=float)
    return np.where(h < 0, 1.0, np.maximum(1.0, h / NORM_C) ** NORM_P)

# rev. 2026-11-20 (forma dell'ellisse e rischio per gruppo, nota §3s, prove B e A):
# SIGMA_POW = g: Sigma_k -> Sigma_k^g (autovalori alla g) all'uscita del predittore, per score, regioni e MPC.
# Il D_cal va ricalcolato con lo stesso g (build_dcal_robot.py <tag> <tag_out>).
# ALPHA_FAR: alpha del gruppo Mondrian 'lontani' (d >= D_NEAR) a k=1; i lontani non raggiungono il
# robot in un ciclo (0.6 + (2.5 + 1.6) 0.4 = 2.24 m < D_NEAR), quindi la garanzia di contatto non cambia.
# rev. 2026-11-22 (v45): anche un g per orizzonte, "g1,g2,...,gN" (es. "1,0.5,0.5,0.5,0.5,0.5": k=1 invariato,
# perche' sotto stress Sigma^0.5 a k=1 alza il miss sui vicini sopra alpha1); offset oltre la lista: ultimo g.
_sp = [float(v) for v in os.environ.get("PACER_SIGMA_POW", "1.0").split(",")]
SIGMA_POW = _sp[0] if len(_sp) == 1 else tuple(_sp)
SIGMA_POW_ON = any(g != 1.0 for g in _sp)


def g_of(k):
    """g dell'offset k (1-based)."""
    return SIGMA_POW if not isinstance(SIGMA_POW, tuple) else SIGMA_POW[min(k, len(SIGMA_POW)) - 1]
_af = os.environ.get("PACER_ALPHA_FAR", "")
ALPHA_FAR = float(_af) if _af else None


def sigma_pow(S, g=None):
    import numpy as np
    S = np.asarray(S, dtype=float)
    if g is None:   # S = (H, 2, 2), un g per offset
        g = np.array([g_of(k) for k in range(1, S.shape[0] + 1)])[:, None]
    w, V = np.linalg.eigh(S)
    w = np.maximum(w, 1e-9) ** g
    return V @ (w[..., None] * np.swapaxes(V, -1, -2))

# rev. 2026-11-23 (nota §3s, prova v48): calibratore degli offset k >= 2. Il Teorema 3 usa solo k=1; le regioni
# k >= 2 servono alla pianificazione e non fanno parte della garanzia. Con LONG_CAL = "static" (quantile del
# D_cal del gruppo) o "aci" i passi k >= 2 centrano alpha_long invece di restare prudenti come il BET sui vicini
# (v44: miss vicini k=2-4 4-7% contro 10%). "" = stesso calibratore a tutti gli offset (comportamento precedente).
LONG_CAL = os.environ.get("PACER_LONG_CAL", "")
# rev. 2026-11-23 (nota §3s): delta intero al gruppo Mondrian dei vicini (il Teorema 3 usa solo i vicini a k=1;
# i lontani non raggiungono il robot in un ciclo). Default: delta/G a ogni gruppo (comportamento precedente).
NEAR_FULL_DELTA = os.environ.get("PACER_NEAR_FULL_DELTA", "0") == "1"
