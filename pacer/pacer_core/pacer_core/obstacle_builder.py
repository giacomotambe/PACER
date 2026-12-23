"""Selezione dei pedoni attivi dell'MPC (rev. 2026-12-21: anche per raggiungibilita', select_active) e
costruzione delle strutture dati consumate dai due solver — stessa logica
(K_NEIGH/CUTOFF_M) di experiment/mpc_ab_mission_threaded.py::build_obstacles
e experiment/mpc_ab_mission_soft.py::build_obstacles_soft nel progetto di
simulazione, qui generalizzata: invece di leggere da un oggetto
`LiveOpenField` (motore SFM) legge da un semplice dict {id: (x,y)} di
posizioni pedone CORRENTI (Qualisys in questo porting, un tracker reale in
futuro — stessa interfaccia, §Sim2Real)."""
import numpy as np

from .pedestrian_cost import build_soft_obstacle


def _knn(preds, positions_now, robot_xy, k_neigh, cutoff_m):
    """I k_neigh pedoni piu' vicini entro cutoff_m (insieme attivo fino al 2026-12-21)."""
    ids = list(preds.keys())
    if not ids:
        return []
    d = np.linalg.norm(np.array([positions_now[i] for i in ids]) - robot_xy[None, :], axis=1)
    return [ids[o] for o in np.argsort(d) if d[o] <= cutoff_m][:k_neigh]


def reach_radii(v_mis, v_max, n, a_acc, dt):
    """R[k], k = 0..n: distanza massima percorribile dal robot entro t_k partendo da v_mis, con
    accelerazione a_acc e velocita' costante a tratti (= unicycle_nmpc_v2._reach)."""
    R, v, d = [0.0], max(0.0, float(v_mis)), 0.0
    for _ in range(n):
        v = min(v_max, v + a_acc * dt)
        d += v * dt
        R.append(d)
    return np.array(R)


def _seg_dist(p, a, b):
    ab = b - a
    t = float(np.clip(np.dot(p - a, ab) / (np.dot(ab, ab) + 1e-12), 0.0, 1.0))
    return float(np.linalg.norm(p - (a + t * ab)))


def select_active(preds, positions_now, robot_xy, q_by_k, mode="knn", k_neigh=6, cutoff_m=7.0,
                  n_mpc=6, clearance_l=0.6, q_by_id=None, robot_v=0.0, v_max=1.0, a_acc=1.0,
                  dt=0.4, v_ped_max=2.5, margin=0.10):
    """Insieme attivo A_t dell'MPC (rev. 2026-12-21, come PACER_ACTIVE nel benchmark di simulazione).
    Ritorna (id scelti ordinati per distanza, numero di pedoni entro rho_1).

    mode "knn": i k_neigh piu' vicini entro cutoff_m (configurazione precedente).
    mode "reach": nessun tetto. Sono attivi
      (a) garanzia: tutti entro rho_1 = L + R_robot(1) + v_ped_max * dt, cioe' chi puo' toccare il
          robot al passo successivo comunque si muova (Assunzione ass:active del paper);
      (b) pianificazione: chi ha una regione predetta (raggio c_k = q_k + L/sqrt(lambda_min),
          estensione c_k * sqrt(lambda_max)) raggiungibile dal robot entro l'orizzonte, con lo stesso
          criterio della potatura dei vincoli (persona sul segmento mu_{k-1} -> mu_k).
    Un q_k non finito (calibrazione assente) conta come regione enorme: il pedone entra."""
    if not preds:
        return [], 0
    ids = list(preds.keys())
    dist = {i: float(np.linalg.norm(np.asarray(positions_now[i], float) - robot_xy)) for i in ids}
    R = reach_radii(robot_v, v_max, n_mpc, a_acc, dt)
    rho1 = clearance_l + R[1] + v_ped_max * dt
    safe = {i for i in ids if dist[i] <= rho1}
    if mode == "knn":
        return _knn(preds, positions_now, robot_xy, k_neigh, cutoff_m), len(safe)
    if mode != "reach":
        raise ValueError(f"active_mode sconosciuto: {mode}")
    plan = set()
    for i in ids:
        if i in safe:
            continue
        mu_abs, Sigma = preds[i]
        q_i = q_by_id.get(i, q_by_k) if q_by_id else q_by_k
        qv = np.array([q if np.isfinite(q) else 1e3 for q in np.asarray(q_i, float)[:n_mpc]])
        lam = np.linalg.eigvalsh(np.asarray(Sigma[:n_mpc], float) + 1e-6 * np.eye(2)[None])
        ext = (qv + clearance_l / np.sqrt(lam[:, 0])) * np.sqrt(lam[:, 1])
        prev = np.asarray(positions_now[i], float)
        for k in range(n_mpc):
            mu_k = np.asarray(mu_abs[k], float)
            if _seg_dist(robot_xy, prev, mu_k) - R[k + 1] <= ext[k] + margin:
                plan.add(i)
                break
            prev = mu_k
    return sorted(safe | plan, key=dist.get), len(safe)


def build_obstacles_hard(preds, positions_now, robot_xy, q_by_k, k_neigh=6, cutoff_m=7.0,
                           n_mpc=6, clearance_l=0.6, q_by_id=None, chosen=None):
    """preds: {id: (mu_abs (PRED_LEN,2), Sigma (PRED_LEN,2,2))}. positions_now:
    {id: (2,) posizione attuale, stesse id di preds}. Ritorna la lista di
    ostacoli {mu, Sigma, Sigma_inv, q2} consumata da unicycle_nmpc.solve_step.

    Rev. 2026-11-04: q2 = c^2 con c_jk = q_k + L/sqrt(lambda_min(Sigma_jk))
    (raggio del robot + corpo del pedone in unita' di Mahalanobis, Lemma
    geometrico del paper). Prima q2 = q_k^2, cioe' robot puntiforme. Un q_k
    non finito (calibrazione assente) rende il vincolo sempre violato ->
    fallback: e' la direzione sicura.

    Rev. 2026-11-13 (Mondrian): q_by_id = {id: (n_mpc,)} quantili del gruppo del
    pedone; se assente o senza quell'id si usa q_by_k (uguale per tutti).

    Rev. 2026-12-21: chosen = id dell'insieme attivo (select_active); None = i k_neigh piu'
    vicini entro cutoff_m, come prima."""
    if not preds:
        return []
    if chosen is None:
        chosen = _knn(preds, positions_now, robot_xy, k_neigh, cutoff_m)
    obstacles = []
    for i in chosen:
        mu_abs, Sigma = preds[i]
        mu_k = mu_abs[:n_mpc]
        Sigma_k = Sigma[:n_mpc] + 1e-6 * np.eye(2)[None, :, :]
        Sigma_inv = np.linalg.inv(Sigma_k)
        lam_min = np.linalg.eigvalsh(Sigma_k)[:, 0]
        q_i = q_by_id.get(i, q_by_k) if q_by_id else q_by_k
        c = np.asarray(q_i, dtype=float)[:n_mpc] + clearance_l / np.sqrt(lam_min)
        obstacles.append({"mu": mu_k, "Sigma": Sigma_k, "Sigma_inv": Sigma_inv, "q2": c ** 2,
                            "id": i, "mu0": np.asarray(positions_now[i], dtype=float)})
    return obstacles


def build_obstacles_soft(preds, positions_now, robot_xy, q_by_k, beta=1.0, gamma_exp=1.3,
                           a_gauss=1.0, k_neigh=6, cutoff_m=7.0, n_mpc=6, q_by_id=None, chosen=None):
    """Come build_obstacles_hard ma costruisce le gaussiane ad area costante
    (mpc/pedestrian_cost.py::build_soft_obstacle) consumate da
    unicycle_nmpc_soft.solve_step_soft. chosen: come in build_obstacles_hard."""
    if not preds:
        return []
    if chosen is None:
        chosen = _knn(preds, positions_now, robot_xy, k_neigh, cutoff_m)
    obstacles = []
    for i in chosen:
        mu_abs, Sigma = preds[i]
        mu_k = mu_abs[:n_mpc]
        Sigma_hat_k = Sigma[:n_mpc] + 1e-6 * np.eye(2)[None, :, :]
        q_i = q_by_id.get(i, q_by_k) if q_by_id else q_by_k
        obs = build_soft_obstacle(mu_k, Sigma_hat_k, np.asarray(q_i, dtype=float)[:n_mpc],
                                    beta=beta, gamma_exp=gamma_exp, A=a_gauss)
        obs["id"] = i
        obstacles.append(obs)
    return obstacles


def build_unpredicted_hard(unpred, robot_xy, cutoff_m=7.0, n_mpc=6, clearance_l=0.6, current=None):
    """Rev. 2026-11-11. unpred: {id: (mu (n,2), radius (n,))} per i pedoni con
    storico corto (pacer_core/unpredicted.py). Vincolo a disco sul centro del
    robot, raggio L + radius_k (0 = nessun vincolo a quel passo). Tutti quelli
    entro cutoff_m, NON limitati ai k_neigh vicini (come nel benchmark)."""
    obstacles = []
    for i, (mu, radius) in unpred.items():
        mu = np.asarray(mu, dtype=float)
        if np.linalg.norm(mu[0] - robot_xy) > cutoff_m + float(radius[0]):
            continue
        r = np.asarray(radius[:n_mpc], dtype=float)
        q2 = np.where(r > 0, (clearance_l + r) ** 2, 0.0)
        eye = np.repeat(np.eye(2)[None], n_mpc, 0)
        mu0 = np.asarray(current[i], dtype=float) if current and i in current else mu[0]
        obstacles.append({"mu": mu[:n_mpc], "Sigma": eye, "Sigma_inv": eye,
                          "q2": q2, "id": i, "unpredicted": True, "mu0": mu0})
    return obstacles


def unpredicted_as_static(unpred, robot_xy, cutoff_m=7.0, clearance_l=0.6):
    """Modalita' soft: il costo soft accetta solo gaussiane calibrate, quindi i
    pedoni con storico corto entrano come ostacoli statici (costo di
    clearance) alla posizione prevista a k=1, d_safe = L + radius_1."""
    out = []
    for i, (mu, radius) in unpred.items():
        mu = np.asarray(mu, dtype=float)
        if np.linalg.norm(mu[0] - robot_xy) <= cutoff_m + float(radius[0]):
            out.append({"xy": (float(mu[0][0]), float(mu[0][1])), "d_safe": clearance_l + float(radius[0])})
    return out
