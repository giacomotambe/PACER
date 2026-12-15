"""Missione A->B con controllo MPC SOFT (costo pedonale a gaussiane ad AREA
COSTANTE, mpc/pedestrian_cost.py + mpc/unicycle_nmpc_soft.py) invece del
vincolo rigido (nota vault "Costo pedonale a gaussiane ad area costante —
alternativa soft al vincolo MPC"). Codice NUOVO: non modifica
experiment/mpc_ab_mission.py ne' experiment/mpc_ab_mission_threaded.py — li
copia come struttura (stessa scena SFM open_field, stesso ritardo di
partenza, stessa calibrazione online TUPAC su thread separato) e sostituisce
SOLO il controllore: build_obstacles_soft (gaussiane ad area costante invece
di ellissi/vincoli) + unicycle_nmpc_soft.solve_step_soft (nessun vincolo di
disuguaglianza, quindi nessuna nozione di "infeasible").

LAMBDA di default calibrato empiricamente in experiment/verify_pedestrian_cost.py
(test 4): con A=1 (il costo e' una densita' di probabilita' VERA, §2 nota) il
picco h_jk e' minuscolo (~0.05 su covarianze tipiche di questo progetto) —
trascurabile contro i pesi di tracking (w_goal=6.0 su distanze^2 in metri) per
lambda < ~1e4. Non e' un artefatto, e' la conseguenza diretta di usare una
densita' normalizzata come base del costo (vedi nota nel test)."""
import os
import sys
import time
import json
from collections import defaultdict
import numpy as np
import torch
import yaml

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "sfm"))
sys.path.insert(0, os.path.join(ROOT, "predictor"))
sys.path.insert(0, os.path.join(ROOT, "calibration"))
sys.path.insert(0, os.path.join(ROOT, "mpc"))

from generate_dataset import generate_pool, OBS_LEN, PRED_LEN   # noqa: E402
from social_stgcnn import SocialSTGCNN                              # noqa: E402
from online_loop import compute_cal_pools, predict_window             # noqa: E402
from nonconformity import mahalanobis_score                            # noqa: E402
from quantile_tupac import HFunction, quantile_from_sorted_pool         # noqa: E402
from live_pedestrians import LiveOpenField                                # noqa: E402
import unicycle_nmpc_soft as nmpc                                          # noqa: E402
from pedestrian_cost import build_soft_obstacle                            # noqa: E402
from calibration_worker import OnlineCalibrationWorker                     # noqa: E402

N_PEDS_SCENE = 10
N_RUNS_CAL = 1500
N_MPC = 6                 # orizzonte MPC (passi <= H=12 del predittore) — anche
                            # l'aggiornamento online e' limitato a k=1..N_mpc,
                            # gli unici offset che il vincolo rigido usa davvero.
K_NEIGH = 6                # numero massimo di pedoni trattati come ostacoli
CUTOFF_M = 7.0               # raggio di selezione ostacoli [m]
LAMBDA = 1500.0               # ridotto ulteriormente (2.36m ancora troppo cauto a 5000)
BETA = 1.0                     # bordo gaussiana = bordo ellisse TUPAC a 1 sigma (§3 nota)
GAMMA_EXP = 1.3               # code pesanti, come nel prototipo verificato (§7 nota)
A_GAUSS = 1.0                   # area costante = densita' di probabilita' vera (§2 nota)
D_SAFE = 2.0                     # raggio [m] della bolla di comfort aggiuntiva, §8.2 nota:
                                   # il termine gaussiano da solo e' quasi cieco a incroci
                                   # REALI a 1.2-1.6 m quando la covarianza predetta e' stretta
                                   # (Mahalanobis ~4-5 sigma anche a poca distanza reale) —
                                   # vedi mpc/unicycle_nmpc_soft.py::clearance_cost_term
W_CLEAR = 6000.0                 # calibrato su experiment/verify_pedestrian_cost.py (test 6);
                                   # k_near=2 di default in clearance_cost_term limita il
                                   # termine ai primi 0.8s -> nessun rischio di dominare il
                                   # costo residuo vicino al goal (verificato in missione)
V_MAX, OMEGA_MAX = 1.6, 2.0
A_POINT = np.array([1.0, 1.0])
B_POINT = np.array([17.0, 17.0])
GOAL_TOL = 0.5
MAX_STEPS = 260
SEED = 777
ROBOT_START_DELAY_STEPS = OBS_LEN  # ritardo di partenza del robot: la finestra
    # 8:12 del predittore richiede OBS_LEN=8 posizioni gia' osservate per
    # ciascun pedone — se il robot partisse a step=0 insieme alla scena, i
    # primi OBS_LEN-1 cicli non avrebbero NESSUN pedone predicibile (storico
    # incompleto) e il vincolo rigido sarebbe vacuo per costruzione. Si fanno
    # quindi avanzare i pedoni da soli per ROBOT_START_DELAY_STEPS cicli (il
    # robot resta fermo in A) prima di iniziare la missione.


def predict_all(live, model):
    """Un solo forward pass per pedone predicibile in scena — riusato sia per
    selezionare gli ostacoli attivi dell'MPC sia per schedulare gli eventi di
    calibrazione online TUPAC (§ modulo): niente doppio calcolo."""
    preds = {}
    for i in live.predictable_indices():
        w = live.build_window(i)
        mu_abs, Sigma = predict_window(model, w)
        preds[i] = (mu_abs, Sigma)
    return preds


def build_obstacles_soft(live, preds, robot_xy, q_by_k):
    """Come build_obstacles() di mpc_ab_mission.py ma costruisce le gaussiane
    ad area costante (mpc/pedestrian_cost.build_soft_obstacle) invece delle
    ellissi del vincolo rigido — stessa selezione K_NEIGH/CUTOFF_M, stesso
    q_tupac(k) online (q_by_k), solo il vincolo diventa un costo liscio."""
    if not preds:
        return []
    idxs = list(preds.keys())
    d = np.linalg.norm(live.pos[idxs] - robot_xy[None, :], axis=1)
    order = np.argsort(d)
    chosen = [idxs[o] for o in order if d[o] <= CUTOFF_M][:K_NEIGH]
    obstacles = []
    for i in chosen:
        mu_abs, Sigma = preds[i]
        mu_k = mu_abs[:N_MPC]
        Sigma_hat_k = Sigma[:N_MPC] + 1e-6 * np.eye(2)[None, :, :]
        obstacles.append(build_soft_obstacle(mu_k, Sigma_hat_k, q_by_k, beta=BETA,
                                               gamma_exp=GAMMA_EXP, A=A_GAUSS))
    return obstacles


def schedule_calibration(preds, live, t_now, mature_at, N_MPC):
    """Per ciascun pedone predicibile in questo ciclo, schedula la verifica
    del suo score a k=1..N_mpc passi nel futuro (t_now+k) — esattamente
    l'evento che calibration/online_loop.py::run_online chiama "maturazione",
    qui in tempo reale invece che su un pool pre-registrato."""
    for i, (mu_abs, Sigma) in preds.items():
        vid = live.virtual_id[i]
        for k in range(1, N_MPC + 1):
            mature_at[t_now + k].append((k, vid, mu_abs[k - 1].copy(), Sigma[k - 1].copy()))


def resolve_maturations(t_now, mature_at, live):
    """Parte che DEVE restare sul thread principale (richiede lo stato live
    corrente, cambia ad ogni ciclo): verifica quali eventi schedulati
    maturano ESATTAMENTE ora, calcola lo score realizzato per quelli ancora
    vivi (censura quelli rigenerati nel frattempo, mai forzati), ma NON
    tocca pool/quantile — quella parte (O(s), potenzialmente costosa) e'
    delegata al worker in background. Ritorna la lista di (k, score) da
    sottomettere al worker."""
    events = mature_at.pop(t_now, [])
    scored, n_censored = [], 0
    if not events:
        return scored, 0
    vid_to_idx = {live.virtual_id[j]: j for j in range(live.n)}
    for k, vid, mu_k, Sigma_k in events:
        j = vid_to_idx.get(vid)
        if j is None:
            n_censored += 1
            continue
        r = mahalanobis_score(live.pos[j], mu_k, Sigma_k)
        scored.append((k, r))
    return scored, n_censored


def main():
    cfg = yaml.safe_load(open(os.path.join(ROOT, "config.yaml")))
    sfm_cfg = dict(cfg["sfm"])
    sfm_cfg.update(cfg["scenarios"]["open_field"])
    alpha, delta, H = cfg["alpha"], cfg["delta"], cfg["H"]
    alpha_win = alpha / H

    print("== predittore riusato (results/predictor_open_field.pt) ==")
    model = SocialSTGCNN(obs_len=OBS_LEN, pred_len=PRED_LEN,
                          hidden_dim=cfg["predictor"]["hidden_dim"])
    model.load_state_dict(torch.load(os.path.join(ROOT, "results/predictor_open_field.pt")))
    model.eval()

    t0 = time.time()
    print(f"== D_cal: {N_RUNS_CAL} run SFM open_field, n_peds={N_PEDS_SCENE} (warm start) ==")
    cal_windows = generate_pool(sfm_cfg, N_RUNS_CAL, N_PEDS_SCENE, seed0=SEED * 1000 + 1,
                                 scenario="open_field")
    print(f"   {len(cal_windows)} finestre D_cal ({time.time()-t0:.0f}s)")
    pools = compute_cal_pools(model, cal_windows, H)
    n0 = len(cal_windows)
    h = HFunction("heavy_tail")

    pool_sorted = {k: list(pools[k]) for k in range(1, N_MPC + 1)}
    s = {k: n0 for k in range(1, N_MPC + 1)}
    q_warmstart = {k: quantile_from_sorted_pool(np.array(pool_sorted[k]), n0, alpha_win, delta, h,
                                                  t0=0, bound="kl") for k in range(1, N_MPC + 1)}
    print("   q_tupac(k) warm-start (punto di partenza, poi aggiornato online dal worker):",
          {k: round(v, 3) for k, v in q_warmstart.items()})
    if any(not np.isfinite(v) for v in q_warmstart.values()):
        print("   ATTENZIONE: alcuni q_tupac(k) sono infiniti (n0 insufficiente) — "
              "il vincolo per quel k e' vacuo finche' non matura abbastanza online.")

    worker = OnlineCalibrationWorker(pool_sorted, s, q_warmstart, alpha_win, delta, h)
    worker.start()
    print("   worker di calibrazione online avviato in un thread separato "
          f"({worker.name}), thread di controllo mai bloccato sul ricalcolo del quantile.")

    nmpc.set_dt(sfm_cfg["dt_out"])
    live = LiveOpenField(N_PEDS_SCENE, sfm_cfg, seed=SEED, obs_len=OBS_LEN)

    theta0 = float(np.arctan2(B_POINT[1] - A_POINT[1], B_POINT[0] - A_POINT[0]))
    x_robot = np.array([A_POINT[0], A_POINT[1], theta0])
    u_warm = None

    log = {"t": [], "robot_xy": [], "cost_ped": [], "min_real_dist": [],
           "status": [], "n_obstacles": []}
    frames = []
    q_evolution = []   # {"t":..., "q": {k: valore corrente}} ad ogni ciclo, per il grafico online
    n_scored_total = n_censored_total = 0

    mature_at = defaultdict(list)
    abs_step = -ROBOT_START_DELAY_STEPS
    n_predictable_at_start = None
    t_mission0 = time.time()
    reached = False
    driving_step = 0

    cycle_wall_times = []   # tempo del ciclo di controllo (senza il ricalcolo del quantile)

    while True:
        t_cycle0 = time.perf_counter()
        live.step()

        scored, n_cens = resolve_maturations(abs_step, mature_at, live)
        for k, r in scored:
            worker.submit(k, r)          # non blocca: push O(1) sulla coda del worker
        n_scored_total += len(scored)
        n_censored_total += n_cens

        preds = predict_all(live, model)
        schedule_calibration(preds, live, abs_step, mature_at, N_MPC)
        q_snapshot = worker.snapshot_q(N_MPC)   # ULTIMO valore disponibile, mai un'attesa
        if abs_step == 0:
            n_predictable_at_start = len(preds)

        t_now = abs_step * nmpc.DT
        q_evolution.append({"t": t_now, "q": {str(k): q_snapshot[k] for k in range(1, N_MPC + 1)},
                             "n_scored_cum": n_scored_total, "n_censored_cum": n_censored_total})
        q_by_k_now = np.array([q_snapshot[k] for k in range(1, N_MPC + 1)])

        if abs_step < 0:
            # warm-up: robot fermo in A, predittore + calibrazione online gia' attivi
            robot_xy = x_robot[:2]
            obstacles = build_obstacles_soft(live, preds, robot_xy, q_by_k_now)
            real_d = float(np.min(np.linalg.norm(live.pos - robot_xy[None, :], axis=1)))
            frames.append({"step": abs_step, "t": t_now,
                            "robot_xy": robot_xy.copy(), "robot_theta": float(x_robot[2]),
                            "ped_xy": live.pos.copy(), "status": "warmup", "min_real_dist": real_d,
                            "q_by_k": q_by_k_now.copy(),
                            "obstacles": [{"mu": o["mu"].copy(), "Sigma": o["Sigma"].copy()}
                                          for o in obstacles]})
        else:
            robot_xy = x_robot[:2]
            obstacles = build_obstacles_soft(live, preds, robot_xy, q_by_k_now)

            u0, u_full, cost_ped, status = nmpc.solve_step_soft(
                x_robot, B_POINT, obstacles, N_MPC, V_MAX, OMEGA_MAX, LAMBDA, u_warm=u_warm,
                d_safe=D_SAFE, w_clear=W_CLEAR)
            u_warm = np.vstack([u_full[1:], u_full[-1]])

            v, om = u0
            x_robot = np.array([robot_xy[0] + v * np.cos(x_robot[2]) * nmpc.DT,
                                 robot_xy[1] + v * np.sin(x_robot[2]) * nmpc.DT,
                                 x_robot[2] + om * nmpc.DT])

            real_d = float(np.min(np.linalg.norm(live.pos - x_robot[:2][None, :], axis=1)))

            log["t"].append(driving_step * nmpc.DT)
            log["robot_xy"].append(x_robot[:2].copy())
            log["cost_ped"].append(cost_ped)
            log["min_real_dist"].append(real_d)
            log["status"].append(status)
            log["n_obstacles"].append(len(obstacles))

            frames.append({"step": driving_step, "t": t_now,
                            "robot_xy": x_robot[:2].copy(), "robot_theta": float(x_robot[2]),
                            "ped_xy": live.pos.copy(), "status": status, "min_real_dist": real_d,
                            "q_by_k": q_by_k_now.copy(),
                            "obstacles": [{"mu": o["mu"].copy(), "Sigma": o["Sigma"].copy()}
                                          for o in obstacles]})

            driving_step += 1
            if np.linalg.norm(x_robot[:2] - B_POINT) <= GOAL_TOL:
                reached = True
                break
            if driving_step >= MAX_STEPS:
                break

        cycle_wall_times.append(time.perf_counter() - t_cycle0)
        abs_step += 1

    n_steps = driving_step
    t_wall = time.time() - t_mission0

    print("== flush del worker di calibrazione (attesa coda vuota prima di leggere q_tupac_final) ==")
    worker.stop_and_join()
    q_online = worker.snapshot_q(N_MPC)
    assert worker.n_processed == n_scored_total, (
        f"disallineamento worker/main: {worker.n_processed} processati vs "
        f"{n_scored_total} sottomessi — il worker non ha processato tutto "
        "(bug, non riportare q_tupac_final come se fosse completo)")
    staleness = np.array(worker.staleness_s) if worker.staleness_s else np.array([0.0])
    cyc = np.array(cycle_wall_times)
    print(f"   worker: {worker.n_processed} eventi processati, backlog massimo "
          f"{worker.max_backlog}, staleness media {staleness.mean()*1000:.2f}ms "
          f"(max {staleness.max()*1000:.2f}ms)")
    print(f"   ciclo di controllo (senza ricalcolo quantile, ora su altro thread): "
          f"{cyc.mean()*1000:.1f}ms medio, {cyc.max()*1000:.1f}ms massimo "
          f"(budget dt={nmpc.DT*1000:.0f}ms)")
    n_optimal = sum(1 for st in log["status"] if st == "optimal")
    n_suboptimal = sum(1 for st in log["status"] if st == "suboptimal")
    summary = {
        "controller": "soft_gaussian_constant_area",
        "reached_goal": reached, "n_steps": n_steps, "mission_time_s": n_steps * nmpc.DT,
        "wall_time_s": t_wall,
        "n_optimal": n_optimal, "n_suboptimal": n_suboptimal,
        "frac_optimal": n_optimal / n_steps, "frac_suboptimal": n_suboptimal / n_steps,
        "min_real_dist_overall": float(min(log["min_real_dist"])),
        "cost_ped_mean": float(np.mean(log["cost_ped"])), "cost_ped_max": float(np.max(log["cost_ped"])),
        "n0_dcal": n0, "q_tupac_warmstart": {str(k): v for k, v in q_warmstart.items()},
        "q_tupac_final": {str(k): v for k, v in q_online.items()},
        "n_online_calibration_scored": n_scored_total, "n_online_calibration_censored": n_censored_total,
        "N_mpc": N_MPC, "n_peds_scene": N_PEDS_SCENE, "v_max": V_MAX, "omega_max": OMEGA_MAX,
        "A": A_POINT.tolist(), "B": B_POINT.tolist(),
        "robot_start_delay_steps": ROBOT_START_DELAY_STEPS,
        "n_predictable_at_start": n_predictable_at_start,
        "lambda": LAMBDA, "beta": BETA, "gamma_exp": GAMMA_EXP, "A_gauss": A_GAUSS,
        "d_safe": D_SAFE, "w_clear": W_CLEAR,
        "threaded_calibration": True,
        "worker_max_backlog": worker.max_backlog,
        "worker_staleness_mean_ms": float(staleness.mean() * 1000),
        "worker_staleness_max_ms": float(staleness.max() * 1000),
        "control_cycle_mean_ms": float(cyc.mean() * 1000),
        "control_cycle_max_ms": float(cyc.max() * 1000),
        "control_cycle_budget_ms": float(nmpc.DT * 1000),
    }
    os.makedirs(os.path.join(ROOT, "results"), exist_ok=True)
    with open(os.path.join(ROOT, "results/mpc_ab_mission_soft_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)

    np.savez(os.path.join(ROOT, "results/mpc_ab_mission_soft_log.npz"),
              t=np.array(log["t"]), robot_xy=np.array(log["robot_xy"]),
              cost_ped=np.array(log["cost_ped"]),
              min_real_dist=np.array(log["min_real_dist"]),
              status=np.array(log["status"]),
              n_obstacles=np.array(log["n_obstacles"]),
              frames=np.array(frames, dtype=object),
              q_evolution=np.array(q_evolution, dtype=object),
              q_tupac_warmstart_by_k=np.array([q_warmstart[k] for k in range(1, N_MPC + 1)]))

    print(json.dumps(summary, indent=2))
    print(f"eventi di calibrazione online: {n_scored_total} maturati, {n_censored_total} censurati "
          f"(pedone rigenerato prima di maturare)")
    print(f"fatto in {time.time()-t0:.0f}s totali.")


if __name__ == "__main__":
    main()
