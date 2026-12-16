"""Confronto HARD vs SOFT su molte missioni indipendenti (richiesta esplicita
dell'utente): stessi A/B, stessa calibrazione TUPAC (un solo D_cal, costruito
UNA volta, come previsto dal metodo — "calibrare una volta offline, applicare
a molti stream", §4 nota short-missions), ma pedoni generati con un seed
DIVERSO ad ogni simulazione (LiveOpenField(seed=...)). Per ogni seed le DUE
missioni (hard e soft) partono dalla STESSA scena pedonale (stesso seed) e
dalla STESSA calibrazione iniziale (copia fresca di pool_sorted/s: il worker
la muta in place, quindi le run devono essere indipendenti tra loro — vedi
mpc/calibration_worker.py) — confronto appaiato, non solo aggregato.

Codice NUOVO: non modifica ne' experiment/mpc_ab_mission_threaded.py ne'
experiment/mpc_ab_mission_soft.py. Riusa da li' le funzioni condivise
(predict_all/schedule_calibration/resolve_maturations sono identiche in
entrambi; build_obstacles/build_obstacles_soft sono le uniche parti
specifiche del controllore) e i due solver (unicycle_nmpc.solve_step,
unicycle_nmpc_soft.solve_step_soft) direttamente.

Per ogni run si salvano solo le metriche aggregate + la serie temporale
leggera (robot_xy, status, min_real_dist) — NON i `frames` pesanti con le
predizioni per pedone (serve solo per le GIF, qui servono statistiche su
molte run, non un'animazione per ognuna).
-> results/mpc_batch_compare.json
"""
import os
import sys
import copy
import time
import json
import numpy as np
import torch
import yaml

ROOT = os.path.abspath(os.path.dirname(__file__))
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")))
import percorsi  # noqa: E402  (librerie condivise, configurazione, modelli)
for _d in ("06_mpc_hard/mpc", "06_mpc_hard/experiment", "07_mpc_soft/mpc", "07_mpc_soft/experiment"):
    sys.path.append(os.path.join(percorsi.SIM, _d))   # 06 prima: il controllo rigido e' il suo
sys.path.insert(0, os.path.dirname(__file__))

from generate_dataset import generate_pool, OBS_LEN, PRED_LEN   # noqa: E402
from social_stgcnn import SocialSTGCNN                              # noqa: E402
from online_loop import compute_cal_pools, predict_window             # noqa: E402
from quantile_tupac import HFunction, quantile_from_sorted_pool         # noqa: E402
from live_pedestrians import LiveOpenField                                # noqa: E402
from calibration_worker import OnlineCalibrationWorker                     # noqa: E402
import unicycle_nmpc as hard_nmpc                                            # noqa: E402
import unicycle_nmpc_soft as soft_nmpc                                       # noqa: E402

from mpc_ab_mission_threaded import (predict_all, schedule_calibration,        # noqa: E402
                                       resolve_maturations, build_obstacles)
from mpc_ab_mission_soft import build_obstacles_soft                            # noqa: E402

N_PEDS_SCENE = 10
N_RUNS_CAL = 1500
N_MPC = 6
V_MAX, OMEGA_MAX = 1.6, 2.0
A_POINT = np.array([1.0, 1.0])
B_POINT = np.array([17.0, 17.0])
GOAL_TOL = 0.5
MAX_STEPS = 260
CAL_SEED = 777                 # calibrazione: UNA volta, come nel metodo — non varia con la scena
ROBOT_START_DELAY_STEPS = OBS_LEN

LAMBDA_SOFT = 1500.0
BETA, GAMMA_EXP, A_GAUSS = 1.0, 1.3, 1.0
D_SAFE, W_CLEAR = 2.0, 6000.0

N_SEEDS = 40                     # numero di scene pedonali indipendenti per metodo
MISSION_SEEDS = list(range(1, N_SEEDS + 1))   # diverso da CAL_SEED=777: mai la stessa
                                                 # scena usata per calibrare E per testare


def run_one_mission(controller, mission_seed, model, pool_sorted0, s0, q_warmstart,
                     alpha_win, delta, h, sfm_cfg):
    """Una missione A->B completa, hard o soft. Calibrazione: copia FRESCA
    di pool_sorted0/s0 (il worker muta pool_sorted[k] in place — mai
    condividere la stessa lista tra run diverse, altrimenti non sono
    indipendenti). Ritorna un dict di metriche leggere (nessun frame
    pesante: qui servono statistiche su molte run)."""
    pool_sorted = {k: list(v) for k, v in pool_sorted0.items()}
    s = dict(s0)
    worker = OnlineCalibrationWorker(pool_sorted, s, q_warmstart, alpha_win, delta, h)
    worker.start()

    live = LiveOpenField(N_PEDS_SCENE, sfm_cfg, seed=mission_seed, obs_len=OBS_LEN)
    theta0 = float(np.arctan2(B_POINT[1] - A_POINT[1], B_POINT[0] - A_POINT[0]))
    x_robot = np.array([A_POINT[0], A_POINT[1], theta0])
    u_warm = None

    t_list, robot_xy_list, status_list, min_real_dist_list = [], [], [], []
    n_scored_total = n_censored_total = 0
    from collections import defaultdict
    mature_at = defaultdict(list)
    abs_step = -ROBOT_START_DELAY_STEPS
    reached = False
    driving_step = 0
    t_mission0 = time.time()

    while True:
        live.step()
        scored, n_cens = resolve_maturations(abs_step, mature_at, live)
        for k, r in scored:
            worker.submit(k, r)
        n_scored_total += len(scored)
        n_censored_total += n_cens

        preds = predict_all(live, model)
        schedule_calibration(preds, live, abs_step, mature_at, N_MPC)
        q_snapshot = worker.snapshot_q(N_MPC)

        if abs_step >= 0:
            robot_xy = x_robot[:2]
            if controller == "hard":
                q2_by_k = np.array([q_snapshot[k] ** 2 for k in range(1, N_MPC + 1)])
                obstacles = build_obstacles(live, preds, robot_xy, q2_by_k)
                u0, ok, u_full, min_margin, status = hard_nmpc.solve_step(
                    x_robot, B_POINT, obstacles, N_MPC, V_MAX, OMEGA_MAX, u_warm=u_warm)
                u_warm = np.vstack([u_full[1:], u_full[-1]]) if status == "optimal" else None
            else:
                q_by_k = np.array([q_snapshot[k] for k in range(1, N_MPC + 1)])
                obstacles = build_obstacles_soft(live, preds, robot_xy, q_by_k)
                u0, u_full, cost_ped, status = soft_nmpc.solve_step_soft(
                    x_robot, B_POINT, obstacles, N_MPC, V_MAX, OMEGA_MAX, LAMBDA_SOFT,
                    u_warm=u_warm, d_safe=D_SAFE, w_clear=W_CLEAR)
                u_warm = np.vstack([u_full[1:], u_full[-1]])

            v, om = u0
            x_robot = np.array([robot_xy[0] + v * np.cos(x_robot[2]) * hard_nmpc.DT,
                                 robot_xy[1] + v * np.sin(x_robot[2]) * hard_nmpc.DT,
                                 x_robot[2] + om * hard_nmpc.DT])
            real_d = float(np.min(np.linalg.norm(live.pos - x_robot[:2][None, :], axis=1)))

            t_list.append(driving_step * hard_nmpc.DT)
            robot_xy_list.append(x_robot[:2].copy())
            status_list.append(status)
            min_real_dist_list.append(real_d)

            driving_step += 1
            if np.linalg.norm(x_robot[:2] - B_POINT) <= GOAL_TOL:
                reached = True
                break
            if driving_step >= MAX_STEPS:
                break
        abs_step += 1

    n_steps = driving_step
    wall_time_s = time.time() - t_mission0
    worker.stop_and_join()
    q_final = worker.snapshot_q(N_MPC)

    status_counts = {}
    for st in status_list:
        status_counts[st] = status_counts.get(st, 0) + 1

    return {
        "controller": controller, "mission_seed": mission_seed,
        "reached_goal": reached, "n_steps": n_steps,
        "mission_time_s": n_steps * hard_nmpc.DT, "wall_time_s": wall_time_s,
        "min_real_dist_overall": float(min(min_real_dist_list)) if min_real_dist_list else float("nan"),
        "mean_real_dist": float(np.mean(min_real_dist_list)) if min_real_dist_list else float("nan"),
        "status_counts": status_counts,
        "n_online_calibration_scored": n_scored_total,
        "n_online_calibration_censored": n_censored_total,
        "q_tupac_final": {str(k): q_final[k] for k in range(1, N_MPC + 1)},
        "t": t_list, "robot_xy": [xy.tolist() for xy in robot_xy_list],
        "status": status_list, "min_real_dist": min_real_dist_list,
    }


def main():
    cfg = yaml.safe_load(open(percorsi.CONFIG_SFM))
    sfm_cfg = dict(cfg["sfm"])
    sfm_cfg.update(cfg["scenarios"]["open_field"])
    alpha, delta, H = cfg["alpha"], cfg["delta"], cfg["H"]
    alpha_win = alpha / H

    print("== predittore riusato (results/predictor_open_field.pt) ==")
    model = SocialSTGCNN(obs_len=OBS_LEN, pred_len=PRED_LEN,
                          hidden_dim=cfg["predictor"]["hidden_dim"])
    model.load_state_dict(torch.load(percorsi.PREDICTOR_OPEN))
    model.eval()

    t0 = time.time()
    print(f"== D_cal: {N_RUNS_CAL} run SFM open_field, n_peds={N_PEDS_SCENE} "
          f"(UNA volta, riusato per tutte le {len(MISSION_SEEDS)} scene x 2 metodi) ==")
    cal_windows = generate_pool(sfm_cfg, N_RUNS_CAL, N_PEDS_SCENE, seed0=CAL_SEED * 1000 + 1,
                                 scenario="open_field")
    print(f"   {len(cal_windows)} finestre D_cal ({time.time()-t0:.0f}s)")
    pools = compute_cal_pools(model, cal_windows, H)
    n0 = len(cal_windows)
    h = HFunction("heavy_tail")
    pool_sorted0 = {k: list(pools[k]) for k in range(1, N_MPC + 1)}
    s0 = {k: n0 for k in range(1, N_MPC + 1)}
    q_warmstart = {k: quantile_from_sorted_pool(np.array(pool_sorted0[k]), n0, alpha_win, delta, h,
                                                  t0=0, bound="kl") for k in range(1, N_MPC + 1)}
    print("   q_tupac(k) warm-start condiviso:", {k: round(v, 3) for k, v in q_warmstart.items()})

    hard_nmpc.set_dt(sfm_cfg["dt_out"])
    soft_nmpc.set_dt(sfm_cfg["dt_out"])

    results = []
    for mission_seed in MISSION_SEEDS:
        for controller in ("hard", "soft"):
            t_run0 = time.time()
            r = run_one_mission(controller, mission_seed, model, pool_sorted0, s0, q_warmstart,
                                 alpha_win, delta, h, sfm_cfg)
            results.append(r)
            print(f"   seed={mission_seed:3d} {controller:5s} -> reached={r['reached_goal']} "
                  f"n_steps={r['n_steps']:3d} min_dist={r['min_real_dist_overall']:.2f} "
                  f"status={r['status_counts']}  ({time.time()-t_run0:.0f}s)")

    os.makedirs(os.path.join(ROOT, "results"), exist_ok=True)
    out = {"n0_dcal": n0, "cal_seed": CAL_SEED, "mission_seeds": MISSION_SEEDS,
           "N_mpc": N_MPC, "v_max": V_MAX, "omega_max": OMEGA_MAX,
           "A": A_POINT.tolist(), "B": B_POINT.tolist(),
           "lambda_soft": LAMBDA_SOFT, "beta": BETA, "gamma_exp": GAMMA_EXP,
           "d_safe": D_SAFE, "w_clear": W_CLEAR,
           "q_tupac_warmstart": {str(k): v for k, v in q_warmstart.items()},
           "runs": results}
    with open(os.path.join(ROOT, "results/mpc_batch_compare.json"), "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nsalvato results/mpc_batch_compare.json ({len(results)} run, "
          f"{time.time()-t0:.0f}s totali)")


if __name__ == "__main__":
    main()
