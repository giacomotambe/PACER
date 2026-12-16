"""
Verifica empirica di (CMD) — stesso algoritmo di verify_cmd.py (§10 della
nota CMD) — applicata allo scenario a GRUPPI (corridor_groups, group_size=3,
§12/§16 del report) invece che agli individui indipendenti (§10 usava la
baseline "corridor"). Domanda: la dipendenza strutturale introdotta dai
gruppi coesi viola (CMD) più di quella "diffusa" degli individui? Sweep
sulla stessa griglia di densità di §16 (nessun filtro k_dep, lezione
appresa oggi: il filtro introduce un artefatto di selezione che distorce
qualunque analisi successiva, quindi qui il filtro resta disattivato fin
dall'inizio).

Predittore riusato (results/predictor_density_sweep.pt, allenato sulla
baseline a bassa densità, come in §12/§16 — nessun riallenamento: qui
interessa la struttura della dipendenza nel processo Z_1,Z_2,..., non
l'accuratezza del predittore). Per ogni livello di densità, un pool D_cal
INDIPENDENTE dello stesso scenario/densità (seed diverso, mai nello stream
verificato) fissa soglie/p a priori per i test A/C.
"""
import os
import sys
import time
import json
import numpy as np
import torch
import yaml

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")))
import percorsi  # noqa: E402  (librerie condivise, configurazione, modelli)
sys.path.append(os.path.join(percorsi.SIM, "01_tupac_sfm", "experiment"))
sys.path.insert(0, os.path.dirname(__file__))

from generate_dataset import generate_pool, OBS_LEN, PRED_LEN   # noqa: E402
from social_stgcnn import SocialSTGCNN                              # noqa: E402
from online_loop import build_stream, predict_window                  # noqa: E402
from nonconformity import mahalanobis_score                             # noqa: E402
from density_sweep import n_runs_for_density                              # noqa: E402

DENSITY_GRID = [20, 50, 100, 180]   # stessa griglia di §16
N_PERM = 300
LAG_MAX = 5
MIN_LAG_HISTORY = 5
DELTA_VILLE = 0.1
SEED = 42


def r_sequence(model, windows_in_order):
    out = np.empty(len(windows_in_order))
    for i, w in enumerate(windows_in_order):
        mu_abs, Sigma = predict_window(model, w)
        truth = w["pred_abs"][:, w["primary_idx"], :]
        out[i] = mahalanobis_score(truth[0], mu_abs[0], Sigma[0])
    return out


def group_by_trajectory(windows):
    by_traj = {}
    for w in windows:
        by_traj.setdefault(w["primary_id_global"], []).append(w)
    trajectories = []
    for pid, wins in by_traj.items():
        wins.sort(key=lambda x: x["start_frame"])
        trajectories.append(wins)
    return trajectories


def build_features(r_hist_so_far):
    h = r_hist_so_far
    lag1, lag2, lag3 = h[-1], h[-2], h[-3]
    last5 = h[-5:]
    return np.array([lag1, lag2, lag3, last5.mean(), last5.std()])


def features_and_targets(r_seq, thresholds):
    T = len(r_seq)
    X, y_cont, t_idx = [], [], []
    for s in range(MIN_LAG_HISTORY, T):
        X.append(build_features(r_seq[:s]))
        y_cont.append(r_seq[s])
        t_idx.append(s / T)
    X = np.column_stack([np.array(X), np.array(t_idx)])
    y_cont = np.array(y_cont)
    y_bin = {r: (y_cont <= r).astype(float) for r in thresholds}
    return X, y_cont, y_bin


def r2_ols(X, y):
    Xd = np.column_stack([np.ones(len(X)), X])
    beta, *_ = np.linalg.lstsq(Xd, y, rcond=None)
    yhat = Xd @ beta
    ss_res = np.sum((y - yhat) ** 2)
    ss_tot = np.sum((y - y.mean()) ** 2)
    if ss_tot <= 0:
        return 0.0
    return float(1 - ss_res / ss_tot)


def lag_autocorr_screen(r_seq, lag_max, band_mult=2.0):
    n = len(r_seq)
    x = r_seq - r_seq.mean()
    denom = np.sum(x ** 2)
    band = band_mult / np.sqrt(n)
    out = []
    for lag in range(1, lag_max + 1):
        ac = float(np.sum(x[:-lag] * x[lag:]) / denom) if denom > 0 else 0.0
        out.append({"lag": lag, "autocorr": ac, "band_2se": band,
                     "significant": bool(abs(ac) > band)})
    return out


def ville_check(trajectories, r_thr, p_hat, q, delta_nominal, r_cache):
    thresh = 1.0 / delta_nominal
    n_violate, n_used, sup_vals = 0, 0, []
    for traj in trajectories:
        if len(traj) < 2:
            continue
        n_used += 1
        M, sup_M = 1.0, 1.0
        for w in traj:
            r = r_cache[id(w)]
            x = 1.0 if r <= r_thr else 0.0
            factor = (q / p_hat) if x == 1.0 else ((1 - q) / (1 - p_hat))
            M *= factor
            sup_M = max(sup_M, M)
        sup_vals.append(sup_M)
        if sup_M >= thresh:
            n_violate += 1
    frac = n_violate / n_used if n_used else float("nan")
    return {"n_trajectories_used": n_used, "n_violating": n_violate,
            "empirical_P_sup_M_ge_1_over_delta": frac, "nominal_delta": delta_nominal,
            "sup_M_mean": float(np.mean(sup_vals)) if sup_vals else None,
            "sup_M_p95": float(np.percentile(sup_vals, 95)) if sup_vals else None}


def run_one_level(model, n_peds, sfm_cfg_groups, seed):
    n_runs = n_runs_for_density(n_peds)
    raw_dcal = generate_pool(sfm_cfg_groups, n_runs, n_peds,
                              seed0=seed * 1000 + 880000 + n_peds, scenario="corridor_groups")
    r_dcal = r_sequence(model, raw_dcal[: min(len(raw_dcal), 2000)])
    thresholds = list(np.percentile(r_dcal, [25, 50, 75]))
    r_thr_ville = float(np.median(r_dcal))

    raw_test = generate_pool(sfm_cfg_groups, n_runs, n_peds,
                              seed0=seed * 1000 + 881000 + n_peds, scenario="corridor_groups")
    from dependency_sweep import subsample
    test_windows = subsample(raw_test, 1500, seed)
    trajectories = group_by_trajectory(test_windows)
    r_cache = {}
    r_all = r_sequence(model, test_windows)
    for w, r in zip(test_windows, r_all):
        r_cache[id(w)] = r
    stream = []
    order = np.random.default_rng(123).permutation(len(trajectories))
    for i in order:
        stream.extend(trajectories[i])
    r_seq = np.array([r_cache[id(w)] for w in stream])

    X_obs, y_cont_obs, y_bin_obs = features_and_targets(r_seq, thresholds)
    r2_cont_obs = r2_ols(X_obs, y_cont_obs)
    r2_bin_obs = {f"{r:.3f}": r2_ols(X_obs, y_bin_obs[r]) for r in thresholds}

    r2_cont_null, r2_bin_null = [], {f"{r:.3f}": [] for r in thresholds}
    perm_rng = np.random.default_rng(seed * 1000 + 882000 + n_peds)
    for i in range(N_PERM):
        perm_seed = int(perm_rng.integers(0, 2**31 - 1))
        order_p = np.random.default_rng(perm_seed).permutation(len(trajectories))
        stream_p = []
        for j in order_p:
            stream_p.extend(trajectories[j])
        r_seq_p = np.array([r_cache[id(w)] for w in stream_p])
        Xp, ycp, ybp = features_and_targets(r_seq_p, thresholds)
        r2_cont_null.append(r2_ols(Xp, ycp))
        for r in thresholds:
            r2_bin_null[f"{r:.3f}"].append(r2_ols(Xp, ybp[r]))
    r2_cont_null = np.array(r2_cont_null)
    p_val_cont = float((r2_cont_null >= r2_cont_obs).mean())
    p_val_bin = {f"{r:.3f}": float((np.array(r2_bin_null[f"{r:.3f}"]) >= r2_bin_obs[f"{r:.3f}"]).mean())
                 for r in thresholds}

    autocorr = lag_autocorr_screen(r_seq, LAG_MAX)
    ville = ville_check(trajectories, r_thr_ville, 0.5, q=DELTA_VILLE,
                         delta_nominal=DELTA_VILLE, r_cache=r_cache)

    return {
        "n_peds": n_peds, "n_runs": n_runs,
        "n_windows_stream": len(test_windows), "n_trajectories": len(trajectories),
        "n_events_stream": len(stream), "n_perm": N_PERM,
        "thresholds_from_independent_dcal": thresholds,
        "test_A_predictability": {
            "r2_continuous_observed": r2_cont_obs, "r2_continuous_p_perm": p_val_cont,
            "r2_binary_observed": r2_bin_obs, "r2_binary_p_perm": p_val_bin,
        },
        "test_B_autocorrelation": autocorr,
        "test_C_ville": ville,
        "verdict": {
            "test_A_reject_CMD_at_0.05": bool(p_val_cont < 0.05 or min(p_val_bin.values()) < 0.05),
            "test_B_any_lag_beyond_band": bool(any(a["significant"] for a in autocorr)),
            "test_C_within_nominal_delta": bool(ville["empirical_P_sup_M_ge_1_over_delta"] <= DELTA_VILLE * 1.5),
        },
    }


def main():
    cfg = yaml.safe_load(open(percorsi.CONFIG_SFM))
    sfm_cfg_groups = dict(cfg["sfm"])
    sfm_cfg_groups.update(cfg["scenarios"]["corridor_groups"])
    os.makedirs(os.path.join(ROOT, "results"), exist_ok=True)
    t0 = time.time()

    print("== predittore riusato (results/predictor_density_sweep.pt, §11) ==")
    model = SocialSTGCNN(obs_len=OBS_LEN, pred_len=PRED_LEN,
                          hidden_dim=cfg["predictor"]["hidden_dim"])
    model.load_state_dict(torch.load(percorsi.PREDICTOR_DENSITY))
    model.eval()

    levels = []
    for n_peds in DENSITY_GRID:
        print(f"== n_peds={n_peds} (gruppi da {sfm_cfg_groups.get('group_size')}) ==")
        lvl = run_one_level(model, n_peds, sfm_cfg_groups, cfg["seed"])
        levels.append(lvl)
        a = lvl["test_A_predictability"]
        ville = lvl["test_C_ville"]
        print(f"   R^2 continuo={a['r2_continuous_observed']:.4f} p_perm={a['r2_continuous_p_perm']:.3f} | "
              f"P(Ville)={ville['empirical_P_sup_M_ge_1_over_delta']:.4f} "
              f"({lvl['n_trajectories']} traiettorie)  ({time.time()-t0:.0f}s)")
        for aa in lvl["test_B_autocorrelation"]:
            flag = "  <-- oltre banda" if aa["significant"] else ""
            print(f"      autocorr lag={aa['lag']}: {aa['autocorr']:+.3f} (banda ±{aa['band_2se']:.3f}){flag}")

        with open(os.path.join(ROOT, "results/verify_cmd_groups_summary.json"), "w") as f:
            json.dump({"group_size": sfm_cfg_groups.get("group_size"), "density_grid": DENSITY_GRID,
                       "levels": levels}, f, indent=2)

    print(f"fatto in {time.time()-t0:.0f}s totali. Riepilogo in results/verify_cmd_groups_summary.json")


if __name__ == "__main__":
    main()
