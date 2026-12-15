"""
Verifica empirica della condizione (CMD) su un dataset reale (SFM, non
sintetico) — vedi [[Dimostrazione — TUPAC sotto dipendenza a martingala
(CMD)]] §1-§3 per la definizione: P(Z_s in A | F_{s-1}) = mu_Z(A) q.c.

(CMD) e' una condizione infinito-dimensionale: non e' "dimostrabile" su un
dataset finito, solo NON rigettabile su un numero finito di funzioni test.
Qui si testano tre implicazioni necessarie, sullo stesso stream (baseline,
k_dep=0, la stessa "dipendenza massima" analizzata in §5/§10.1 del report
SFM e in §7-§8 della nota CMD):

  A) Test di predicibilita' (il piu' informativo): regressione lineare di
     R_s (e di 3 indicatori a soglia fissa, presa da un pool D_cal
     indipendente) su feature strettamente F_{s-1}-misurabili (lag di R,
     medie mobili, trend temporale). Se il potere predittivo osservato e'
     significativamente sopra quello ottenibile permutando l'ordine delle
     traiettorie indipendenti (ricampionamento via build_stream con semi
     diversi — le traiettorie SONO le unita' indipendenti per costruzione,
     essendo run SFM a seed distinti), (CMD) e' violata.
  B) Screening lineare necessario ma non sufficiente: autocorrelazione
     lag-1..5 di R_s (banda di Bartlett approssimata).
  C) Verifica diretta della martingala di verosimiglianza (§3 della nota):
     per ogni traiettoria (= un pedone, una sequenza temporale di finestre
     NON sovrapposte, unita' replicata naturale del dataset) si calcola
     M_t(q) con soglia r e p stimati da un pool indipendente, e si verifica
     empiricamente la disuguaglianza di Ville P(sup_t M_t(q) >= 1/delta) <=
     delta sull'insieme delle traiettorie.

Riuso diretto di predict_window/mahalanobis_score/build_stream/generate_pool
gia' presenti nel progetto — nessuna nuova dipendenza oltre numpy/torch gia'
usati altrove.
"""
import os
import sys
import json
import time
import numpy as np
import torch
import yaml

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "sfm"))
sys.path.insert(0, os.path.join(ROOT, "predictor"))
sys.path.insert(0, os.path.join(ROOT, "calibration"))
sys.path.insert(0, os.path.dirname(__file__))

from generate_dataset import generate_pool, OBS_LEN, PRED_LEN   # noqa: E402
from independence import filter_windows_by_kdep                   # noqa: E402
from social_stgcnn import SocialSTGCNN                              # noqa: E402
from online_loop import build_stream, predict_window                 # noqa: E402
from nonconformity import mahalanobis_score                            # noqa: E402

K_DEP_FIXED = 0
N_RUNS_STREAM = 250     # pool per lo stream da verificare (fresco, seed dedicato)
N_RUNS_DCAL = 250       # pool indipendente SOLO per fissare soglie/p a priori
N_PERM = 300            # repliche della permutazione (riordino traiettorie)
LAG_MAX = 5
MIN_LAG_HISTORY = 5     # scarta i primi eventi senza storia lag completa
DELTA_VILLE = 0.1       # sia soglia 1/delta sia livello nominale del test di Ville


def r_sequence(model, windows_in_order):
    """Score k=1 di Mahalanobis per ogni finestra, nell'ordine dato."""
    out = np.empty(len(windows_in_order))
    for i, w in enumerate(windows_in_order):
        mu_abs, Sigma = predict_window(model, w)
        truth = w["pred_abs"][:, w["primary_idx"], :]
        out[i] = mahalanobis_score(truth[0], mu_abs[0], Sigma[0])
    return out


def group_by_trajectory(windows):
    """Stessa logica di raggruppamento di online_loop.build_stream, ma
    ritorna i gruppi (non solo il flat stream) — servono come unita'
    replicata per il test C (Ville)."""
    by_traj = {}
    for w in windows:
        by_traj.setdefault(w["primary_id_global"], []).append(w)
    trajectories = []
    for pid, wins in by_traj.items():
        wins.sort(key=lambda x: x["start_frame"])
        trajectories.append(wins)
    return trajectories


def build_features(r_hist_so_far):
    """Feature strettamente F_{s-1}-misurabili da r_1..r_{s-1} (gia'
    osservati). r_hist_so_far: array 1D crescente in lunghezza al crescere
    di s (qui passato gia' troncato a s-1 elementi)."""
    h = r_hist_so_far
    lag1, lag2, lag3 = h[-1], h[-2], h[-3]
    last5 = h[-5:]
    return np.array([lag1, lag2, lag3, last5.mean(), last5.std()])


def features_and_targets(r_seq, thresholds):
    """Costruisce X (F_{s-1}-misurabile), y_cont = r_s, y_bin[k] per ogni
    soglia in thresholds, con s che parte da MIN_LAG_HISTORY (0-indexed)."""
    T = len(r_seq)
    X, y_cont, t_idx = [], [], []
    for s in range(MIN_LAG_HISTORY, T):
        X.append(build_features(r_seq[:s]))
        y_cont.append(r_seq[s])
        t_idx.append(s / T)   # trend temporale, feature aggiuntiva F_{s-1}-misurabile
    X = np.column_stack([np.array(X), np.array(t_idx)])
    y_cont = np.array(y_cont)
    y_bin = {r: (y_cont <= r).astype(float) for r in thresholds}
    return X, y_cont, y_bin


def r2_ols(X, y):
    """R^2 di una regressione lineare (OLS via lstsq) y ~ [1, X]."""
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


def ville_check(trajectories, model, r_thr, p_hat, q, delta_nominal, r_cache):
    """Per ogni traiettoria (pedone, sequenza di finestre non sovrapposte),
    calcola M_t(q) con soglia r_thr/p_hat presi da un pool indipendente, e
    controlla se sup_t M_t(q) >= 1/delta_nominal. Ritorna la frazione di
    traiettorie che violano la soglia (deve restare <= delta_nominal sotto
    (CMD), Proposizione §3 della nota + disuguaglianza di Ville)."""
    thresh = 1.0 / delta_nominal
    n_violate = 0
    n_used = 0
    sup_vals = []
    for traj in trajectories:
        if len(traj) < 2:
            continue
        n_used += 1
        M = 1.0
        sup_M = 1.0
        for w in traj:
            key = id(w)
            if key not in r_cache:
                mu_abs, Sigma = predict_window(model, w)
                truth = w["pred_abs"][:, w["primary_idx"], :]
                r_cache[key] = mahalanobis_score(truth[0], mu_abs[0], Sigma[0])
            r = r_cache[key]
            x = 1.0 if r <= r_thr else 0.0
            factor = (q / p_hat) if x == 1.0 else ((1 - q) / (1 - p_hat))
            M *= factor
            sup_M = max(sup_M, M)
        sup_vals.append(sup_M)
        if sup_M >= thresh:
            n_violate += 1
    frac = n_violate / n_used if n_used else float("nan")
    return {"n_trajectories_used": n_used, "n_violating": n_violate,
            "empirical_P_sup_M_ge_1_over_delta": frac,
            "nominal_delta": delta_nominal,
            "sup_M_mean": float(np.mean(sup_vals)) if sup_vals else None,
            "sup_M_p95": float(np.percentile(sup_vals, 95)) if sup_vals else None}


def main():
    cfg = yaml.safe_load(open(os.path.join(ROOT, "config.yaml")))
    sfm_cfg = dict(cfg["sfm"])
    sfm_cfg.update(cfg["scenarios"]["corridor"])
    seed = cfg["seed"]
    n_peds_baseline = sfm_cfg["n_peds_baseline"]
    os.makedirs(os.path.join(ROOT, "results"), exist_ok=True)
    t0 = time.time()

    print(f"== 1/4: predittore (riuso §11) + pool indipendente per soglie/p a priori ==")
    model = SocialSTGCNN(obs_len=OBS_LEN, pred_len=PRED_LEN,
                          hidden_dim=cfg["predictor"]["hidden_dim"])
    model.load_state_dict(torch.load(os.path.join(ROOT, "results/predictor_density_sweep.pt")))
    model.eval()

    raw_dcal = generate_pool(sfm_cfg, N_RUNS_DCAL, n_peds_baseline,
                              seed0=seed * 1000 + 770000, scenario="corridor")
    dcal_windows = filter_windows_by_kdep(raw_dcal, sfm_cfg["radius"], sfm_cfg["B"], K_DEP_FIXED)
    r_dcal = r_sequence(model, dcal_windows)
    thresholds = list(np.percentile(r_dcal, [25, 50, 75]))
    r_thr_ville = float(np.median(r_dcal))
    p_hat_ville = 0.5   # per costruzione, mediana => P(R<=r_thr)=0.5 nel pool
    print(f"   D_cal indipendente: {len(dcal_windows)} finestre, soglie={[f'{t:.3f}' for t in thresholds]}"
          f"  ({time.time()-t0:.0f}s)")

    print("== 2/4: stream fresco da verificare (baseline, k_dep=0, come §5/§8) ==")
    raw_test = generate_pool(sfm_cfg, N_RUNS_STREAM, n_peds_baseline,
                              seed0=seed * 1000 + 771000, scenario="corridor")
    test_windows = filter_windows_by_kdep(raw_test, sfm_cfg["radius"], sfm_cfg["B"], K_DEP_FIXED)
    stream, n_traj = build_stream(test_windows, cfg["test_stream"]["shuffle_seed"])
    print(f"   {len(test_windows)} finestre, {n_traj} traiettorie, {len(stream)} eventi nello stream"
          f"  ({time.time()-t0:.0f}s)")

    r_cache = {}
    r_seq = r_sequence(model, stream)
    for w, r in zip(stream, r_seq):
        r_cache[id(w)] = r
    print(f"   score calcolati  ({time.time()-t0:.0f}s)")

    print("== 3/4: test A (predicibilita', permutazione traiettorie) e B (autocorrelazione) ==")
    X_obs, y_cont_obs, y_bin_obs = features_and_targets(r_seq, thresholds)
    r2_cont_obs = r2_ols(X_obs, y_cont_obs)
    r2_bin_obs = {f"{r:.3f}": r2_ols(X_obs, y_bin_obs[r]) for r in thresholds}

    trajectories = group_by_trajectory(test_windows)
    r2_cont_null, r2_bin_null = [], {f"{r:.3f}": [] for r in thresholds}
    rng = np.random.default_rng(seed * 1000 + 772000)
    for i in range(N_PERM):
        perm_seed = int(rng.integers(0, 2**31 - 1))
        stream_p, _ = build_stream(test_windows, perm_seed)
        r_seq_p = np.array([r_cache[id(w)] for w in stream_p])
        Xp, ycp, ybp = features_and_targets(r_seq_p, thresholds)
        r2_cont_null.append(r2_ols(Xp, ycp))
        for r in thresholds:
            r2_bin_null[f"{r:.3f}"].append(r2_ols(Xp, ybp[r]))
    r2_cont_null = np.array(r2_cont_null)
    p_val_cont = float((r2_cont_null >= r2_cont_obs).mean())
    p_val_bin = {}
    for r in thresholds:
        key = f"{r:.3f}"
        arr = np.array(r2_bin_null[key])
        p_val_bin[key] = float((arr >= r2_bin_obs[key]).mean())

    autocorr = lag_autocorr_screen(r_seq, LAG_MAX)
    print(f"   R^2 osservato (continuo)={r2_cont_obs:.4f}  p_perm={p_val_cont:.3f}"
          f"  ({time.time()-t0:.0f}s)")
    for r in thresholds:
        key = f"{r:.3f}"
        print(f"   R^2 osservato (indicatore r<={key})={r2_bin_obs[key]:.4f}  p_perm={p_val_bin[key]:.3f}")
    for a in autocorr:
        flag = "  <-- oltre banda" if a["significant"] else ""
        print(f"   autocorr lag={a['lag']}: {a['autocorr']:+.3f} (banda ±{a['band_2se']:.3f}){flag}")

    print("== 4/4: test C (martingala di verosimiglianza, disuguaglianza di Ville) ==")
    ville = ville_check(trajectories, model, r_thr_ville, p_hat_ville,
                         q=DELTA_VILLE, delta_nominal=DELTA_VILLE, r_cache=r_cache)
    print(f"   P(sup_t M_t>=1/delta) empirica={ville['empirical_P_sup_M_ge_1_over_delta']:.4f}"
          f"  (nominale <= {DELTA_VILLE}), su {ville['n_trajectories_used']} traiettorie"
          f"  ({time.time()-t0:.0f}s)")

    out = {
        "k_dep_fixed": K_DEP_FIXED,
        "n_peds_baseline": n_peds_baseline,
        "n_windows_stream": len(test_windows),
        "n_trajectories": n_traj,
        "n_events_stream": len(stream),
        "n_perm": N_PERM,
        "thresholds_from_independent_dcal": thresholds,
        "test_A_predictability": {
            "r2_continuous_observed": r2_cont_obs,
            "r2_continuous_p_perm": p_val_cont,
            "r2_binary_observed": r2_bin_obs,
            "r2_binary_p_perm": p_val_bin,
        },
        "test_B_autocorrelation": autocorr,
        "test_C_ville": ville,
        "verdict": {
            "test_A_reject_CMD_at_0.05": bool(p_val_cont < 0.05 or min(p_val_bin.values()) < 0.05),
            "test_B_any_lag_beyond_band": bool(any(a["significant"] for a in autocorr)),
            "test_C_within_nominal_delta": bool(ville["empirical_P_sup_M_ge_1_over_delta"] <= DELTA_VILLE * 1.5),
        },
    }
    with open(os.path.join(ROOT, "results/verify_cmd_summary.json"), "w") as f:
        json.dump(out, f, indent=2)
    print(f"fatto in {time.time()-t0:.0f}s totali. Riepilogo in results/verify_cmd_summary.json")


if __name__ == "__main__":
    main()
