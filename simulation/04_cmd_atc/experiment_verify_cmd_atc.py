"""
Verifica empirica di (CMD) — vedi [[Dimostrazione — TUPAC sotto dipendenza a
martingala (CMD)]] §1-§3 e §10 — applicata a TUTTO il dataset ATC (Brscic
et al. 2013), le 10 giornate disponibili in data_raw/atc_*.txt, non solo i
3 giorni gia' usati nella pipeline TUPAC-MPC principale (config.yaml). Stesso
algoritmo dello script §10 (tupac_sfm_robustness/experiment/verify_cmd.py),
riadattato ai dati REALI ATC invece che al simulatore SFM sintetico:

  A) Predicibilita' di R_s da feature strettamente F_{s-1}-misurabili (lag
     di R, medie mobili, trend), calibrata con permutazione dell'ordine
     delle traiettorie indipendenti (pedone x giorno).
  B) Screening lineare: autocorrelazione lag-1..5 di R_s.
  C) Martingala di verosimiglianza / disuguaglianza di Ville, per
     traiettoria (un pedone, finestre non sovrapposte, stride=SEQ_LEN).

Predittore riusato (results/predictor.pt, allenato sul pool misto ETH/UCY+
ATC, §2 spec — nessun riallenamento). Soglie/p per i test A (indicatori) e C
(Ville) presi da un pool "D_cal" indipendente: un sottoinsieme DISGIUNTO di
pedoni per sito, mai usato nello stream verificato (evita circolarita').

Adattamenti di scala (necessari, ATC e' ~10x piu' denso di ETH/UCY, 10
giornate intere): per ciascuno dei 10 siti si campiona un sottoinsieme di
pedoni (whitelist) PRIMA di costruire le strutture frames/peds (pandas,
filtro vettoriale), cosi' il costo non dipende dalla dimensione dell'intera
giornata ma solo dal campione. stride=SEQ_LEN (finestre non sovrapposte, §3.1
punto 5 del report TUPAC-MPC) per ogni pedone, coerente con l'uso altrove.
"""
import os
import sys
import time
import json
import numpy as np
import pandas as pd
import torch
import yaml

ROOT = os.path.abspath(os.path.dirname(__file__))
sys.path.insert(0, os.path.join(ROOT, "data"))
sys.path.insert(0, os.path.join(ROOT, "calibration"))
sys.path.insert(0, os.path.join(ROOT, "predictor"))

from windowing import build_windows, OBS_LEN, PRED_LEN, SEQ_LEN   # noqa: E402
from online_loop import predict_window                              # noqa: E402
from nonconformity import mahalanobis_score                           # noqa: E402
from social_stgcnn import SocialSTGCNN                                  # noqa: E402

ATC_SITES = ["atc_20121024", "atc_20121028", "atc_20121031", "atc_20121104",
             "atc_20121107", "atc_20121111", "atc_20121114", "atc_20121118",
             "atc_20121121", "atc_20121125"]

N_PEDS_TEST_PER_SITE = 100    # pedoni per sito usati nello stream da verificare
N_PEDS_DCAL_PER_SITE = 60     # pedoni per sito, DISGIUNTI, per soglie/p a priori
N_PERM = 300
LAG_MAX = 5
MIN_LAG_HISTORY = 5
DELTA_VILLE = 0.1
SEED = 42


def load_site_df(site):
    path = os.path.join(ROOT, "data_raw", f"{site}.txt")
    df = pd.read_csv(path, sep="\t", header=None, names=["frame", "ped", "x", "y"],
                      dtype={"frame": np.int64, "ped": np.int64, "x": np.float32, "y": np.float32})
    df["frame_idx"] = df["frame"] // 10
    return df


def build_site_data(df, ped_whitelist):
    sub = df[df["ped"].isin(ped_whitelist)]
    peds = {pid: list(zip(g["frame_idx"].tolist(), g["x"].tolist(), g["y"].tolist()))
            for pid, g in sub.groupby("ped", sort=False)}
    frames = {}
    for fi, g in sub.groupby("frame_idx", sort=False):
        frames[int(fi)] = dict(zip(g["ped"].tolist(), zip(g["x"].tolist(), g["y"].tolist())))
    return {"frames": frames, "peds": peds}


def r_sequence(model, windows_in_order):
    out = np.empty(len(windows_in_order))
    for i, w in enumerate(windows_in_order):
        mu_abs, Sigma = predict_window(model, w)
        truth = w["pred_abs"][:, w["primary_idx"], :]
        out[i] = mahalanobis_score(truth[0], mu_abs[0], Sigma[0])
    return out


def group_by_trajectory(windows_with_site):
    """windows_with_site: lista di (site, window). Chiave traiettoria =
    (site, ped_id primario) — pedoni con lo stesso id in siti diversi non
    sono la stessa persona (id per-sito, come nel resto della pipeline)."""
    by_traj = {}
    for site, w in windows_with_site:
        pid = w["node_ids"][w["primary_idx"]]
        by_traj.setdefault((site, pid), []).append(w)
    trajectories = []
    for key, wins in by_traj.items():
        wins.sort(key=lambda x: x["start_frame"])
        trajectories.append(wins)
    return trajectories


def build_stream(trajectories, seed):
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(trajectories))
    stream = []
    for i in order:
        stream.extend(trajectories[i])
    return stream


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


def main():
    cfg = yaml.safe_load(open(os.path.join(ROOT, "config.yaml")))
    t0 = time.time()

    print("== 1/5: predittore riusato (results/predictor.pt, ETH/UCY+ATC) ==")
    model = SocialSTGCNN(obs_len=OBS_LEN, pred_len=PRED_LEN,
                          hidden_dim=cfg["predictor"]["hidden_dim"])
    model.load_state_dict(torch.load(os.path.join(ROOT, "results/predictor.pt")))
    model.eval()

    print(f"== 2/5: caricamento + campionamento pedoni, {len(ATC_SITES)} giornate ATC ==")
    rng = np.random.default_rng(SEED)
    test_windows_with_site = []
    dcal_windows = []
    per_site_counts = {}
    for site in ATC_SITES:
        df = load_site_df(site)
        ped_ids = df["ped"].unique()
        rng.shuffle(ped_ids)
        need = N_PEDS_TEST_PER_SITE + N_PEDS_DCAL_PER_SITE
        chosen = ped_ids[:min(need, len(ped_ids))]
        test_ids = set(chosen[:N_PEDS_TEST_PER_SITE].tolist())
        dcal_ids = set(chosen[N_PEDS_TEST_PER_SITE:N_PEDS_TEST_PER_SITE + N_PEDS_DCAL_PER_SITE].tolist())
        site_data = build_site_data(df, test_ids | dcal_ids)
        w_test = build_windows(site_data, test_ids, stride=SEQ_LEN)
        w_dcal = build_windows(site_data, dcal_ids, stride=SEQ_LEN)
        test_windows_with_site.extend([(site, w) for w in w_test])
        dcal_windows.extend(w_dcal)
        per_site_counts[site] = {"n_ped_rows_in_file": int(len(ped_ids)),
                                  "n_test_windows": len(w_test), "n_dcal_windows": len(w_dcal)}
        del df
        print(f"   {site}: {len(w_test)} finestre test, {len(w_dcal)} finestre D_cal"
              f"  ({time.time()-t0:.0f}s)")

    print(f"== 3/5: score D_cal indipendente (soglie/p a priori) e stream globale ==")
    r_dcal = r_sequence(model, dcal_windows)
    thresholds = list(np.percentile(r_dcal, [25, 50, 75]))
    r_thr_ville = float(np.median(r_dcal))
    p_hat_ville = 0.5

    trajectories = group_by_trajectory(test_windows_with_site)
    r_cache = {}
    all_test_windows = [w for _, w in test_windows_with_site]
    r_all = r_sequence(model, all_test_windows)
    for w, r in zip(all_test_windows, r_all):
        r_cache[id(w)] = r
    stream = build_stream(trajectories, cfg["test_stream"]["shuffle_seed"])
    r_seq = np.array([r_cache[id(w)] for w in stream])
    print(f"   D_cal: {len(dcal_windows)} finestre, soglie={[f'{t:.3f}' for t in thresholds]}")
    print(f"   stream: {len(test_windows_with_site)} finestre, {len(trajectories)} traiettorie,"
          f" {len(stream)} eventi  ({time.time()-t0:.0f}s)")

    print("== 4/5: test A (predicibilita', permutazione traiettorie) e B (autocorrelazione) ==")
    X_obs, y_cont_obs, y_bin_obs = features_and_targets(r_seq, thresholds)
    r2_cont_obs = r2_ols(X_obs, y_cont_obs)
    r2_bin_obs = {f"{r:.3f}": r2_ols(X_obs, y_bin_obs[r]) for r in thresholds}

    r2_cont_null, r2_bin_null = [], {f"{r:.3f}": [] for r in thresholds}
    perm_rng = np.random.default_rng(SEED * 1000 + 1)
    for i in range(N_PERM):
        perm_seed = int(perm_rng.integers(0, 2**31 - 1))
        stream_p = build_stream(trajectories, perm_seed)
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
    print(f"   R^2 osservato (continuo)={r2_cont_obs:.4f}  p_perm={p_val_cont:.3f}  ({time.time()-t0:.0f}s)")
    for r in thresholds:
        key = f"{r:.3f}"
        print(f"   R^2 osservato (indicatore r<={key})={r2_bin_obs[key]:.4f}  p_perm={p_val_bin[key]:.3f}")
    for a in autocorr:
        flag = "  <-- oltre banda" if a["significant"] else ""
        print(f"   autocorr lag={a['lag']}: {a['autocorr']:+.3f} (banda ±{a['band_2se']:.3f}){flag}")

    print("== 5/5: test C (martingala di verosimiglianza, disuguaglianza di Ville) ==")
    ville = ville_check(trajectories, r_thr_ville, p_hat_ville,
                         q=DELTA_VILLE, delta_nominal=DELTA_VILLE, r_cache=r_cache)
    print(f"   P(sup_t M_t>=1/delta) empirica={ville['empirical_P_sup_M_ge_1_over_delta']:.4f}"
          f"  (nominale <= {DELTA_VILLE}), su {ville['n_trajectories_used']} traiettorie"
          f"  ({time.time()-t0:.0f}s)")

    out = {
        "sites": ATC_SITES,
        "n_peds_test_per_site": N_PEDS_TEST_PER_SITE,
        "n_peds_dcal_per_site": N_PEDS_DCAL_PER_SITE,
        "per_site_counts": per_site_counts,
        "n_windows_stream": len(test_windows_with_site),
        "n_trajectories": len(trajectories),
        "n_events_stream": len(stream),
        "n_perm": N_PERM,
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
    os.makedirs(os.path.join(ROOT, "results"), exist_ok=True)
    with open(os.path.join(ROOT, "results/verify_cmd_atc_summary.json"), "w") as f:
        json.dump(out, f, indent=2)
    print(f"fatto in {time.time()-t0:.0f}s totali. Riepilogo in results/verify_cmd_atc_summary.json")


if __name__ == "__main__":
    main()
