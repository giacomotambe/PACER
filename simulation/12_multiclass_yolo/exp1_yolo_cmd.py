"""
Esperimento 2 -- PASSO 4: diagnostica CMD sullo stream reale degli score di classificazione s(x_t, S_t).
Adattato da 04_cmd_atc/experiment_verify_cmd_atc.py (stessi test A, B, C, stesse feature, soglie da un
pool D_cal indipendente). Evidenza NON dimostrativa: CMD e' un'assunzione, i test possono solo rifiutarla
o non rifiutarla.

Stream: sequenze di test (split del PASSO 3) concatenate con l'ordine del seed 0 (come shuffle_seed nel
codice ATC), ordine temporale dentro ogni sequenza. D_cal per le soglie: score delle sequenze di
calibrazione (0001, 0015, 0016, 0017), disgiunte dallo stream.

  A) Predicibilita' di R_s da feature F_{s-1}-misurabili (lag 1-3, media/std degli ultimi 5, t/T), OLS, R^2
     sul continuo e sugli indicatori 1[R<=r], r = quantili 25/50/75% di D_cal. Due nulli:
       A1 (fedele ad ATC): permutazione dell'ordine delle unita' indipendenti, qui le SEQUENZE. Nota: lo stream
          osservato e' esso stesso una tale permutazione, quindi A1 non ha potenza contro la dipendenza DENTRO
          una sequenza; si riporta per coerenza col codice ATC.
       A2 [AGGIUNTO]: permutazione delle singole detection (nullo scambiabile, quello che PACER assume).
  B) Autocorrelazione lag 1..5 di R_s, banda +-2/sqrt(n).
  C) Martingala di verosimiglianza / Ville per traccia (unita' = (sequenza, track_id) del GT associato):
       C1 (fedele ad ATC): x=1[R<=mediana D_cal], p_hat=0.5, q=delta=0.1.
       C2 [AGGIUNTO, al livello operativo]: x=1[R<=quantile 0.90 di D_cal], p_hat=0.90, alternativa q=0.70.
     Si riporta la frazione di tracce con sup M >= 1/delta (nominale <= delta=0.1 se CMD e p_hat corretti).
  D) [AGGIUNTO] Eterogeneita' tra sequenze: chi-quadro sulla tabella sequenza x 1[R > q_pop(1-alpha)],
     alpha=0.05 e 0.10 (q_pop = quantile di tutti i TP). Rifiuto = le sequenze non sono scambiabili tra loro.
"""
import json
import os
import sys

import numpy as np
from scipy.stats import chi2_contingency

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "00_common", "calibration"))
import exp1_yolo_calibrate as E  # noqa: E402

N_PERM, LAG_MAX, MIN_LAG_HISTORY, DELTA_VILLE, SEED = 300, 5, 5, 0.1, 42
STREAM_SEED = 0
CASES = [("A", "lac"), ("B", "lac"), ("A", "aps"), ("B", "aps")]


def features(r):
    """Vettoriale, equivalente a build_features/features_and_targets dello script ATC."""
    T = len(r)
    s = np.arange(MIN_LAG_HISTORY, T)
    lag1, lag2, lag3 = r[s - 1], r[s - 2], r[s - 3]
    w = np.lib.stride_tricks.sliding_window_view(r, 5)[s - 5]  # r[s-5:s]
    X = np.column_stack([lag1, lag2, lag3, w.mean(1), w.std(1), s / T])
    return X, r[s]


def r2_ols(X, y):
    Xd = np.column_stack([np.ones(len(X)), X])
    beta, *_ = np.linalg.lstsq(Xd, y, rcond=None)
    ss_res = np.sum((y - Xd @ beta) ** 2); ss_tot = np.sum((y - y.mean()) ** 2)
    return 0.0 if ss_tot <= 0 else float(1 - ss_res / ss_tot)


def r2_all(r, thresholds):
    X, y = features(r)
    return [r2_ols(X, y)] + [r2_ols(X, (y <= th).astype(float)) for th in thresholds]


def autocorr(r):
    x = r - r.mean(); den = np.sum(x ** 2); band = 2.0 / np.sqrt(len(r))
    return [{"lag": L, "autocorr": float(np.sum(x[:-L] * x[L:]) / den), "band_2se": band,
             "significant": bool(abs(np.sum(x[:-L] * x[L:]) / den) > band)} for L in range(1, LAG_MAX + 1)]


def ville(tracks, thr, p_hat, q):
    sup = []
    for r in tracks:
        if len(r) < 2:
            continue
        x = r <= thr
        logM = np.cumsum(np.where(x, np.log(q / p_hat), np.log((1 - q) / (1 - p_hat))))
        sup.append(max(1.0, float(np.exp(logM.max()))))
    sup = np.array(sup)
    return {"n_tracks": int(len(sup)), "n_violating": int((sup >= 1 / DELTA_VILLE).sum()),
            "empirical_P_sup_M_ge_1_over_delta": float((sup >= 1 / DELTA_VILLE).mean()),
            "nominal_delta": DELTA_VILLE, "p_hat": p_hat, "q_alt": q, "threshold": float(thr),
            "empirical_P_x1_stream": float(np.mean(np.concatenate(tracks) <= thr))}


def run_case(variant, score):
    d, K, S, _ = E.load(variant)
    SC = E.class_scores(K, score)
    st = SC[np.arange(len(S)), S]
    seqs = d.seq.to_numpy(); cal = np.isin(seqs, E.CAL_SEQS)
    test = sorted(set(seqs[~cal])); blocks = {s: np.where(seqs == s)[0] for s in test}
    order = np.random.default_rng(STREAM_SEED).permutation(len(test))
    idx = np.concatenate([blocks[test[i]] for i in order])
    r = st[idx]
    r_dcal = st[cal]
    thresholds = list(np.percentile(r_dcal, [25, 50, 75]))
    names = ["continuo"] + [f"r<={t:.6g}" for t in thresholds]

    obs = r2_all(r, thresholds)
    rng = np.random.default_rng(SEED * 1000 + 1)
    null_seq, null_det = [], []
    for _ in range(N_PERM):
        o = rng.permutation(len(test))
        null_seq.append(r2_all(st[np.concatenate([blocks[test[i]] for i in o])], thresholds))
        null_det.append(r2_all(rng.permutation(r), thresholds))
    null_seq, null_det = np.array(null_seq), np.array(null_det)
    pA1 = [float((null_seq[:, j] >= obs[j]).mean()) for j in range(len(obs))]
    pA2 = [float((null_det[:, j] >= obs[j]).mean()) for j in range(len(obs))]

    ac = autocorr(r)
    tid = d.track_id.to_numpy()
    tracks = [st[idx][(seqs[idx] == s) & (tid[idx] == t)] for s in test for t in np.unique(tid[seqs == s])]
    tracks = [x for x in tracks if len(x)]
    C1 = ville(tracks, float(np.median(r_dcal)), 0.5, DELTA_VILLE)
    C2 = ville(tracks, float(np.quantile(r_dcal, 0.90)), 0.90, 0.70)

    D = {}
    for a in (0.05, 0.10):
        qpop = np.quantile(st, 1 - a)
        allseq = sorted(set(seqs))
        tab = np.array([[np.sum((seqs == s) & (st > qpop)), np.sum((seqs == s) & (st <= qpop))] for s in allseq])
        chi2, p, dof, _ = chi2_contingency(tab)
        D[str(a)] = {"chi2": float(chi2), "dof": int(dof), "p_value": float(p),
                     "rate_per_seq": {s: float(t[0] / t.sum()) for s, t in zip(allseq, tab)}}

    out = {"variant": variant, "score": score, "n_stream": int(len(r)), "n_dcal": int(len(r_dcal)),
           "n_test_sequences": len(test), "stream_order": [test[i] for i in order], "n_perm": N_PERM,
           "thresholds_from_dcal": thresholds,
           "A_r2_observed": dict(zip(names, obs)),
           "A1_p_perm_sequences": dict(zip(names, pA1)), "A2_p_perm_detections": dict(zip(names, pA2)),
           "A2_null_r2_p95": dict(zip(names, np.percentile(null_det, 95, axis=0).tolist())),
           "B_autocorr": ac, "C1_ville_median": C1, "C2_ville_level90": C2, "D_heterogeneity": D}
    out["verdict"] = {
        "A1_reject_at_0.05": bool(min(pA1) < 0.05),
        "A2_reject_at_0.05": bool(min(pA2) < 0.05),
        "B_any_lag_beyond_band": bool(any(a["significant"] for a in ac)),
        "C1_within_nominal_delta": bool(C1["empirical_P_sup_M_ge_1_over_delta"] <= DELTA_VILLE * 1.5),
        "C2_within_nominal_delta": bool(C2["empirical_P_sup_M_ge_1_over_delta"] <= DELTA_VILLE * 1.5),
        "D_reject_homogeneity_at_0.05": bool(min(v["p_value"] for v in D.values()) < 0.05),
    }
    return out


def main():
    res = {}
    for v, s in CASES:
        o = run_case(v, s)
        res[f"{v}_{s}"] = o
        print(f"\n=== variante {v}, score {s}: stream n={o['n_stream']}, D_cal n={o['n_dcal']} ===")
        for k in o["A_r2_observed"]:
            print(f"  A  R2[{k}]={o['A_r2_observed'][k]:.4f}  p_A1(seq)={o['A1_p_perm_sequences'][k]:.3f}  "
                  f"p_A2(det)={o['A2_p_perm_detections'][k]:.3f}  (R2 nullo A2 p95={o['A2_null_r2_p95'][k]:.4f})")
        print("  B  autocorr: " + ", ".join(f"lag{a['lag']}={a['autocorr']:+.3f}" for a in o["B_autocorr"]) +
              f"  (banda +-{o['B_autocorr'][0]['band_2se']:.3f})")
        for c in ("C1_ville_median", "C2_ville_level90"):
            x = o[c]
            print(f"  {c}: P(sup M>=1/delta)={x['empirical_P_sup_M_ge_1_over_delta']:.3f} su {x['n_tracks']} tracce "
                  f"(nominale <= {DELTA_VILLE}; P(x=1) stream={x['empirical_P_x1_stream']:.3f} vs p_hat={x['p_hat']})")
        for a, x in o["D_heterogeneity"].items():
            print(f"  D  alpha={a}: chi2={x['chi2']:.1f} dof={x['dof']} p={x['p_value']:.2e}")
        print("  verdetto:", o["verdict"])
    with open(os.path.join(E.RES, "exp1_yolo_cmd_summary.json"), "w") as f:
        json.dump(res, f, indent=2)


if __name__ == "__main__":
    main()
