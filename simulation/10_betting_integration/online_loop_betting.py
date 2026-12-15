"""
Integrazione di QUANTILE_TUPAC-BET (quantile_tupac_betting.py) nel ciclo di
calibrazione online — generica, non lega a SFM o ATC: prende come parametri
le funzioni predict_window/mahalanobis_score/ellipse_area, che nei due
progetti hanno GIA' la stessa identica firma (verificato confrontando
00_common/calibration/{online_loop,nonconformity}.py con l'equivalente usato
da 04_cmd_atc/experiment_verify_cmd_atc.py), quindi un'unica funzione qui
serve sia SFM sia ATC senza duplicazione.

Mirror di run_online() in online_loop.py (versione KL), stessa struttura,
stesso formato di record risultato (solo campi rinominati *_bet), cosi' i
risultati dei due algoritmi si possono unire per confronto diretto.
"""
import numpy as np

from quantile_tupac_betting import BettingQuantileTracker


def compute_cal_pools_generic(model, cal_windows, H, predict_window_fn, mahalanobis_score_fn):
    """Come compute_cal_pools() di online_loop.py, ma parametrizzata — le
    liste ritornate sono ORDINATE (stessa convenzione), NON pronte per il
    warm-start betting cosi' come sono (vedi warmup_scores_random_order)."""
    pools = {k: [] for k in range(1, H + 1)}
    for w in cal_windows:
        mu_abs, Sigma = predict_window_fn(model, w)
        truth = w["pred_abs"][:, w["primary_idx"], :]
        for k in range(1, H + 1):
            r = mahalanobis_score_fn(truth[k - 1], mu_abs[k - 1], Sigma[k - 1])
            pools[k].append(r)
    for k in pools:
        pools[k] = sorted(pools[k])
    return pools


def warmup_scores_random_order(pools, seed):
    """IMPORTANTE (vedi avviso in quantile_tupac_betting.py): pools[k] e'
    ordinato crescente — alimentare il tracker in quell'ordine violerebbe
    (CMD) durante il warm-up. Qui si rimescola con un seed fisso: una
    permutazione uniformemente casuale di un multiset ha la stessa
    distribuzione qualunque sia l'ordine di partenza, quindi e' equivalente,
    in legge, a pescare i punteggi di D_cal nel loro ordine "naturale"
    (le finestre di D_cal sono gia' incontri indipendenti per costruzione,
    § build_stream/generate_pool)."""
    rng = np.random.default_rng(seed)
    out = {}
    for k, scores in pools.items():
        arr = np.array(scores, dtype=float)
        out[k] = rng.permutation(arr).tolist()
    return out


def run_online_betting(model, cal_windows, stream, cfg, predict_window_fn,
                        mahalanobis_score_fn, ellipse_area_fn, H=None,
                        warmup_seed=0):
    H = H or cfg["H"]
    alpha, delta = cfg["alpha"], cfg["delta"]
    alpha_win = alpha / H

    pools = compute_cal_pools_generic(model, cal_windows, H, predict_window_fn,
                                       mahalanobis_score_fn)
    pools_shuffled = warmup_scores_random_order(pools, warmup_seed)
    n0 = len(cal_windows)

    trackers = {k: BettingQuantileTracker(alpha_win, delta) for k in range(1, H + 1)}
    for k in range(1, H + 1):
        trackers[k].warmup(pools_shuffled[k])

    events_by_k = {k: [] for k in range(1, H + 1)}
    for t_glob, w in enumerate(stream):
        mu_abs, Sigma = predict_window_fn(model, w)
        truth = w["pred_abs"][:, w["primary_idx"], :]
        for k in range(1, H + 1):
            r = mahalanobis_score_fn(truth[k - 1], mu_abs[k - 1], Sigma[k - 1])
            events_by_k[k].append((t_glob + k, r, Sigma[k - 1]))

    records = []
    for k in range(1, H + 1):
        events_by_k[k].sort(key=lambda e: e[0])
        tracker = trackers[k]
        for t_mat, r, Sigma_k in events_by_k[k]:
            q_bet = tracker.update(r)
            records.append({
                "k": k, "t": t_mat, "r": r,
                "q_bet": q_bet, "cov_bet": bool(r <= q_bet),
                "area_bet": ellipse_area_fn(Sigma_k, q_bet),
            })
    return records, n0
