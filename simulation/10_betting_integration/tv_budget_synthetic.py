"""
Verifica numerica del Lemma di robustezza (§13.9): se (CMD) e' violata con
"taglia" TV_s = |p_s-(1-alpha)| ad ogni passo (p_s = P(Y_s=1|F_{s-1}), stimato
via regressione sulle feature F_{s-1}-misurabili gia' usate nel test A di
§10/§11), allora Ville degrada di un fattore prod(1+lambda_s*TV_s) <=
exp(sum lambda_s*TV_s). Qui si confronta, sugli stessi 10 scenari sintetici
di §7/§13.4 (con violazione di (CMD) di severita' nota e crescente), il
budget cumulato stimato B = sum_s lambda_s*TV_s_hat contro log(1/delta), e si
verifica che scenari con B piccolo abbiano frazione di violazione diretta di
Ville (K_t(r*)>=1/delta) vicina a zero, mentre scenari con B grande (le
violazioni piu' severe di (CMD)) mostrino frazioni di violazione piu' alte -
cioe' che B sia un proxy predittivo credibile della degradazione reale, non
solo un numero a caso.
"""
import math
import bisect
import json
import time
import numpy as np

ALPHA = 0.10
DELTA = 0.10
T = 800
N_REPS = 400
SEED = 12345
R_STAR = 1 - ALPHA
LOG_TARGET = math.log(1.0 / DELTA)


def gen_iid(rng, T):
    return rng.random(T)


def gen_cmd_chaotic(rng, T, K):
    out = np.empty(T)
    eta = 0.0
    for t in range(T):
        u = rng.random()
        r = (u + eta) % 1.0
        out[t] = r
        eta = (K * r) % 1.0
    return out


def gen_ar1_copula(rng, T, rho):
    out = np.empty(T)
    g = rng.normal()
    out[0] = 0.5 * (1 + math.erf(g / math.sqrt(2)))
    for t in range(1, T):
        eps = rng.normal()
        g = rho * g + math.sqrt(1 - rho ** 2) * eps
        out[t] = 0.5 * (1 + math.erf(g / math.sqrt(2)))
    return out


def run_one_betting_tv(R, alpha, delta, r_star=R_STAR):
    T = len(R)
    sorted_R, weights = [], []
    C = 0.0
    Y_sum, Y_n = 1.0, 2.0
    q_prev = math.inf
    logK_target = math.log(1.0 / delta)
    lam_bound = 1.0 / (1 - alpha) - 1e-9
    logK_rstar = 0.0
    ville_exceed = False
    lam_hist = np.empty(T)
    Y_hist = np.empty(T)

    for t in range(1, T + 1):
        m_hat = Y_sum / Y_n
        lam = (m_hat - (1 - alpha)) / (alpha * (1 - alpha))
        lam = 0.0 if lam < 0.0 else (lam_bound if lam > lam_bound else lam)
        lam_hist[t - 1] = lam

        Rt = float(R[t - 1])
        Yt = 1.0 if Rt <= q_prev else 0.0
        Y_hist[t - 1] = Yt
        Y_sum += Yt
        Y_n += 1.0

        Xt_star = 1.0 if Rt <= r_star else 0.0
        logK_rstar += math.log(1 + lam * (Xt_star - (1 - alpha)))
        if logK_rstar >= logK_target:
            ville_exceed = True

        w = math.log(1 + lam * alpha) - math.log(1 - lam * (1 - alpha))
        C += math.log(1 - lam * (1 - alpha))
        idx = bisect.bisect_left(sorted_R, Rt)
        sorted_R.insert(idx, Rt)
        weights.insert(idx, w)
        thresh = logK_target - C
        if not weights or thresh > sum(weights):
            q_t = math.inf
        else:
            cum = np.cumsum(weights)
            pos = int(np.searchsorted(cum, thresh, side="left"))
            q_t = sorted_R[pos] if pos < len(cum) else math.inf
        q_prev = q_t

    return ville_exceed, lam_hist, Y_hist, R


def tv_budget(R, lam_hist, Y_hist, alpha, lag=3, win=5, n_folds=5, rng=None):
    """Stima p_s = P(Y_s=1|F_{s-1}) via regressione OLS su feature F_{s-1}-
    misurabili, con CROSS-FITTING a n_folds (i coefficienti usati per predire
    p_hat_s non sono mai stimati usando Y_s stesso) - necessario perche' la
    versione in-sample (stessi dati per fit e predict) e' SISTEMATICAMENTE
    distorta verso l'alto anche sotto IID puro (verificato empiricamente: dava
    budget medio ~25 contro un vero ~0 su A-IID) - il classico overfitting di
    una regressione R^2-like priva di validazione fuori campione, lo stesso
    motivo per cui il test A usa una null di permutazione invece del solo R^2
    grezzo."""
    T = len(R)
    start = max(lag, win)
    idx_all = np.arange(start, T)
    X = np.stack([np.ones(len(idx_all)), R[idx_all - 1], R[idx_all - 2], R[idx_all - 3],
                  np.array([np.mean(R[s - win:s]) for s in idx_all]),
                  np.array([np.std(R[s - win:s]) for s in idx_all])], axis=1)
    y = Y_hist[idx_all]

    rng = rng or np.random.default_rng(0)
    folds = rng.integers(0, n_folds, size=len(idx_all))
    p_hat = np.empty(len(idx_all))
    for f in range(n_folds):
        train = folds != f
        test = folds == f
        if train.sum() < X.shape[1] + 1 or test.sum() == 0:
            p_hat[test] = 1 - alpha
            continue
        beta, *_ = np.linalg.lstsq(X[train], y[train], rcond=None)
        p_hat[test] = np.clip(X[test] @ beta, 0.0, 1.0)

    tv_hat = np.abs(p_hat - (1 - alpha))
    budget = float(np.sum(lam_hist[idx_all] * tv_hat))
    return budget


def run_scenario(name, gen_fn, n_reps=N_REPS, T=T, seed=SEED):
    rng = np.random.default_rng(seed)
    budgets = np.empty(n_reps)
    ville_flags = np.empty(n_reps, dtype=bool)
    t0 = time.time()
    for i in range(n_reps):
        R = gen_fn(rng, T)
        ville, lam_hist, Y_hist, R = run_one_betting_tv(R, ALPHA, DELTA)
        budgets[i] = tv_budget(R, lam_hist, Y_hist, ALPHA)
        ville_flags[i] = ville
    dt = time.time() - t0
    return {
        "scenario": name, "n_reps": n_reps, "seconds": dt,
        "mean_budget": float(np.mean(budgets)),
        "median_budget": float(np.median(budgets)),
        "p95_budget": float(np.percentile(budgets, 95)),
        "frac_budget_gt_log_target": float(np.mean(budgets > LOG_TARGET)),
        "ville_exceed_frac": float(np.mean(ville_flags)),
        "log_target": LOG_TARGET,
    }


if __name__ == "__main__":
    scenarios = [("A-IID", gen_iid)]
    for K in [1, 10, 97, 997]:
        scenarios.append((f"B-CMD-chaotic-K{K}", lambda rng, T, K=K: gen_cmd_chaotic(rng, T, K)))
    for rho in [0.0, 0.3, 0.6, 0.9, 0.97]:
        scenarios.append((f"C-AR1-rho{rho}", lambda rng, T, rho=rho: gen_ar1_copula(rng, T, rho)))

    results = []
    print(f"log(1/delta) = {LOG_TARGET:.4f}\n")
    print(f"{'scenario':<22}{'budget medio':>14}{'p95 budget':>12}{'frac B>logT':>14}{'frac Ville viola':>18}")
    for name, fn in scenarios:
        r = run_scenario(name, fn)
        results.append(r)
        print(f"{name:<22}{r['mean_budget']:>14.3f}{r['p95_budget']:>12.3f}"
              f"{r['frac_budget_gt_log_target']:>14.3f}{r['ville_exceed_frac']:>18.4f}"
              f"   ({r['seconds']:.1f}s)")
    json.dump(results, open("tv_budget_synthetic_results.json", "w"), indent=2)
