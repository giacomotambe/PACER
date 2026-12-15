"""
Verifica sperimentale della variante "betting" di QUANTILE_TUPAC — Sezione 13
della nota "Dimostrazione - TUPAC sotto dipendenza a martingala (CMD)".

Confronta, sugli stessi tre scenari sintetici gia' usati in Sezione 7
(A-IID, B-CMD caotica, C-AR(1) copula), la costruzione originale basata su
KL/Chernoff (funzione run_one_kl, identica a verify.py) contro la nuova
costruzione a "scommessa" (run_one_betting), a parita' di flusso R_1..R_T
(stesso seed, confronto appaiato) - sia in termini di copertura (validita')
sia di dimensione della soglia q_hat_T (efficienza / "area").

Costruzione betting (si veda la nota, Sezione 13, per la dimostrazione):
  Y_s      := 1{R_s <= q_hat_{s-1}^bet}                       (feedback di copertura realizzata)
  m_hat_t  := (1 + sum_{s<=t} Y_s) / (2 + t)                   (media Laplace-smoothed, predicibile)
  lambda_{t+1} := clip( (m_hat_t - (1-alpha)) / (alpha(1-alpha)), 0, 1/(1-alpha) )
  K_t(r)   := prod_{s=1}^t ( 1 + lambda_s (X_s(r) - (1-alpha)) ),   X_s(r)=1{R_s<=r}
  q_hat_t^bet := inf{ r : K_t(r) >= 1/delta }

Nota implementativa: siccome lambda_t NON dipende da r, log K_t(r) si scompone
come C_t + sum_{s: R_s<=r} w_s con C_t = sum_s log(1-lambda_s(1-alpha)) (costante,
indipendente da r) e w_s = log(1+lambda_s*alpha) - log(1-lambda_s(1-alpha)) >= 0
- quindi q_hat_t^bet si trova con una semplice somma cumulativa pesata sui
punteggi ordinati (stessa complessita' della versione KL).

Tutti e tre gli scenari hanno marginale R~Uniform(0,1) per costruzione (si veda
verify.py), quindi F_R(r)=r e il vero quantile r*=1-alpha e' identico per tutti.
"""
import math
import bisect
import json
import time
import numpy as np

ALPHA = 0.10
DELTA = 0.10
T = 800
N_REPS = 3000
SEED = 12345
R_STAR = 1 - ALPHA


# ---------------------------------------------------------------- generatori
# (identici a verify.py, ripetuti qui per autosufficienza dello script)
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


# ------------------------------------------------------- baseline KL/Chernoff
def psi(x, p):
    t1 = 0.0 if p <= 0 else p * math.log(p / x)
    t2 = 0.0 if p >= 1 else (1 - p) * math.log((1 - p) / (1 - x))
    return t1 + t2


def h_budget(t):
    return 1.0 / (t * (t + 1))


def u_t(t, delta):
    return (math.log(1.0 / delta) - math.log(h_budget(t))) / (t + 1)


def find_k_star(t, alpha, delta):
    x = 1 - alpha
    ut = u_t(t, delta)
    k_min = math.ceil(x * (t + 1) - 1e-12)
    if k_min < 1:
        k_min = 1
    if k_min > t:
        return None
    p_hi = t / (t + 1)
    if psi(x, p_hi) < ut:
        return None
    lo, hi = k_min, t
    while lo < hi:
        mid = (lo + hi) // 2
        p_mid = mid / (t + 1)
        if psi(x, p_mid) >= ut:
            hi = mid
        else:
            lo = mid + 1
    return lo


def run_one_kl(R, alpha, delta):
    T = len(R)
    sorted_R = []
    min_cov = 1.0
    q_final = math.inf
    for t in range(1, T + 1):
        bisect.insort(sorted_R, float(R[t - 1]))
        k_star = find_k_star(t, alpha, delta)
        q_t = math.inf if k_star is None else sorted_R[k_star - 1]
        cov = 1.0 if k_star is None else q_t  # F_R(r)=r per Unif(0,1)
        if cov < min_cov:
            min_cov = cov
        q_final = q_t
    return min_cov, q_final


# --------------------------------------------------------------- variante BET
LAM_MAX = 1.0 / (1 - ALPHA) - 1e-9


def run_one_betting(R, alpha, delta, r_star=R_STAR):
    T = len(R)
    sorted_R = []
    weights = []
    C = 0.0
    Y_sum = 1.0   # Laplace smoothing: a=1
    Y_n = 2.0     # a+b=2
    q_prev = math.inf
    min_cov = 1.0
    ville_exceed = False
    logK_target = math.log(1.0 / delta)
    lam_bound = 1.0 / (1 - alpha) - 1e-9
    logK_rstar = 0.0
    q_final = math.inf

    for t in range(1, T + 1):
        m_hat = Y_sum / Y_n
        lam = (m_hat - (1 - alpha)) / (alpha * (1 - alpha))
        if lam < 0.0:
            lam = 0.0
        elif lam > lam_bound:
            lam = lam_bound

        Rt = float(R[t - 1])

        # feedback Y_t (usa q_prev = q_hat_{t-1}, quindi F_{t-1}-misurabile)
        Yt = 1.0 if Rt <= q_prev else 0.0
        Y_sum += Yt
        Y_n += 1.0

        # diagnostica diretta: K_t(r_star)
        Xt_star = 1.0 if Rt <= r_star else 0.0
        logK_rstar += math.log(1 + lam * (Xt_star - (1 - alpha)))
        if logK_rstar >= logK_target:
            ville_exceed = True

        # aggiorna la struttura ordinata (R, peso) e la costante C
        w = math.log(1 + lam * alpha) - math.log(1 - lam * (1 - alpha))
        C += math.log(1 - lam * (1 - alpha))
        idx = bisect.bisect_left(sorted_R, Rt)
        sorted_R.insert(idx, Rt)
        weights.insert(idx, w)

        thresh = logK_target - C
        if len(weights) == 0 or thresh > sum(weights):
            q_t = math.inf
        else:
            cum = np.cumsum(weights)
            pos = int(np.searchsorted(cum, thresh, side="left"))
            q_t = sorted_R[pos] if pos < len(cum) else math.inf

        q_prev = q_t
        cov = 1.0 if q_t > 1.0 else q_t
        if cov < min_cov:
            min_cov = cov
        q_final = q_t

    return min_cov, q_final, ville_exceed


# ------------------------------------------------------------- una scenario
def run_scenario(name, gen_fn, n_reps=N_REPS, T=T, seed=SEED):
    rng = np.random.default_rng(seed)
    mins_kl = np.empty(n_reps)
    qf_kl = np.empty(n_reps)
    mins_bet = np.empty(n_reps)
    qf_bet = np.empty(n_reps)
    ville_flags = np.empty(n_reps, dtype=bool)
    t0 = time.time()
    for i in range(n_reps):
        R = gen_fn(rng, T)
        mc_kl, qfk = run_one_kl(R, ALPHA, DELTA)
        mc_bet, qfb, ville = run_one_betting(R, ALPHA, DELTA)
        mins_kl[i] = mc_kl
        qf_kl[i] = qfk
        mins_bet[i] = mc_bet
        qf_bet[i] = qfb
        ville_flags[i] = ville
    dt = time.time() - t0

    def summarize(mins, qf):
        finite = np.isfinite(qf)
        return {
            "P_hat_min_cov_ge_1_minus_alpha": float(np.mean(mins >= 1 - ALPHA)),
            "mean_min_cov": float(np.mean(mins)),
            "p05_min_cov": float(np.percentile(mins, 5)),
            "frac_finite_qT": float(np.mean(finite)),
            "mean_qT_finite": float(np.mean(qf[finite])) if finite.any() else None,
            "median_qT_finite": float(np.median(qf[finite])) if finite.any() else None,
        }

    return {
        "scenario": name,
        "n_reps": n_reps,
        "T": T,
        "seconds": dt,
        "kl": summarize(mins_kl, qf_kl),
        "betting": summarize(mins_bet, qf_bet),
        "ville_direct_exceed_frac_betting": float(np.mean(ville_flags)),
    }


if __name__ == "__main__":
    results = []
    results.append(run_scenario("A_iid", lambda rng, T: gen_iid(rng, T)))
    for K in [1, 10, 97, 997]:
        results.append(run_scenario(f"B_cmd_chaotic_K{K}", lambda rng, T, K=K: gen_cmd_chaotic(rng, T, K)))
    for rho in [0.0, 0.3, 0.6, 0.9, 0.97]:
        results.append(run_scenario(f"C_ar1_copula_rho{rho}", lambda rng, T, rho=rho: gen_ar1_copula(rng, T, rho)))

    print(json.dumps(results, indent=2))
    with open("results_betting.json", "w") as f:
        json.dump(results, f, indent=2)
