"""
Verifica sintetica v2 (rev. 2026-11-03) della teoria CMD RIFORMULATA
(method_section.tex: Def. CMD via r*_alpha e gap eta_alpha, Teoremi 1-2,
Corollario 1).

Perche' v2: lo scenario B di verify.py, R_s = (U_s + K R_{s-1} mod 1) mod 1
con U_s uniforme indipendente, e' i.i.d. Uniform(0,1) ESATTO per ogni K
(U + cost mod 1 e' uniforme e indipendente da cost), quindi non testava
nessuna dipendenza. La vecchia Def. CMD (legge condizionata intera costante)
equivale a i.i.d. per induzione.

Scenari (score in [0,1], r* e eta noti in forma chiusa):
  A     i.i.d. Uniform                                   r* = 1-alpha, eta = 0
  Bold  "caotico" del paper (K=997): e' i.i.d.            r* = 1-alpha, eta = 0
  B2    CMD con FORTE dipendenza: X_s=1{R_s<=r*} i.i.d. Bernoulli(1-alpha),
        magnitudo V_s = Phi(G_s), G AR(1) rho=0.95;
        R = r* V se X=1, r* + (1-r*) V se X=0             eta = 0
  D     gap noto: regime S Markov (persistenza 0.98), X_s ~ Bern(1-alpha-eta S_{s-1}),
        magnitudo i.i.d.                                  eta in {0.02, 0.05}

Per ogni replica si misura:
  viol_KL / viol_BET : 1{exists t: q_hat_t < r*}           (Teoremi 1-2: <= delta)
  cc_fail_*          : 1{exists t: P(R_{t+1} > q_hat_t | G_t) > alpha + eta}
                       con la probabilita' condizionata calcolata ESATTAMENTE
                       dal generatore                       (Corollario 1: <= delta)
  mean_cmc_*         : media su t di P(R_{t+1} > q_hat_t | G_t)
  q_final_*          : q_hat_T
  acf1               : autocorrelazione lag-1 di R (mostra la dipendenza)
"""
import math
import json
import os
import sys
import time
import numpy as np
from scipy.stats import norm

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from verify import find_k_star  # noqa: E402  (stessa QUANTILE_TUPAC della v1)

ALPHA, DELTA = 0.10, 0.10
P = 1 - ALPHA
RSTAR = 0.5           # soglia r* fissata dal generatore (per A/Bold r* = 1-alpha)
T = 1000
N_REPS = 500
SEED = 20261103
EPS = 1e-3
LAM_BOUND = 1 / (1 - ALPHA) - EPS


# ---------------------------------------------------------------- generatori
# Ogni generatore ritorna (R, cond_miscov) con cond_miscov(t, q) =
# P(R_{t+1} > q | G_t) per t = 0..T-1 (t=0: prima osservazione, legge marginale).

def gen_iid(rng):
    R = rng.random(T)
    return R, (lambda t, q: 1.0 - min(max(q, 0.0), 1.0)), 1 - ALPHA, 0.0


def gen_chaotic(rng, K=997):
    R = np.empty(T)
    eta = 0.0
    for t in range(T):
        R[t] = (rng.random() + eta) % 1.0
        eta = (K * R[t]) % 1.0
    # condizionata a qualunque passato: Uniform(0,1)
    return R, (lambda t, q: 1.0 - min(max(q, 0.0), 1.0)), 1 - ALPHA, 0.0


def _split_score(X, V, rstar):
    return np.where(X == 1, rstar * V, rstar + (1 - rstar) * V)


def gen_b2(rng, rho=0.95):
    X = (rng.random(T) < P).astype(int)
    G = np.empty(T)
    g = rng.normal()
    for t in range(T):
        g = rho * g + math.sqrt(1 - rho ** 2) * rng.normal() if t else g
        G[t] = g
    V = norm.cdf(G)
    R = _split_score(X, V, RSTAR)
    sd = math.sqrt(1 - rho ** 2)

    def cmc(t, q):
        # legge di V_{t} dato G_{t-1}: Phi(N(rho G_{t-1}, sd^2)); per t=0 marginale
        def p_v_le(v):
            if v <= 0:
                return 0.0
            if v >= 1:
                return 1.0
            z = norm.ppf(v)
            return float(norm.cdf((z - rho * G[t - 1]) / sd)) if t else float(norm.cdf(z))
        if q >= RSTAR:
            return (1 - P) * (1 - p_v_le((q - RSTAR) / (1 - RSTAR)))
        return 1 - P * p_v_le(q / RSTAR)
    return R, cmc, RSTAR, 0.0


def gen_d(rng, eta, stay=0.98):
    S = np.empty(T, dtype=int)
    s = int(rng.random() < 0.5)
    for t in range(T):
        S[t] = s
        if rng.random() > stay:
            s = 1 - s
    pcov = np.empty(T)
    pcov[0] = P - eta * 0.5          # t=0: S_{-1} ~ Bernoulli(1/2)
    pcov[1:] = P - eta * S[:-1]
    X = (rng.random(T) < pcov).astype(int)
    V = rng.random(T)
    R = _split_score(X, V, RSTAR)

    def cmc(t, q):
        pc = pcov[t]
        if q >= RSTAR:
            return (1 - pc) * (1 - min((q - RSTAR) / (1 - RSTAR), 1.0))
        return 1 - pc * max(q / RSTAR, 0.0)
    return R, cmc, RSTAR, eta


# ---------------------------------------------------------------- stimatori
K_STAR = [None] + [find_k_star(t, ALPHA, DELTA) for t in range(1, T + 1)]


def run_kl(R):
    import bisect
    srt, qs = [], np.empty(T)
    for t in range(1, T + 1):
        bisect.insort(srt, float(R[t - 1]))
        ks = K_STAR[t]
        qs[t - 1] = math.inf if ks is None else srt[ks - 1]
    return qs


def run_bet(R):
    srtR = np.empty(0)
    w = np.empty(0)
    C = 0.0
    y_sum, y_n = 1.0, 2.0
    q_prev = math.inf
    qs = np.empty(T)
    log_target = math.log(1 / DELTA)
    for t in range(T):
        lam = min(max((y_sum / y_n - P) / (ALPHA * P), 0.0), LAM_BOUND)  # predicibile
        r = float(R[t])
        y_sum += 1.0 if r <= q_prev else 0.0
        y_n += 1.0
        wt = math.log(1 + lam * ALPHA) - math.log(1 - lam * P)
        C += math.log(1 - lam * P)
        i = int(np.searchsorted(srtR, r))
        srtR = np.insert(srtR, i, r)
        w = np.insert(w, i, wt)
        cum = np.cumsum(w)
        pos = int(np.searchsorted(cum, log_target - C, side="left"))
        q_prev = float(srtR[pos]) if pos < len(cum) else math.inf
        qs[t] = q_prev
    return qs


def acf1(R):
    x = R - R.mean()
    return float((x[1:] * x[:-1]).sum() / (x * x).sum())


def evaluate(qs, cmc, rstar, eta):
    viol = bool(np.any(qs < rstar - 1e-12))
    # q_hat_t (dopo t+1 osservazioni) e' usato per lo score t+1
    c = np.array([cmc(t + 1, qs[t]) for t in range(T - 1)])
    return viol, bool(np.any(c > ALPHA + eta + 1e-9)), float(c.mean()), float(qs[-1])


def run_scenario(name, gen, n_reps=N_REPS, seed=SEED):
    rng = np.random.default_rng(seed)
    acc = {k: [] for k in ["viol_KL", "viol_BET", "cc_fail_KL", "cc_fail_BET",
                           "mean_cmc_KL", "mean_cmc_BET", "q_final_KL", "q_final_BET", "acf1"]}
    t0 = time.time()
    for _ in range(n_reps):
        R, cmc, rstar, eta = gen(rng)
        for tag, qs in (("KL", run_kl(R)), ("BET", run_bet(R))):
            v, f, m, qf = evaluate(qs, cmc, rstar, eta)
            acc[f"viol_{tag}"].append(v)
            acc[f"cc_fail_{tag}"].append(f)
            acc[f"mean_cmc_{tag}"].append(m)
            acc[f"q_final_{tag}"].append(qf)
        acc["acf1"].append(acf1(R))
    out = {"scenario": name, "r_star": rstar, "eta": eta, "n_reps": n_reps, "T": T,
           "seconds": round(time.time() - t0, 1)}
    for k, v in acc.items():
        v = np.asarray(v, dtype=float)
        out[k] = float(v.mean())
        if k.startswith(("viol", "cc_fail")):
            out[k + "_ci95"] = float(1.96 * math.sqrt(v.mean() * (1 - v.mean()) / len(v)))
    print(json.dumps(out), flush=True)
    return out


if __name__ == "__main__":
    res = [
        run_scenario("A_iid", gen_iid),
        run_scenario("Bold_chaotic_K997", gen_chaotic),
        run_scenario("B2_cmd_dependent_rho0.95", gen_b2),
        run_scenario("D_gap_eta0.02", lambda rng: gen_d(rng, 0.02)),
        run_scenario("D_gap_eta0.05", lambda rng: gen_d(rng, 0.05)),
    ]
    with open("results_v2.json", "w") as f:
        json.dump(res, f, indent=2)
