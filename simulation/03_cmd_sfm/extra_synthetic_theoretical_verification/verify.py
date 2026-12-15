"""
Verifica sperimentale del Teorema 2.3' (bozza CMD) - vault phd, nota
"Dimostrazione - TUPAC sotto dipendenza a martingala (CMD)".

Implementa esattamente QUANTILE_TUPAC (Teorema 2.3 del paper, con t0=0 come
scelta implementativa, coerente con la scelta gia' fatta in
tupac_mpc/calibration/quantile_tupac.py) e lo applica a flussi sintetici
univariati R_1,...,R_T in [0,1] (R = score di nonconformity gia' trasformato
tramite F_R, cosi' che sotto la marginale corretta R ~ Uniform(0,1) e
F_R(q) = q).

Scenari:
  A) IID           - controllo positivo (deve riprodurre la garanzia originale)
  B) CMD "caotica"  - flusso costruito con R_s = (U_s + K*R_{t-1} mod 1) mod 1,
                       U_s fresco indipendente. Soddisfa (CMD) ESATTAMENTE per
                       costruzione qualunque K, ma e' fortemente dipendente in
                       serie per K grande (stress test avversariale sotto CMD).
  C) AR(1) copula   - R_s = Phi(rho*G_{t-1} + sqrt(1-rho^2) eps_t), marginale
                       ancora Uniform(0,1) ma media condizionata NON costante
                       -> viola (CMD) di proposito. Controllo negativo: ci si
                       aspetta degrado della garanzia al crescere di rho.

Per ogni scenario si stima su N repliche indipendenti dell'INTERO processo:
  P_hat( min_{t=1..T} F_R(q_hat_t) >= 1-alpha )
e si confronta con la soglia nominale 1-delta.
"""
import math
import bisect
import json
import numpy as np
import time

ALPHA = 0.10
DELTA = 0.10
T = 800
N_REPS = 3000
SEED = 12345


def psi(x, p):
    """KL(Bernoulli(p) || Bernoulli(x))."""
    t1 = 0.0 if p <= 0 else p * math.log(p / x)
    t2 = 0.0 if p >= 1 else (1 - p) * math.log((1 - p) / (1 - x))
    return t1 + t2


def h(t):
    return 1.0 / (t * (t + 1))


def u_t(t, delta):
    # t0 = 0 (scelta implementativa, vedi tupac_mpc/config.yaml):
    # Sigma_{s=0}^{t0} h(s) = h(0) := 0 (h parte da t=1)
    return (math.log(1.0 / delta) - math.log(h(t))) / (t + 1)


def find_k_star(t, alpha, delta):
    """Indice k* (1-based) del piu' piccolo k che soddisfa entrambe le
    condizioni del Teorema 2.3. Ritorna None se q_hat_t e' infinito
    (t <= t0 effettivo per questa run)."""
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


def run_one(R):
    """R: array di T score in [0,1] gia' generato. Ritorna min_t F_R(q_hat_t)."""
    T = len(R)
    sorted_R = []
    min_cov = 1.0
    for t in range(1, T + 1):
        bisect.insort(sorted_R, float(R[t - 1]))
        k_star = find_k_star(t, ALPHA, DELTA)
        cov = 1.0 if k_star is None else sorted_R[k_star - 1]
        if cov < min_cov:
            min_cov = cov
    return min_cov


def run_scenario(name, gen_fn, n_reps=N_REPS, T=T, seed=SEED):
    rng = np.random.default_rng(seed)
    mins = np.empty(n_reps)
    t0 = time.time()
    for i in range(n_reps):
        R = gen_fn(rng, T)
        mins[i] = run_one(R)
    dt = time.time() - t0
    phat = float(np.mean(mins >= 1 - ALPHA))
    return {
        "scenario": name,
        "n_reps": n_reps,
        "T": T,
        "P_hat_min_cov_ge_1_minus_alpha": phat,
        "nominal_1_minus_delta": 1 - DELTA,
        "mean_min_cov": float(np.mean(mins)),
        "p05_min_cov": float(np.percentile(mins, 5)),
        "seconds": dt,
    }


if __name__ == "__main__":
    results = []
    results.append(run_scenario("A_iid", lambda rng, T: gen_iid(rng, T)))
    for K in [1, 10, 97, 997]:
        results.append(run_scenario(f"B_cmd_chaotic_K{K}",
                                     lambda rng, T, K=K: gen_cmd_chaotic(rng, T, K)))
    for rho in [0.0, 0.3, 0.6, 0.9, 0.97]:
        results.append(run_scenario(f"C_ar1_copula_rho{rho}",
                                     lambda rng, T, rho=rho: gen_ar1_copula(rng, T, rho)))
    print(json.dumps(results, indent=2))
    with open("results.json", "w") as f:
        json.dump(results, f, indent=2)
