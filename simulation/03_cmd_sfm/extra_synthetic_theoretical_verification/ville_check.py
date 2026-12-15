"""
Esperimento 0 -- verifica diretta della disuguaglianza di Ville
        P( sup_{t<=T} M_t(q) >= 1/delta ) <= delta
per il processo di verosimiglianza M_t(q) costruito nella nota
"Dimostrazione - TUPAC sotto dipendenza a martingala (CMD)" (Sezione 3).

Nota: una prima versione (v0, non inclusa qui) stimava E[M_t(q)] con la
media campionaria e dava risultati fuorvianti (collasso apparente a 0 per t
grande, sia sotto IID sia sotto CMD) -- non e' un errore della teoria, e'
un artefatto noto della stima Monte Carlo di grandezze moltiplicative con
coda pesante: M_t e' una martingala positiva con E[log M_t] < 0 (Jensen),
quindi M_t -> 0 quasi certamente pur restando E[M_t]=1 ESATTAMENTE per ogni
t (la massa e' concentrata su un evento raro e enorme che la media
campionaria, con N finito, quasi non vede mai). Il test corretto e' quello
che la dimostrazione usa davvero: la disuguaglianza di Ville qui sopra, che
e' una PROBABILITA' (ben stimabile con Monte Carlo) e non un valore atteso.
"""
import math
import numpy as np
from verify import gen_cmd_chaotic, gen_ar1_copula

R_THRESH = 0.5
P = 0.5
Q = 0.65
DELTA = 0.10
LOG_THRESH = math.log(1.0 / DELTA)
T = 800
N_REPS = 20000
SEED = 2024


def max_log_M(R, r=R_THRESH, p=P, q=Q):
    X = (R <= r).astype(float)
    log_ratio = X * math.log(q / p) + (1 - X) * math.log((1 - q) / (1 - p))
    return np.cumsum(log_ratio).max()


def check(name, gen_fn, T=T, n_reps=N_REPS, seed=SEED):
    rng = np.random.default_rng(seed)
    exceed = 0
    for i in range(n_reps):
        R = gen_fn(rng, T)
        if max_log_M(R) >= LOG_THRESH:
            exceed += 1
    phat = exceed / n_reps
    se = math.sqrt(phat * (1 - phat) / n_reps)
    print(f"{name:45s}  P_hat(sup M_t>=1/delta) = {phat:.4f}  (+/- {2*se:.4f}, 95% CI)   nominale: <= delta = {DELTA}")


if __name__ == "__main__":
    check("IID (controllo)", lambda rng, T: rng.random(T))
    for K in [1, 97, 997]:
        check(f"CMD-caotica K={K} (CMD vale)", lambda rng, T, K=K: gen_cmd_chaotic(rng, T, K))
    for rho in [0.3, 0.6, 0.9, 0.97]:
        check(f"AR(1)-copula rho={rho} (CMD VIOLATA)", lambda rng, T, rho=rho: gen_ar1_copula(rng, T, rho))
