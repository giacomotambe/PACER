"""
Versione con NULL DI PERMUTAZIONE del budget di violazione (CMD), §13.9.1:
il tentativo ingenuo (tv_budget_synthetic.py) ha mostrato che lo stimatore
di TV_t, anche cross-fittato, ha un budget atteso >0 per puro rumore di
stima (Jensen su |.|), indistinguibile tra IID e le violazioni piu' severe.

Qui si confronta, PER OGNI replica, il budget B calcolato sullo stream
originale con il budget B0 calcolato sullo STESSO INSIEME di valori R
riordinato uniformemente a caso (permutazione) - una baseline che rispetta
(CMD) per costruzione (un riordino uniforme di un multiset fisso e'
esattamente lo schema "campionamento senza reinserimento da popolazione
fissa", che soddisfa (CMD) rispetto alla popolazione osservata - stessa
giustificazione gia' usata per il warm-up CMD-preservante in §13.7). La
differenza appaiata D = B - B0, mediata su molte repliche, isola l'effetto
della VERA struttura temporale (che il permutare distrugge) dal rumore di
stima (che il permutare NON cambia, essendo la stessa quantita' di dati e
la stessa procedura di stima).
"""
import math
import json
import time
import numpy as np

from tv_budget_synthetic import (gen_iid, gen_cmd_chaotic, gen_ar1_copula,
                                  run_one_betting_tv, tv_budget,
                                  ALPHA, DELTA, T, LOG_TARGET)

N_REPS = 400
SEED = 12345


def run_scenario_paired(name, gen_fn, n_reps=N_REPS, T=T, seed=SEED):
    rng = np.random.default_rng(seed)
    B = np.empty(n_reps)
    B0 = np.empty(n_reps)
    ville_flags = np.empty(n_reps, dtype=bool)
    t0 = time.time()
    for i in range(n_reps):
        R = gen_fn(rng, T)
        ville, lam_hist, Y_hist, R = run_one_betting_tv(R, ALPHA, DELTA)
        B[i] = tv_budget(R, lam_hist, Y_hist, ALPHA)
        ville_flags[i] = ville

        perm = rng.permutation(T)
        R_perm = R[perm]
        _, lam_hist0, Y_hist0, R_perm = run_one_betting_tv(R_perm, ALPHA, DELTA)
        B0[i] = tv_budget(R_perm, lam_hist0, Y_hist0, ALPHA)
    dt = time.time() - t0

    D = B - B0
    n = len(D)
    mean_D = float(np.mean(D))
    se_D = float(np.std(D, ddof=1) / math.sqrt(n))
    z = mean_D / se_D if se_D > 0 else 0.0
    # p-value normale a due code (n=400 repliche, CLT ragionevole)
    from math import erf
    p_two_sided = float(2 * (1 - 0.5 * (1 + erf(abs(z) / math.sqrt(2)))))

    return {
        "scenario": name, "n_reps": n, "seconds": dt,
        "mean_B": float(np.mean(B)), "mean_B0": float(np.mean(B0)),
        "mean_D": mean_D, "se_D": se_D, "z_stat": z, "p_value": p_two_sided,
        "frac_D_gt_0": float(np.mean(D > 0)),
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
    print(f"log(1/delta) = {LOG_TARGET:.4f}, N_REPS={N_REPS}\n")
    print(f"{'scenario':<22}{'mean B':>10}{'mean B0':>10}{'mean D=B-B0':>13}{'z':>8}{'p-value':>10}{'frac Ville':>12}")
    for name, fn in scenarios:
        r = run_scenario_paired(name, fn)
        results.append(r)
        print(f"{name:<22}{r['mean_B']:>10.3f}{r['mean_B0']:>10.3f}{r['mean_D']:>13.3f}"
              f"{r['z_stat']:>8.2f}{r['p_value']:>10.4f}{r['ville_exceed_frac']:>12.4f}"
              f"   ({r['seconds']:.1f}s)")
    json.dump(results, open("tv_budget_permnull_results.json", "w"), indent=2)
