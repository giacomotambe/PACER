# Experimental verification — Theorem 2.3' (CMD draft)

Code supporting the "7. Experimental verification" section of the note
`Demonstration — TUPAC under Martingale Dependence (CMD).md`.

- `verify.py` — implements QUANTILE_TUPAC (Theorem 2.3, t0=0) on synthetic
  univariate streams and estimates, over independent replicates of the
  whole process, P(min_t F_R(q_hat_t) >= 1-alpha), compared against the
  nominal 1-delta. Scenarios: IID (control), chaotic-CMD (CMD holds,
  very strong serial dependence), AR(1)-copula (CMD violated, various rho).
- `ville_check.py` — direct verification of Ville's inequality
  P(sup_t M_t(q) >= 1/delta) <= delta on the likelihood-martingale process
  used in the proof (Section 3 of the note), same scenarios.
- `results.json`, `results_ville.txt` — output of the two runs (fixed
  seeds, reproducible: `python3 verify.py`, `python3 ville_check.py`).

Reproducibility: no external dependency besides numpy (`pip install numpy`).
