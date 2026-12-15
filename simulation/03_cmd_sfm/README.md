# CMD verification on SFM

Empirical verification of the (CMD) condition — the weaker, martingale-
based replacement for the i.i.d. assumption behind the TUPAC guarantee —
on the SFM simulator: experiment/verify_cmd.py (individual pedestrians)
and experiment/verify_cmd_groups.py (cohesive groups), each with its
plot_*.py. Two extra sub-folders, kept for completeness:

- extra_independent_run_ablation/ — tests whether picking at most one
  pedestrian per independent SFM run changes the TUPAC behaviour observed
  at maximum dependence (k_dep=0).
- extra_synthetic_theoretical_verification/ — verifies QUANTILE_TUPAC and
  Ville's inequality directly on synthetic streams (IID / chaotic-CMD /
  AR(1)-copula), the theoretical scaffolding behind the CMD proof,
  independent of any pedestrian dataset.
