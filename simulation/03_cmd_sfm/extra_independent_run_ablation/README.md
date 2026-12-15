# Experiment — "independent run" as the stream unit (CMD note, §8)

Tests whether selecting at most one pedestrian per SFM run (guaranteeing
that every stream element comes from an independent physical simulation)
changes the TUPAC guarantee's behaviour compared to the current arm (all
pedestrians from all runs, only the order shuffled — already used in
tupac_sfm_robustness/experiment/dependency_sweep.py, §5).

Reuses the already-trained predictor (results/predictor.pt, no
retraining) and regenerates the D_cal/test pool with the SAME seeds as the
original pipeline (verified: reproduces exactly 1466 trajectories / 1500
events at k_dep=0, identical to the SFM report §5). To keep 300 Monte
Carlo replicates per arm affordable, per-window scores are computed only
once (cached in precompute_cache.pkl, not included here due to size), and
the replicates only resample the order/subset, rerunning the QUANTILE_TUPAC
bookkeeping (a binary search equivalent to the original scan, not a
rewrite of the math).

Result: see block_experiment_results.json and the vault note
"Demonstration — TUPAC under Martingale Dependence (CMD)", §8.
