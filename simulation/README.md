# Simulation code of the ANCORA paper

This folder holds the simulation and offline code behind the paper (ANCORA, formerly PACER). The ROS 2 code that runs on the robot is in `../pacer/`.

Only code, scripts and small summaries are included. Datasets, trained weights, episode logs and figures are left out: ATC raw data, SiT, `13_closed_loop_benchmark/results/*.jsonl` and `.npz` (about 33 GB in total).

Main entry points:
- `13_closed_loop_benchmark/`: closed-loop benchmark of the paper.
  - `run_benchmark.py` and `trackers.py`;
  - `results/demo/run_final_paper.sh` for the final runs;
  - `results/demo/analyze_final.py` and `final_summary.txt` for the analysis.
- `06_mpc_hard/mpc/unicycle_nmpc_v2.py`: MPC v2 (CasADi/IPOPT).
- `03_cmd_sfm/extra_synthetic_theoretical_verification/verify_v2.py`: synthetic check of Theorems 1-2 and Corollary 1.
- `04_cmd_atc/estimate_eta_atc.py`: CMD gap on ATC.
- `09_betting/`, `10_betting_integration/`: betting calibrators.
- `14_atc_kl_vs_bet/`: KL vs BET on ATC.
- `15_sit/`: calibration on SiT.
- `11_multiclass/`, `12_multiclass_yolo/`: multi-class extension, a separate line of work.

**Running the scripts.** Run each script with `python <script>` from any folder. `percorsi.py` says where the shared libraries (`00_common/`), the configurations, the trained models and the data are. The `.sh` scripts use `python` from the active virtualenv, or the one in the `PY` variable, and must be started from `13_closed_loop_benchmark/`.

Order, where one script needs the output of another:
- `01_tupac_sfm/experiment/`: `dependency_sweep.py`, `density_sweep.py`, `scenario_comparison.py` and `dependency_sweep_scenario.py open_field` train the predictors used by the other scripts in `01`, `03`, `05`, `06`, `07` and `08`.
- `03_cmd_sfm/extra_independent_run_ablation/block_experiment.py` writes the cache read by the SFM scripts in `10_betting_integration/`.
- `06_mpc_hard` before the figures of `07_mpc_soft`.
- `13_closed_loop_benchmark`: `prepare.py`, then `prepare_groups.py`, then `run_benchmark.py`.

Not runnable from this repository: scripts that read the raw ATC days (`atc_*.txt`), and the map-aware ones, which also need `compute_geo_scores.py`, `area_real.py` and `hybrid_area_real.py`.

---

# PACER / TUPAC — Safe Motion Planning Around Pedestrians with Conformal Coverage Guarantees

This repository contains the code used to produce the experimental results
of the PACER project, which develops **TUPAC** (Time-Uniform Prediction
under Adaptive Coverage): a conformal safety constraint for robotic motion
planning around pedestrians, integrated into an MPC controller. The goal
is to guarantee statistical coverage (1−δ) of future pedestrian
trajectories even when the classical i.i.d. assumption does not hold in
practice.

**In summary:** the TUPAC guarantee holds in every test on real and
simulated pedestrian data (coverage always ≥ 96%), while the classical
static conformal constraint collapses under heterogeneity and structured
dependence (down to 63% effective coverage). The price TUPAC pays is an
uncertainty area 1.4–10.8× wider than the static baseline, depending on
the scenario.

## Repository layout

Each numbered folder is a self-contained mini-project: it includes copies
of the shared modules (SFM engine, predictor, calibration, …) that its
scripts need, so nothing has to be assembled across folders to run an
experiment. `00_common/` is the source of truth for those shared modules.

| Folder | Content |
|---|---|
| `00_common/` | Shared library: SFM engine, Social-STGCNN predictor, TUPAC calibration, coverage/metrics, ellipse drawing. No experiments here, library only. |
| `01_tupac_sfm/` | TUPAC robustness experiments (density, dependence, groups, scenarios, stride) on the SFM simulator. |
| `02_tupac_atc/` | TUPAC experiments on the real ATC dataset (short missions, stride sweep). |
| `03_cmd_sfm/` | Empirical verification of the (CMD) dependence condition on SFM, plus synthetic/theoretical support and an independent-run ablation. |
| `04_cmd_atc/` | Empirical verification of (CMD) on the real ATC dataset. |
| `05_windowing/` | Observation/prediction window construction (8/12 steps) and the stride/overlap experiment. |
| `06_mpc_hard/` | Unicycle NMPC with the TUPAC ellipse as a **hard** inequality constraint. |
| `07_mpc_soft/` | Unicycle NMPC with a **soft**, constant-area Gaussian pedestrian cost (no inequality constraints). |
| `08_batch_comparison/` | Runs both controllers over many independent pedestrian scenes (same A→B, same TUPAC calibration) for a paired hard-vs-soft comparison. |

Each folder has its own README with more detail. Data files (raw
trajectory datasets, trained predictor weights, `.npz` result logs,
figures) are not included — only the code that produced them.

## Project threads and key results

### 1. Proof and verification of the CMD condition (`03_cmd_sfm/`, `04_cmd_atc/`)
TUPAC's coverage guarantee is normally proven under an i.i.d. assumption.
This thread proves a weaker, sufficient condition — **CMD** (Conditionally
Marginally Distributed) — via Ville's inequality on a likelihood
martingale, and empirically verifies it on synthetic and real data.

- End-to-end guarantee check (3000 replicates, α = δ = 0.1, T = 800):
  the minimum-coverage target (≥ 90%) is met in 100% of IID/CMD cases,
  99.8% under mild AR(1) dependence (ρ = 0.6), but only 85.0% at ρ = 0.9
  and 49.1% at ρ = 0.97 — where CMD is actually violated by construction.
- On real pedestrian data, CMD was **never rejected**: SFM (R² ≤ 0.0159,
  all p ≥ 0.14), real ATC over 10 days / 5281 windows / 798 trajectories
  (R² ≤ 0.0096, Ville test 7.62% < nominal 10%), and cohesive groups.
- Statistical redundancy between pedestrians from the same physical run
  has a real but small efficiency cost: mean coverage is essentially
  unchanged (0.99235 vs 0.99244) but median area shrinks 2.74%
  (p = 8.5·10⁻¹⁵) once redundancy is removed.

### 2. TUPAC robustness on the SFM simulator (`01_tupac_sfm/`)
A fully simulated pipeline (Social Force Model, used both to generate
pedestrians and as the predictor) stress-tests the TUPAC guarantee under
increasing dependence, density, and group formation, always against a
classical static split-conformal baseline.

- Dependence sweep (corridor): TUPAC loses only 0.47 coverage points as
  dependence increases (k_dep 6→0), the static constraint loses 4.28
  points (99.60%→94.36%). TUPAC's area stays ~10.8× wider than static even
  at minimum dependence, due to the bimodal tail of the SFM score.
- Increasing density and cohesive groups (6→180 pedestrians): only
  *structured* dependence (head-on collisions, group cohesion) causes a
  real collapse — and only for the static constraint, down to 63.03%
  coverage at n=180 in the head-on scenario, while TUPAC stays at 94.18%.
  A separate pure-dependence test (block bootstrap, autocorrelation up to
  0.995) shows coverage never degrades below 97.5%: the collapse observed
  elsewhere is driven by a shift in marginal difficulty, not dependence
  itself.
- Predictor accuracy: ADE = 0.124 m, FDE = 0.429 m. TUPAC/static area
  ratio: 4.71× in the corridor, 1.98× in the open field.

### 3. TUPAC-MPC prototype on real ATC data (`02_tupac_atc/`)
The full pipeline (Social-STGCNN + online calibration) on real data:
ETH/UCY plus 3 ATC days, 56,343 total trajectories across 11 sites,
stratified 33/33/33 split.

- Accuracy: ADE = 0.649 m, FDE = 1.203 m. Median uncertainty area: TUPAC
  23.5 m² vs static 16.5 m² (~1.4×, smaller than the ~2.4× ratio seen on
  ETH/UCY alone).
- On a heterogeneous stream that crosses ETH/UCY and ATC scenes, the
  static constraint collapses and never recovers, while TUPAC absorbs the
  heterogeneity and stays close to its implicit target (~99.17%). This is
  the project's most direct evidence for the TUPAC thesis.
- A sampling-stride sweep on ATC (autocorrelation from 0.881 down to
  −0.066) leaves both coverage and area essentially flat.

### 4. Short-mission calibration (rejected idea) (`02_tupac_atc/`)
Tested whether online calibration stays valid when the stream is split
into short, independent missions (T from 32 minutes down to 1 minute)
across all 10 ATC days.

- TUPAC/TUC coverage is exactly 100% in every block at every duration —
  but the constraint area is **infinite**: the time-uniform quantile never
  becomes finite at the available ~200 events per block (the empirical
  finiteness threshold is 2000–3000 events). The static constraint stays
  finite but its 5th-percentile coverage drops from 96.2% to 93.3%.
- **Conclusion: rejected.** The theory is correct (never a violation) but
  useless at this data scale — it produces infinite regions instead of
  wide ones. Calibration must be built once, offline, on a large history,
  not rebuilt per mission.

### 5. Unicycle MPC with a hard constraint (`06_mpc_hard/`)
The TUPAC confidence ellipse enters a unicycle NMPC (SLSQP) as a hard
inequality constraint for an A→B mission among SFM pedestrians, with the
TUPAC quantile calibrated online (including a separate-thread version
decoupling the ~7.7 ms/cycle calibration update from the 400 ms control
budget).

- Base mission (seed 777): 44 cycles, 17.6 s, actual minimum
  robot-pedestrian distance 0.29 m. Outcome breakdown: 90.9% optimal
  cycles, 4.5% safety stops, 4.5% genuine infeasibility (never silently
  violated).
- Separate-thread version: statistically identical outcome (90.9% / 4.5%
  / 4.5%, minimum distance 0.285 m), 1691 calibration events processed
  with no losses, control cycle averaging 75.6 ms (max 163 ms) on the
  400 ms budget.
- Stated limitations: point-mass robot, pedestrians blind to the robot,
  single mission/seed.

### 6. Soft, constant-area Gaussian pedestrian cost (`07_mpc_soft/`)
An alternative to the hard constraint: each pedestrian enters the MPC cost
as a constant-area 2D Gaussian (fractional exponent γ = 1.3, merging
multiple peaks into a single ridge along the predicted trajectory) instead
of an inequality constraint — always solvable, no notion of infeasibility.

- Area-under-curve check: max relative error 0.0003% across 8 test cases.
- In a crowded scene, the hard constraint is infeasible in 12/12 cycles;
  the soft cost stays valid in 12/12 cycles.
- A local-optimizer bug (the controller could converge to a moving
  trajectory without ever considering that stopping might be better) was
  found and fixed: minimum robot-pedestrian distance rises from 0.38 m to
  1.22 m at the same λ = 1500.
- Trade-off by λ (same A→B mission, seed 777):

  | Configuration | Cycles | Time [s] | Min. distance [m] |
  |---|---|---|---|
  | Rigid constraint (baseline) | 44 | 17.6 | 0.29 |
  | Soft, λ = 1500 (post-fix) | 50 | 20.0 | 1.22 |
  | Soft, λ = 5000 | 74 | 29.6 | 2.36 |
  | Soft, λ = 20000 | 88 | 35.2 | 3.03 |

- **Conclusion:** the soft formulation is always solvable and produces
  smoother trajectories, but gives up the formal (1−α) coverage
  guarantee — it does not replace the hard constraint where a provable
  guarantee is required, but is a useful alternative when feasibility is
  the priority.

### 7. Batch comparison over 40 independent scenes (`08_batch_comparison/`)
Both controllers, run on 40 independent A→B missions (same start/goal,
same TUPAC calibration built once and reused, only the pedestrian-generation
seed varies) — a paired comparison, not just an aggregate one.

| Controller | Runs | Goal reached | Mean min. dist. [m] | Median min. dist. [m] | p05 min. dist. [m] | Mean mission time [s] |
|---|---|---|---|---|---|---|
| Hard (rigid constraint) | 40 | 40/40 | 0.627 | 0.576 | 0.150 | 15.0 |
| Soft (Gaussian cost) | 40 | 40/40 | 0.799 | 0.611 | 0.198 | 19.1 |

- **Conclusion:** over this batch the soft controller has a slightly better
  minimum-clearance distance on average and at the 5th percentile, but
  costs ~28% more mission time and does **not** win on every individual
  scene (in the paired comparison it has a smaller minimum distance than
  the hard controller on 18/40 scenes) — "better on average" is not "better
  scene by scene". The hard controller had 1.1% of control cycles
  genuinely infeasible (always applied its explicit stop fallback, never
  silently violated) — the declared cost of its formal guarantee when the
  feasible region collapses. Both controllers reached the goal in all 40
  runs.

## General conclusions

Taken together, the results converge on a consistent message: the TUPAC
coverage guarantee, grounded in the proven CMD condition rather than the
classical i.i.d. assumption, remains valid across every test conducted on
real and simulated pedestrian data (SFM, ETH/UCY, ATC), including
scenarios with strong serial dependence, high density, and cohesive
groups. The classical static split-conformal constraint, by contrast,
degrades markedly under scene heterogeneity or structured dependence,
collapsing to as low as 63% coverage under adverse conditions.

The price TUPAC pays is a wider uncertainty area (from ~1.4× to ~10.8×
depending on the scenario), and its implementation as a hard constraint in
the MPC controller introduces a 4.5% rate of infeasible cycles due to
statistical conservatism — mitigable with the soft-cost formulation, which
however gives up the formal guarantee. An important practical limitation,
revealed by the short-mission calibration attempt, is that the
time-uniform quantile needs thousands of calibration events to stay
finite: calibration must therefore be built once, offline, on a large
history, rather than rebuilt for every mission.
