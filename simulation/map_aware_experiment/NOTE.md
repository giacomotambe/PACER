# Map-aware TUPAC score: using the known traversability map to shrink regions

**Question that started this:** if the traversability map (free space vs.
obstacles) is known a priori, can the TUPAC/BET-TUPAC prediction regions be
made smaller by using it?

**Short answer:** not with the obvious approach (pure geodesic score), but
yes with a capped version of it — median area down ~15–26% vs. the current
Euclidean score, same empirical coverage.

## Setup

Same frozen Social-STGCNN checkpoint used everywhere else in the project,
same KL (TUPAC) / betting (BET-TUPAC) time-uniform calibration code as
`figures_updated/scripts/atc_recompute.py`, α = δ = 0.1, H = 12.

`data_raw_atc/scores.npz` (the project's official calibration) only stores
scalar residuals (`R_cal`/`R_test`), not the absolute pedestrian positions
needed to re-derive a map-aware score on the same windows. So this
experiment builds an **independent split** from fresh ATC windows (stride
8, `05_windowing/build_windows`, 4200 windows total: 1500 calibration /
2700 test) — same predictor, same calibration procedure, applied in
parallel to two score definitions. Absolute numbers here are therefore not
directly comparable to the ones in the main README, only the two scores
compared *within this experiment* are.

Map: real ATC occupancy grid (`ATC-map.zip`, 0.05 m/pixel), 1-pixel
dilation, used for line-of-sight checks and for a local Dijkstra shortest
path (free-space graph, edge weight = Mahalanobis length under the local
Σ⁻¹ metric) whenever the straight line between μ and the true point is
blocked (≈15% of (window, k) pairs).

## Attempt 1 — pure geodesic score (rejected)

Score: R_geo = geodesic Mahalanobis distance (shortest obstacle-avoiding
path, in the Σ⁻¹ metric) between μ and the true point. R_geo ≥ R_eu by
construction (a detour is never shorter than the straight line).

**Result: area goes up, not down** — from ~50× the Euclidean area at k=1
down to ~1.6–2× at k=12 (real, flood-filled area, obstacles excluded, not
just an ellipse formula). Reason: TUPAC/BET-TUPAC calibrate near the
*top* of the score distribution (time-uniform conservativeness), and the
tail of R_geo is dominated by a handful of large detours in the
calibration pool (p99 of the "extra" distance reaches +27 to +50 in
Mahalanobis units at k=1, vs. p99 ≈ 3.4 for R_eu itself). A few pedestrians
who had to walk around a building blow up the calibrated threshold for
everyone.

## Attempt 2 — capped hybrid score (kept)

Score: `R_hybrid = R_eu + min(max(R_geo − R_eu, 0), cap)`. Still a
well-defined nonconformity score (a fixed function of μ, Σ, the map, and
the true point), so the KL/betting calibration machinery and its validity
guarantee apply unchanged — the cap only limits how much weight a rare
large detour gets in the calibration, it does not touch the calibration
procedure itself.

Cap values tried: 0.5, 1.0, 2.0, 3.0 (Mahalanobis units). Best and most
consistent: **cap ≈ 0.5–1.0**.

### Real area (m², flood-fill, obstacles excluded; N=100 test cases per k)

| k | TUPAC, Euclidean (current) | TUPAC, hybrid (cap=1.0) | BET-TUPAC, Euclidean (current) | BET-TUPAC, hybrid (cap=1.0) |
|---|---|---|---|---|
| 1 | 2.18 | 1.83 | 1.40 | 1.18 |
| 3 | 7.59 | 5.92 | 4.33 | 3.53 |
| 6 | 28.9 | 22.2 | 17.0 | 14.4 |
| 9 | 94.3 | 72.1 | 44.4 | 33.5 |
| 12 | 209.0 | 157.7 | 108.7 | 80.8 |

(mean and median essentially coincide once the cap removes the heavy
tail — unlike the uncapped geodesic score, where the mean was dominated by
outliers.)

Typical reduction ~15–25%, slightly larger at longer horizons (k=12:
TUPAC −24%, BET-TUPAC −26%). BET-TUPAC stays tighter than TUPAC at every k,
same as with the current Euclidean score — the relationship between the
two methods doesn't change, only the absolute level moves down.

### Coverage check

Empirical test coverage with the hybrid score stays at ~99.5–99.9% for
every cap tried — same conservative level as the current Euclidean score
(itself ~99.5–100%, a known property of the time-uniform KL/betting
bound). No validity is traded away for the smaller area.

## Honest caveats

- **Validity of the calibration procedure**: holds for *any* cap fixed in
  advance — the proof doesn't depend on the score's functional form, only
  on it being computable without looking ahead at the true point.
- **Validity of this specific cap value**: the cap (0.5–1.0) was chosen by
  looking at the distribution of the detour "extra" computed over the
  *whole* pool (calibration + test together), not on a held-out validation
  split disjoint from the test set used to report the area numbers above.
  That's a mild form of data snooping on the hyperparameter. A rigorous
  claim about *this exact* cap value would need it fixed a priori (e.g.
  from domain knowledge) or chosen on a third, separate validation split.
  The qualitative conclusion — "capping clearly beats both pure Euclidean
  and pure geodesic" — is robust across the cap range tried, but the
  precise optimal value and the precise % reduction should be treated as
  indicative, not final.
- **Independent split**: not the official calibration split in
  `scores.npz` (positions weren't stored there); methodology-identical but
  numbers aren't directly comparable across the two.
- **Local metric approximation**: Σ is treated as constant over the local
  detour region when computing the geodesic path (reasonable at this
  scale, not re-derived from first principles).

## Files

All code and raw results in `map_aware_experiment/`:
`build_windows_and_predict.py` (fresh windows + predictor forward pass) →
`compute_geo_scores.py` (R_eu / R_geo, line-of-sight shortcut + local
Dijkstra) → `calibrate_compare.py` (KL/betting calibration, reused
verbatim from `atc_recompute.py`) → `hybrid_calibrate.py` (capped score,
same calibration) → `area_real.py` / `hybrid_area_real.py` (real
flood-fill area) → `plot_area_compare.py` / `plot_hybrid_compare.py`
(figures). Figures: `area_compare_eu_vs_geo.png` (pure geodesic, rejected),
`hybrid_area_compare.png` (capped hybrid, kept).
