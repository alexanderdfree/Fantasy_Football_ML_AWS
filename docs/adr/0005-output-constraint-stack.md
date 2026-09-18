# ADR-0005: Output-constraint stack

**Status:** Accepted

**Decision.** Set the loss, weight and output constraint for each raw-stat
head in its position's `POSITION_CONFIG`. Some counts are rare, while yards
can vary by hundreds. Applying the same unweighted loss to every head would
let large errors in one unit dominate the shared backbone.

**Losses in production.** [`MultiTargetLoss`](../../src/shared/training.py)
combines the weighted component losses and adds binary cross-entropy on
`stat > 0` for each configured gate.

| Position | Component losses |
|---|---|
| [QB](../../src/qb/config.py) | MSE for yards and Poisson negative log-likelihood for TDs, interceptions and lost fumbles |
| [RB](../../src/rb/config.py), [WR](../../src/wr/config.py), [TE](../../src/te/config.py) | MSE for yards, Poisson for TDs and lost fumbles, and an architecture-specific reception loss |
| [K](../../src/k/config.py) | MSE for all four heads |
| [DST](../../src/dst/config.py) | Poisson for safeties, defensive TDs, blocked kicks and special-teams TDs. MSE for the six other heads |

The original Huber losses limited the influence of outliers. PR #870 switched
the continuous heads to MSE to give large errors more weight. Retained Huber
deltas have no effect on an MSE head. Keep the head weights calibrated to
the error scales when comparing loss families.

**Gates and hurdle losses.** The attention NN uses [`GatedHead`](../../src/shared/neural_net.py)
for RB/WR/TE receptions and receiving TDs, plus RB rushing TDs. It multiplies
a sigmoid gate by a positive value. TD gates (`18170a6`) accompany a Poisson
loss on the prediction. Receptions use `hurdle_negbin`, a zero-truncated
negative-binomial loss evaluated on positive counts and scaled by the fraction
of positive examples. The [training pipeline](../../src/shared/pipeline.py)
substitutes Huber for hurdle losses on networks without a gate, including
the base NN's reception heads. QB, K and DST have no gated heads.

The alternative `hurdle_poisson` uses the same positive-example weighting.
It was introduced on 2026-05-20 to mirror Ridge's gated ordinal decomposition.
The [RB ablation](../../todo/fixed-archive/tested-rejected-rb-hurdle-poisson-on-sparse-count-heads-regressed-fp-mae-bb986b83.md)
improved sparse-count MAE but regressed fantasy-point MAE, so that option
remains disabled.

**Output constraints.** All six positions explicitly set
`nn_non_negative_targets=set(_TARGETS)`. Plain heads apply
`torch.clamp(min=0)` to the selected outputs. This permits exact zeros.
The [earlier Softplus transform](../../todo/fixed-archive/fixed-softplus-floor-inflated-low-scoring-predictions-twice-1515c024.md)
returned about 0.693 at a zero input, which inflated low predictions
(`fe507e0`). Gated heads retain a positive value branch.

The setting is per head because DST once had a signed `pts_allowed_bonus`
target. Since `cc0c627`, its ten heads predict raw stats.
[Scoring](../../src/shared/aggregate_targets.py) applies signed tiers for
points and yards allowed after prediction. See [ADR-0002](0002-multi-target-decomposition-with-shared-nn-backbone.md)
for the complete target lists.

**Input clipping.** [`scale_and_clip`](../../src/shared/feature_build.py)
bounds standardized tabular inputs to `[-4, 4]` after scaling. This limits
extrapolation when a test value lies far outside the training distribution.
The [original incident](../../todo/fixed-archive/fixed-no-feature-clipping-after-standardscaler-3dbe8ff1.md)
recorded z-scores as high as 19.5.

## Changelog

- **2026-09-18 — Magnitude-preserving NN scaler (proposed, held).** The 92 positive WR `inherited_opportunity` rows (34 distinct float32 values) all mapped to +4 under constraint (d), so the NN static branch saw inheritance as a binary flag. `MagnitudePreservingScaler` (`src/shared/feature_build.py`) maps explicitly selected sparse continuous columns to `4*x/(s+abs(x))`, `s` = median nonzero absolute TRAIN value (1 when none): zero stays zero, monotone, bounded, train-only. Selection is `PositionConfig.nn_magnitude_features` (WR: `("inherited_opportunity",)`; `()` elsewhere keeps the byte-identical StandardScaler path). The fitted scaler is pickled with the model; legacy StandardScaler artifacts keep their transform; Ridge/LightGBM inputs are untouched. Isolated from #1575 (component 1). **Not adopted:** neutral within the 3-seed band (attention ΔMAE −0.001 ± 0.015; base NN +0.009 ± 0.004, worse 3/3) with no improvement on both metrics, so the PR is held behind the dual-metric + protected-cohort gate (`todo/model-default-repair/README.md`). See [the record](../../todo/fixed-archive/wr-magnitude-scaling-2026-09.md).

- **2026-05-20** — D5 extended with `hurdle_poisson` loss family (zero-truncated Poisson on positives + BCE gate) as an available primitive alongside `hurdle_negbin`. RB sparse-count ablation (Variants D/E/Bf added to `src/tuning/ablate_rb_gate.py`) showed Variant E (hurdle_poisson on rushing_tds, receiving_tds, fumbles_lost) wins per-target MAE — count_sum 0.353 vs Ridge 0.369 — but regresses aggregate FP MAE +0.163 vs current Variant C. **Rejected for shipping**; primitive kept available for future use, current RB config unchanged.
