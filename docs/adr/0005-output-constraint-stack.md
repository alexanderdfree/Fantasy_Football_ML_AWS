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

- **2026-12-25 — Checkpoint migration review for draft PR #1604.**
  A warm start preserves the destination output link. When the link changes
  in either direction, it reuses the trunk and keeps the destination final
  layer's initialization. A saved false marker has the same meaning as a
  missing marker. Unsupported versions fail loading. As clarified on
  September 24, the gradient defect warrants repair even if both forecast
  metrics do not improve. The link and initialization remain proposals
  pending affected-position pipeline comparisons, cohort review and
  integrated checkpoint validation with #1608.

- **2026-09-18 — Proposed log-rate outputs for ungated Poisson heads.**
  Isolated from #1575 as draft PR #1604. New training would use log-rate outputs
  for ungated heads whose loss family is `poisson_nll`. The predicted raw count
  is `exp(log_rate)` and the loss consumes the log-rate directly with
  `log_input=True`. A clamped negative output previously received zero gradient
  even when its label was positive; the stable RB/WR/TE attention fumble heads,
  WR base-NN fumble head, and DST attention safety head were zero throughout
  their 2025 holdouts. Log-space loss also avoids the vanishing gradient of
  `log(rate + epsilon)` when a rate is very small. Each such head's final
  weights start at zero with bias `log` of the TRAIN-only event mean (minimum
  initial rate `1e-6`). Other heads, their losses/weights, and fantasy-point
  aggregation keep their existing behavior; this does not restore global
  Softplus outputs or the rejected hurdle-Poisson loss. K has no Poisson heads
  and is unchanged; the generic path also covers its nested model. The head
  persists `_log_rate_version` in its state dict: a missing/false marker keeps
  the legacy raw-rate/clamp interpretation on load, including after a legacy
  artifact is re-saved, so serving can deploy before retraining. A warm start
  keeps the new fit's requested output link and its train-only final-layer
  initialization instead of reinterpreting raw-rate weights as logarithms.
  Training factories and the inference registry share one target resolver;
  `nn_poisson_log_rate=False` retains the baseline for paired validation via
  `src.tuning.ab_poisson_log_rate`. The clamp-based behavior remains for legacy
  artifacts and for every head this amendment does not cover.

- **2026-05-20** — D5 extended with `hurdle_poisson` loss family (zero-truncated Poisson on positives + BCE gate) as an available primitive alongside `hurdle_negbin`. RB sparse-count ablation (Variants D/E/Bf added to `src/tuning/ablate_rb_gate.py`) showed Variant E (hurdle_poisson on rushing_tds, receiving_tds, fumbles_lost) wins per-target MAE — count_sum 0.353 vs Ridge 0.369 — but regresses aggregate FP MAE +0.163 vs current Variant C. **Rejected for shipping**; primitive kept available for future use, current RB config unchanged.
