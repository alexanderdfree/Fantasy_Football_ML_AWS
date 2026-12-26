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

## Combined proposal in PR #1575

The accepted decision covers the original constraints.
The combined amendments below remain a tracking proposal. Review the numerical
and expectation corrections in #1613 and #1608, the Poisson link in #1604 and
the optional WR transform in #1605 independently. The WR transform is enabled
on the experimental branch to reproduce the combination. Its inclusion here
does not approve a new production default.

The proposal keeps ordinary static inputs on StandardScaler with clipping
at ±4. For WR `inherited_opportunity`, it uses the bounded transform described
in the September 10 changelog entry. Corrected reception heads report the
gate probability times the expected count given a positive observation.
The count likelihood continues to use the untruncated rate.

**2026-09-10 amendment — ungated Poisson heads.** New training uses log-rate
outputs for ungated heads whose loss family is `poisson_nll`. The predicted
raw count is `exp(log_rate)` and the loss consumes the log-rate directly with
`log_input=True`. A clamped negative output previously received zero gradient
even when its label was positive; the stable RB/WR/TE attention fumble heads,
WR base-NN fumble head, and DST attention safety head were zero throughout
their 2025 holdouts. Log-space loss also avoids the vanishing gradient of
`log(rate + epsilon)` when a rate is very small.

Initialize each such head's final weights to zero and its bias to the log of
the TRAIN-only event mean (minimum initial rate `1e-6` for an all-zero training
target). Other heads, their losses/weights, and fantasy-point aggregation keep
their existing behavior. In particular this does not restore global Softplus
outputs or introduce the previously rejected hurdle-Poisson loss. K has no
Poisson heads and is unchanged; the generic path also covers its nested model.

The head persists `_log_rate_version` in its state dict. Missing/false markers
retain the legacy raw-rate/clamp interpretation on load, including after a
legacy artifact is re-saved. This lets serving deploy before retraining without
reinterpreting old weights. Training factories and the inference registry use
the same target resolver. `nn_poisson_log_rate=False` retains the baseline for
paired validation via `src.tuning.ab_poisson_log_rate` on this branch.

The log-rate amendment supersedes the clamp requirement only for new ungated
Poisson heads. The original clamp-based behavior remains for legacy artifacts.

## Changelog

- **2026-12-25 — Combined proposal refresh (#1575).** Both comparison arms
  share the stabilized count likelihood. The corrected reception mean uses
  the same NB-2 zero probability as the fitted likelihood and combines the
  gate in log space. A warm start retains the requested output layer's
  initialization when crossing the raw-rate and log-rate boundary in either
  direction. Loading a checkpoint for inference retains the saved semantics.
  The comparison observer checks saved gate versions and reloads artifacts
  even when an exact training result was reused. The historical development
  results do not measure this combined implementation.

- **2026-09-11 — Consolidated checkpoint policies.** A new-fit warm start keeps
  both the requested reception-expectation mode and Poisson output link. When
  loading a legacy raw-rate count head into a log-rate fit, retain the new fit's
  train-only final-layer initialization rather than interpreting old raw-rate
  weights as logarithms. Ordinary inference loading continues to honor saved
  legacy markers. The policies are validated together; accuracy tradeoffs remain
  separate from the correctness of the probability and gradient contracts.

- **2026-09-10 — Inheritance magnitude and reception expectation.** The 92 positive
  WR `inherited_opportunity` rows contained 34 distinct float32 values, all of
  which mapped to +4 under ordinary z-score clipping. New NN scalers map this
  selected feature to `4*x/(s+abs(x))`, where `s` is the median nonzero absolute
  training value (1 when training has no nonzero values). Zero remains zero;
  validation/test values do not influence the scale. Activation is explicit in
  WR's proposed configuration. The other positions retain their existing
  scaler after the broader A/B showed adverse interactions. The shared
  transform applies to base/attention NNs, including CV and captured
  tuning paths; it does not alter the raw feature or Ridge/LightGBM inputs.
  The fitted scaler carries the policy and parameters into serving. Old
  StandardScaler artifacts retain their original transform.

  For `hurdle_negbin` reception heads, the loss fits an **untruncated** NB-2 mean
  `mu`, so reported expectation is `sigmoid(gate) * mu / (1-P_NB(0))`. The former
  `sigmoid(gate)*mu` omitted the truncation normalization. Probability arithmetic
  uses log1p/expm1 in at least FP32 and stays in torch. Each gated head stores a
  tensor expectation version in its checkpoint: absent/zero preserves legacy
  behavior, one enables the corrected NB mean. Loading respects the saved mode
  rather than reinterpreting old weights using today's defaults. Other loss
  families, gated TD outputs, and target/loss-weight definitions are unchanged.
  New archives require serving code that understands the new scaler and head
  version; existing archives remain readable. These are correctness changes,
  not a claim of metric neutrality. See the
  [focused validation record](../../todo/fixed-archive/inheritance-reception-contracts-2026-09.md).

- **2026-09-10** — Train ungated Poisson heads as log-rates with training-mean initialization, consistent eager/graphed losses, and checkpointed legacy compatibility. Validate sparse-head calibration alongside shared-component fantasy metrics with `ab_poisson_log_rate`. (PR #1575)

- **2026-05-20** — D5 extended with `hurdle_poisson` loss family (zero-truncated Poisson on positives + BCE gate) as an available primitive alongside `hurdle_negbin`. RB sparse-count ablation (Variants D/E/Bf added to `src/tuning/ablate_rb_gate.py`) showed Variant E (hurdle_poisson on rushing_tds, receiving_tds, fumbles_lost) wins per-target MAE — count_sum 0.353 vs Ridge 0.369 — but regresses aggregate FP MAE +0.163 vs current Variant C. **Rejected for shipping**; primitive kept available for future use, current RB config unchanged.
