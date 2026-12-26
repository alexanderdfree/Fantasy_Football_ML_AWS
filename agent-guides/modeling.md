# Model and feature contracts

Read the [modeling stop rules](stop-rules.md#modeling-and-features) before
proposing a change. Use [production-path validation](validation.md#production-path)
to measure it.

<a id="conventions-that-bite-if-ignored"></a>

## Targets and inputs

### Raw-stat targets, never fantasy-point targets

Predict each NFL stat separately. Apply
[`predictions_to_fantasy_points`](../src/shared/aggregate_targets.py) afterwards.
K keeps made-kick point components and miss counts non-negative until scoring.
DST applies points-allowed and yards-allowed tiers in the aggregator.

Never fit a head to `fantasy_points`. An auxiliary label must use precisely the
same components and signs as its prediction. An earlier mismatch counted QB
penalties twice, by about [1.9 points per game](../todo/fixed-archive/fixed-total-aux-loss-double-counted-adjustments-5ccf1550.md).
For comparisons, follow the [shared-component rules](validation.md#evaluation-cohorts).

### `CONFIG_TINY` is the test fixture, not production

Read `POSITION_CONFIG` in `src/{pos}/config.py`, the defaults in
[PositionConfig](../src/shared/position_config.py) and the resolved
[build_pipeline_config](../src/shared/position_pipeline.py) output. Check any
overrides passed to `run()` or `run_cv()`.

`CONFIG_TINY` is a dictionary of test overrides. It can shorten training or
disable whole models. For example, [K](../src/k/config.py) sets
`"train_lightgbm": False` in its fixture and `train_lightgbm=True` in
production. K also has a separate `CONFIG_TINY_ATTN` fixture.

### Feature whitelist is explicit, not inferred

1. Produce the column in the correct feature builder. Keep all inputs available
   by the forecast cutoff.
2. Update `POSITION_CONFIG.include_features` via `_INCLUDE_FEATURES` for
   QB/RB/WR/TE. For K/DST, check `_SPECIFIC_FEATURES`, `_CONTEXTUAL_FEATURES`
   and their union `_ALL_FEATURES`.
3. Check attention inputs separately. Update fixtures in `tests/conftest.py`
   or `tests/{pos}/conftest.py` and verify the resolved feature order in both
   training and prediction. The pipeline raises on missing whitelisted training
   columns. Investigate the builder and split version before imputing values.

### Attention static-feature whitelist is separate per position

The attention NN uses learned-query pooling over history. Its static input
contains information about the game being predicted. Changing the general
feature list alone does **not** guarantee the feature reaches either branch.

1. **Static inputs.** QB/RB/WR/TE derive `attn_static_features` by flattening
   `ATTN_STATIC_CATEGORIES` from `_INCLUDE_FEATURES`. Adding a column to one
   of those categories includes it automatically. K uses contextual features.
   DST lists static inputs directly. Eligible inputs include prior-season
   summaries, matchup, weather, betting lines and pregame role or depth.
   Never add rolling, EWMA, trend, L3/L5/L8 or other windowed features.
2. **History inputs.** Add a genuinely new raw per-game signal to
   `attn_history_stats`. Keep each game strictly earlier than the forecast.
   Never add rolling or expanding aggregates. A teammate vacancy this week
   belongs in static context. Past spot starts are already visible through
   usage and production. The RB token experiment (`e7be5987e097:src/tuning/ab_history_token.py`)
   and [rejection record](stop-rules.md#modeling-and-features) explain the
   three-seed ascension result. Check K's nested `attn_kick_stats` and
   `attn_max_games`, and DST's separate opponent-offense stream
   (`opp_attn_history_stats`), when changing sequence inputs.

For a gap to Ridge or LightGBM, test missing inputs, head scales and loss choice
before increasing model size. Earlier larger models regressed on positions with
about 15,000 samples. Benchmark any change to `d_model`, `n_heads` or dropout.
See [static-column tests](../tests/test_attn_static_columns.py) and
[ADR-0004](../docs/adr/0004-attention-over-game-history.md).

## Losses and model selection

### Loss weights are tuned inverse-to-Huber-delta

For **MSE heads**, `loss_weights[target] ≈ 1 / huber_deltas[target]`.
The delta records the characteristic error scale. MSE ignores it at loss time,
so changing the scale requires recomputing the weight. The move from Huber
to MSE in #870 preserved gradient magnitude near that scale by halving the old
`2 / δ` weight. Earlier unbalanced gradients raised fantasy MAE from 6.33 to
6.63 and drove fumbles-lost R² negative. See [QB's config](../src/qb/config.py).

Read `head_losses`, `gated_targets` and the network together.
Offensive Poisson heads carry weight 1. [DST](../src/dst/config.py) uses
weight 5 for four rare Poisson counts and MSE for the other heads.
[K](../src/k/config.py) uses MSE at weight 0.5 throughout. RB/WR/TE receptions
use `hurdle_negbin` in gated attention. The [training loop](../src/shared/pipeline.py)
maps hurdle entries to Huber for networks without a `GatedHead`.

See [ADR-0005](../docs/adr/0005-output-constraint-stack.md) and the
[rejected RB sparse-count experiment](../todo/fixed-archive/tested-rejected-rb-hurdle-poisson-on-sparse-count-heads-regressed-fp-mae-bb986b83.md)
before changing head families.

### Training, selection and tuning

Fit raw NFL stats. [All six positions](../tests/shared/test_model_selection.py)
default to `fantasy_rmse_ppr` for the three selectors below. Score the raw
predictions and labels with Full PPR rules on validation rows only.

| Setting | Selection by PPR RMSE | Legacy override |
|---|---|---|
| `ridge_selection_metric` | Joint choice of alphas by mean fold RMSE | `raw_mae` |
| `nn_selection_metric` | Early stopping and checkpoint selection for both NNs | `weighted_mae` |
| `lgbm_selection_metric` | Joint choice of tree counts across heads | `per_target` |

Resolve defaults after applying target overrides. Reduced raw-stat recipes
use per-head RMSE for Ridge and LightGBM, and weighted raw RMSE for neural
checkpoints. Explicit PPR selection requires a complete target set for the
requested position. Reject nonfinite raw heads before scoring D/ST tiers.

The [NN](../src/tuning/tune_nn.py) and [LightGBM](../src/tuning/tune_lgbm.py)
tuners also use PPR RMSE. The NN plateau scheduler still follows validation
loss. Recheck both RMSE and MAE on matched seeds and protected cohorts
before changing a selector. See [ADR-0002](../docs/adr/0002-multi-target-decomposition-with-shared-nn-backbone.md)
and [ADR-0015](../docs/adr/0015-attention-nn-hyperparameter-tuning-via-optuna-batch-spot-fan-out.md).

### `non_negative_targets` is per-head, not global

All six production configs explicitly set `nn_non_negative_targets=set(_TARGETS)`.
The `PositionConfig` default is an empty set, which disables clamping.
Passing `None` to `MultiHeadNet` clamps every head. Exclude only the signed
targets if a new head must predict negative values.

Use the [build_multihead_net factories](../src/shared/neural_net.py). Direct
constructors must forward `non_negative_targets=cfg.get("nn_non_negative_targets")`.
Check [cross-validation](../todo/fixed-archive/fixed-run-cv-pipeline-missing-non-negative-targets-on-multiheadnet-85bc90bf.md)
and [inference kwargs](../tests/shared/test_registry.py) for parity.

## Training and inference parity

### Always diff training vs inference paths

Trace [training](../src/shared/pipeline.py) and
[prediction frame preparation](../src/prediction/frames.py) through
[build_position_features](../src/shared/feature_build.py). Verify schedule and
weather merges, train-fitted fills, ordering, scaling and clipping. Check both
[historical](../src/prediction/historical.py) and [upcoming](../src/prediction/upcoming.py)
builders against the [model bundle](../src/prediction/bundle.py). The production
Flask app serves prebuilt snapshots.

Historical QB availability uses participation as a proxy for missing pregame
role and injury information. Upcoming rows use eligible roster players,
available depth ranks and a reported prior-role fallback. Keep raw-stat history
strictly prior to kickoff and distinguish proxy-assisted metrics from as-of
replay. See [QB role reconstruction](../docs/adr/0004-attention-over-game-history.md#qb-role-reconstruction).

### Merge-key-correct ≠ source-semantics-correct

A current `(player_id, season, week)` key can still attach a stale observation.
For depth, weather, lines and injuries, compare source timing with independent
evidence on transition rows. For example, check the rank-1 QB against the
actual starter in weeks with a starter change. Legacy nflverse charts through
2024 labeled the previous week's lineup as week W. The [loader](../src/data/loader.py)
subtracts one week for that regular-season feed (#595). See the
[depth alignment diagnostic](../src/analysis/audit_depth_alignment.py).

### Use `torch` ops inside NN training paths, not `numpy`

Keep the forward pass, loss and `aggregate_fn` in `torch` to preserve gradients.
Use `torch.bucketize`, `torch.clamp` and `torch.where`. Test tier boundaries
explicitly because `torch.bucketize` and `np.digitize` use opposite edge
inclusion conventions for `right=False`.

### Don't commit data or large binaries

Keep datasets, model weights and large media out of Git. Fetch new data
dependencies in the workflow. The [nflreadpy adapter](../src/data/nfl_source.py)
feeds the loader. Follow [coherent data releases](../docs/adr/0026-coherent-training-data-releases.md)
when changing training inputs.
