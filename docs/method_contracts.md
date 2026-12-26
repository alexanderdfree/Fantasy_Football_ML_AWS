<a id="fantasy-football-predictor-method-contracts-wishlists"></a>

# Fantasy Football Predictor — Method Contracts

A position runner prepares ordered inputs, fits independent models to raw
statistics and scores the predictions afterwards. The table follows one run
from source data to the dashboard. The links point to the implementations that
own each signature, default and schema.

| Task | Start here | Result |
|---|---|---|
| Rebuild historical inputs | [Data producer](../src/data/build.py) | Sealed raw inputs and chronological splits |
| Resolve a position recipe | [Position factory](../src/shared/position_pipeline.py) and [training contracts](../src/training/contracts.py) | Ordered features, targets, model settings and training options |
| Train or evaluate | [Shared pipeline](../src/shared/pipeline.py) | A `TrainingResult` with predictions, metrics and cohorts |
| Reuse a fitted model | [Frame adapter](../src/prediction/frames.py) and [Predictor](../src/prediction/predictor.py) | Raw predictions from a verified bundle, then scoring in the chosen format |
| Compare sources | [Comparison scoring](../src/shared/comparison_scoring.py) and [ADR-0024](adr/0024-fair-comparison-and-evaluation-cohorts.md) | Forecasts and actuals on matching rows and components |
| Publish a serving generation | [Build-plan runbook](training-build-plans.md) | A complete historical snapshot for the artifact-only runtime |

## 1. Data Layer

[The local build](../src/data/build.py) captures provider responses, loads
and checks the source caches, then calls `preprocess`, `build_features` and
`temporal_split` in that order. It prepares the native K and DST dependencies
and the archived evaluation reference before sealing the release. Running the
producer writes local files. Publication is a separate step.

### 1.1 `src/data/loader.py`

#### `load_raw_data(seasons: list[int] | None = None, cache_dir: str = CACHE_DIR) -> pd.DataFrame`

The [loader](../src/data/loader.py) fetches independent sources concurrently.
The [nflverse adapter](../src/data/nfl_source.py) normalizes upstream columns
and returns pandas frames. Weekly rows carry player identity, position,
`recent_team`, season, week, `season_type` and raw game statistics.

- Season and weekly rosters supply position labels. The snap feed uses PFR
  identifiers. The loader reconciles these with player IDs and restores
  [offensive appearances](../src/data/participation.py) missing from weekly
  stats before joining snap percentages.
- Schedule dates anchor depth charts to games. Injury reports, [red-zone
  play-by-play](../src/data/redzone_pbp.py) and
  [external sources](../src/data/external_sources.py) supply additional signals.
- Cache names include the requested season signature. Source schemas and
  release identity also matter. Rebuild in an unpinned producer directory and
  preserve sealed historical inputs for replay. See
  [ADR-0026](adr/0026-coherent-training-data-releases.md).

#### `compute_fantasy_points(df: pd.DataFrame, scoring: dict = None) -> pd.Series`

Returns offensive points aligned with the input index. The default is full
PPR. Lost fumbles combine sack, rushing and receiving fumbles lost. K and DST
use their own target builders.

#### `compute_all_scoring_formats(df: pd.DataFrame) -> pd.DataFrame`

Returns a copy with `fantasy_points_standard`, `fantasy_points_half_ppr` and
`fantasy_points` (PPR). These observed scores can supply lagged history.
Supervision uses each position's individual stat targets.

### 1.2 `src/data/preprocessing.py`

#### `preprocess(raw_df: pd.DataFrame) -> pd.DataFrame`

[Preprocessing](../src/data/preprocessing.py) keeps valid player IDs, regular
season rows and modeled positions. It drops rows where all checked stats are
zero and snap percentage is missing. It preserves raw comparison availability
before filling missing stats and computing all three scoring formats. The
split stage handles any remaining missing snap percentages.

### 1.3 `src/data/split.py`

#### `temporal_split(df, train_seasons, val_seasons, test_seasons) -> (train_df, val_df, test_df)`

[The splitter](../src/data/split.py) requires `season_type`, keeps regular
season games, checks that seasons do not overlap and writes `train.parquet`,
`val.parquet` and `test.parquet` under `SPLITS_DIR`. Each season list defaults
to [the project configuration](../src/config.py).

| Input | Role in the default split |
|---|---|
| 2012 | Prior-season context for the shared features |
| 2013–2023 | Training seasons for the shared splits |
| 2024 | Validation and model selection |
| 2025 | Test split used for development comparisons, so report it as a development-season backtest |

The splitter fits snap medians by position and week using training data only,
with zero for empty groups. The standard feature builder already lags and
zero-fills `snap_pct`, so this fallback only affects inputs with remaining gaps.
Use `expanding_window_folds` for validation folds and `rolling_origin_folds`
for successive train, validation and test periods.

The [K runner](../src/k/run_pipeline.py) builds its own play-by-play dataset
starting in 2015 and binds nested per-kick history. The
[DST runner](../src/dst/run_pipeline.py) builds a team-level dataset. Both
use [provide_native_dataset](../src/shared/position_data.py) and fit context
imputation on each training fold in cross-validation. The same module owns
QB/RB/WR/TE filtering, team totals and raw-stat targets.

## 2. Feature Engineering

### 2.1 `src/features/engineer.py`

<a id="build_featuresdf-pddataframe-pddataframe"></a>

#### `build_features(df, injuries_df=None, rosters_df=None, *, qb_depth_chart_ranks=None)`

[Shared features](../src/features/engineer.py) are computed across positions
before splitting. The producer supplies injuries and **weekly** rosters for
role and availability signals. A season roster cannot recover who was out in
a particular week. Historical QB role reconstruction uses participation as a
proxy. Upcoming QB rows use available depth ranks, falling back to prior role.

<a id="rolling-features-84-features-81-meanstdmax-3-min"></a>
<a id="prior-season-summary-features-30-features"></a>
<a id="ewma-features-14-features"></a>
<a id="trend-momentum-features-4-features"></a>
<a id="share-usage-features-6-features"></a>
<a id="matchup-opponent-features-4-features"></a>
<a id="contextual-features-4-features"></a>
<a id="position-encoding-4-features"></a>

| Signal in the shared frame | Time or grouping boundary |
|---|---|
| Rolling statistics, EWMA and trends | Shift before aggregating within player, season and team stint. A change of team starts a new stint. |
| Prior-season summaries | Join season S−1 aggregates to S by player. A missing season leaves no prior-year match. |
| Target and carry shares | Calculate team totals across the full team-week, then divide lagged sums within the player's stint. Check position-specific features separately. |
| Snap percentage | `snap_pct` is the prior game in the stint. `snap_pct_raw` is the per-game input to the history builder, which applies its own lag. |
| Matchup and context | Use prior opponent performance, home field, game timing and rest. The position stage also applies [weather and odds features](../src/shared/weather_features.py). |
| Position indicators | The [position filter](../src/shared/position_data.py) removes the shared one-hot columns after selecting QB, RB, WR or TE. |

<a id="total-155-general-features-before-position-specific-additionsdrops"></a>

#### `get_feature_columns() -> list[str]`

Each position's `features.py` returns **ordered** model inputs. The offensive
positions flatten explicit `include_features` allowlists. K and DST use their
own configured feature lists. The position pipeline applies the minimum-games
threshold only to training rows and retains the full pre-filter training
frame for features that need team totals. A missing required column raises an
error. Update the builder, configuration and fixtures together.

Attention has separate inputs. `get_attn_static_columns` selects non-temporal
columns in feature order. `build_game_history_arrays` consumes raw per-game
stats sorted by player, season and week. It returns a float32 array shaped
`[rows, games, stats]` and a boolean mask shaped `[rows, games]`. Index zero is
the most recent prior game in the season. True marks a real game and padding
goes on the right. Keep rolling, trend and EWMA aggregates out of both
attention allowlists. See [ADR-0004](adr/0004-attention-over-game-history.md).

<a id="fill_nans_with_train_meanstrain_df-val_df-test_df-feature_cols-train_df-val_df-test_df-train_means"></a>

#### `fill_nans_with_train_means(train_df, val_df, test_df, cols)`

The [shared helper](../src/shared/feature_build.py) fills the specified columns
from training means, using zero for all-missing training columns. It returns
**three frames**. The fitted values live in
`train_df.attrs["fitted_fill_values"]`.

`build_position_features` applies the position's fill policy, replaces the
missing depth rank sentinel when a real training mean exists and zero-fills
remaining nonfinite feature values. It records preprocessing state for replay.
Training converts the ordered feature matrix and each target array to float32.
The prediction path must preserve the fitted fills, column order, scaling and
clipping.

## 3. Models

### 3.1 Baselines (in `src/shared/models.py`)

#### `class SeasonAverageBaseline`

`predict(df)` takes the expanding mean of prior scores for each player-season,
uses zero before the first observation and restores caller row order. The
pipeline supplies projected-component truth for the reporting baseline.

### 3.2 `src/shared/models.py`

The [multi-target estimators](../src/shared/models.py) fit one model per
target and return predictions keyed by target name. Apply the configured
non-negativity rules per head.

#### `class RidgeMultiTarget`

Uses per-target regularization and supports optional PCA. Position settings
can select specialized two-stage or ordinal heads for sparse counts.

<a id="class-elasticnetmultitarget"></a>

The [linear baseline](adr/0003-three-way-model-comparison-no-ensemble.md)
is Ridge. The unused ElasticNet branch and the unweighted `predict_total`
shortcut have been retired. Use `predictions_to_fantasy_points` with the
position's scoring rules after predicting the raw heads.

#### `class LightGBMMultiTarget`

The six production configurations use regression. The default selector fits
the tree budget and jointly selects each head's tree count by validation PPR
RMSE. Explicit `per_target` selection uses independent early stopping.

### 3.3 `src/shared/neural_net.py`

#### `class MultiHeadNet(nn.Module)`

The [network factories](../src/shared/neural_net.py) preserve the recipe's
architecture and output constraints. The flat model maps a batch of features
through a shared backbone and separate heads. `forward(x)` returns one tensor
per target. All six configurations explicitly set `nn_non_negative_targets`.

- `MultiHeadNetWithHistory` pools masked games with learned queries for each
  target. DST also consumes an opponent-offense history stream.
- RB, WR and TE attention models gate receptions and receiving touchdowns.
  RB also gates rushing touchdowns. A gated head emits the prediction and
  auxiliary values for the gate and conditional losses.
- `MultiHeadNetWithNestedHistory` consumes K's kicks within games, with separate
  masks for the game and kick dimensions.

## 4. Training

[The shared pipeline](../src/shared/pipeline.py) resolves a recipe, constructs
a `PreparedDataset` and returns a mapping-compatible `TrainingResult`. Use
`result["test_df"]` for row-level predictions, `result.predictions` for raw
heads and `result["cohorts"]` for cohort results and availability.
[RunContext](../src/training/context.py) carries seed, paths and output policy.
Eligible experiments can reuse a complete matching fit and recompute reports.
Production training and full benchmarks run fresh by default. See
[ADR-0030](adr/0030-exact-experiment-result-reuse.md).

### 4.1 `src/shared/training.py`

#### `class MultiTargetLoss(nn.Module)`

[Training](../src/shared/training.py) combines weighted per-head losses with
binary cross-entropy on available gate logits. `forward` returns the combined
tensor for backpropagation and scalar diagnostics. Keep the differentiable path
in Torch. Keep the characteristic scales and corresponding loss weights
together when adjusting a head.

The loss family depends on both recipe and architecture. For example, the
RB/WR/TE attention reception heads use a zero-truncated negative-binomial
hurdle. When a network has no `GatedHead`, the pipeline substitutes Huber for
configured hurdle losses. K uses MSE on its four heads.

#### `class MultiHeadTrainer`

`train(train_loader, val_loader, n_epochs)` returns training history. For
ordinary training, `val_fantasy_rmse_ppr` tracks validation Full PPR RMSE
by epoch and `checkpoint_selection` records the retained epoch, metric and
score. Both NNs default to `fantasy_rmse_ppr` for checkpoint selection.
The plateau scheduler follows validation loss. See the
[selection settings](../agent-guides/modeling.md#training-selection-and-tuning)
for Ridge, LightGBM and earlier policies, and [ADR-0015](adr/0015-attention-nn-hyperparameter-tuning-via-optuna-batch-spot-fan-out.md)
for eager and stacked tuning objectives.

<a id="make_dataloadersx_train-y_train_dict-x_val-y_val_dict-batch_size"></a>

#### `make_dataloaders(X_train, y_train_dict, X_val, y_val_dict, batch_size=256, device=None)`

Returns training and validation iterators. The history, opponent-history and
nested-kick variants carry the additional arrays and masks required by each
network. CUDA can batch resident tensors directly.

#### `plot_training_curves(history, target_names, save_path)`

Writes the training diagnostics for the supplied targets to the chosen path.
Use isolated output directories for experiments.

### 4.2 Prediction and replay

Load a fitted family through `Predictor.from_bundle`. The
[bundle](../src/prediction/bundle.py) describes its ordered inputs, targets,
fitted preprocessing, constructor options and file digests. Build inputs with
`inputs_from_frame`, call `predict_raw`, then call `score` for the chosen format.
The [frame adapter](../src/prediction/frames.py) handles position preparation
and family dispatch. [ADR-0027](adr/0027-versioned-prediction-and-execution-contracts.md)
describes bundle verification, the legacy reader and snapshot publication.

## 5. Evaluation

### 5.1 `src/shared/evaluation.py`

#### `compute_metrics(y_true, y_pred) -> dict`

[The metrics module](../src/evaluation/metrics.py) returns `rmse`, `mae` and
`r2`. R² is undefined with fewer than two observations.
[Shared evaluation](../src/shared/evaluation.py) re-exports this function.
`compute_target_metrics` reports individual target units and errors, optional
gate diagnostics and an aggregate error for the supplied heads.

| Question | Scoring contract |
|---|---|
| How many fantasy points does this model project? | [`predictions_to_fantasy_points`](../src/shared/aggregate_targets.py) applies standard, half-PPR or PPR weights after prediction. K adds field-goal yardage and PAT points and subtracts misses. DST adds points- and yards-allowed tiers to the linear score. |
| How do forecasts compare? | Use [shared components](../src/shared/comparison_scoring.py) on the same regular-season player-weeks. DST drops points allowed on both sides. Missing components make a score unavailable. Preserve the pre-imputation availability mask. |
| Which rows count? | Use the [cohort definitions](../src/shared/evaluation_cohorts.py) and [paired intervals](../src/shared/comparison_uncertainty.py) from ADR-0024. Keep unavailable rows visible in coverage counts. |

Pipeline `pred_*_total` columns retain ordinary scoring. The reporting path uses
`actual_projected_total` and rescores DST predictions from raw heads for shared
comparisons. Full `fantasy_points` remains available for history. Never use it
as a substitute for missing comparison truth.

#### `print_comparison_table(results, position=None, target_names=None) -> None`

Without a position the table compares model-level metrics. Supply a position
and its target names to include per-target results and available gate diagnostics.

### 5.2 `src/shared/backtest.py`

#### `run_weekly_simulation(test_df, pred_columns, true_col="fantasy_points", top_k=12) -> dict`

[Weekly simulation](../src/shared/backtest.py) takes a model-to-column mapping
and a matching actuals column. The pipeline passes `true_col="actual_projected_total"`
on the reporting frame. The function groups by season and week when both exist.

- `weekly_metrics` contains each model's error metrics by week.
- `weekly_ranking` contains top-K hit rate and Spearman correlation for weeks
  with enough players. Actual leaders define ranking hits only.
- `season_summary` pools the supplied rows for each model.

#### `plot_weekly_accuracy(sim_results, position, save_path, *, metric="rmse") -> None`

Plots weekly RMSE and top-K hit rate. Pass `metric="mae"` for absolute error.

## 6. Explainability

### Ridge Coefficient Analysis

`RidgeMultiTarget.get_feature_importance(feature_names)` returns sorted
absolute coefficient magnitudes for heads that expose them. PCA coefficients
are projected back to the original feature axes. Use the fitted column order.

### Neural Net Permutation Importance

For shared-split diagnostics, `build_train_matrix(position, cfg)` returns
`X_train`, the target dictionary and ordered feature names. Use the native data
providers for K and DST. A permutation diagnostic needs a fixed evaluation
sample, the fitted preprocessing and an explicit score for the selected head
or aggregate. `MultiHeadNet.predict_numpy` returns a dictionary of arrays.

## 7. Config Constants (`src/config.py`)

[Global configuration](../src/config.py) owns the season ranges, scoring maps,
window settings and shared defaults. Each
[PositionConfig](../src/shared/position_config.py) supplies the production
recipe through `POSITION_CONFIG`. Inspect the relevant instance for overrides.

[QB](../src/qb/config.py) · [RB](../src/rb/config.py) · [WR](../src/wr/config.py) ·
[TE](../src/te/config.py) · [K](../src/k/config.py) · [DST](../src/dst/config.py)

`CONFIG_TINY` is a test fixture. The
[CLI's tiny mode](../src/shared/run_pipeline_factory.py) applies smoke-test
overrides to a derived configuration. Neither establishes production behavior.
