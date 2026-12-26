# Model investigation and validation

<a id="ml-modeling-investigation-method"></a>
<a id="ml-modeling--investigation-method"></a>

## Production path

Use the actual affected-position pipeline for NN, feature, loss or target
changes, including investigations. Compare the `benchmark_history/` result
against the baseline. The K refactor and QB metric-label regressions shipped
on green tests without that comparison. A low-tree LightGBM or unregularized
Ridge proxy can even reverse the direction of a change.

1. **Reproduce the inputs.** Use the production loader, normalization, splits,
   selected features and `POSITION_CONFIG`. Raw `nfl_source.*` calls can miss
   schema adapters. A count of zero for an entire season exposed this in
   #588, #592 and #593.
2. **Match imputation.** Follow [build_position_features](../src/shared/feature_build.py).
   Apply position-specific fills or the saved preprocessing state, handle
   depth-rank sentinels, then zero-fill remaining nonfinite feature values.
   Using `dropna` in #594 retained only 52–59% of rows and biased the sample
   toward veterans. Missing scoring components stay unavailable.
3. **Verify that the change can take effect.** Check the actual inputs at the
   function boundary. Upstream lagging, filling or dropping can remove every
   NaN before the proposed fix (#608, #609). Run a positive control on the
   known-bad case. Built splits drop no-snap rows, while the `rosters` cache
   retains listed and benched players (#611).
4. **Compare the data directly.** Inspect frames, feature order, configuration
   and fingerprints. Equal deterministic Ridge errors cannot establish identity.
   A constant or nearly constant test feature can map to about −4σ after
   scaling. To test an offline split-builder change, rebuild and compare the
   affected inputs in isolation. A runtime-only A/B will miss it.

Two examples show why activation matters. RB/WR/TE's
`min_games_per_season=1` made the filter issue in #574/#531 inert. For team
codes, nflverse play-by-play and weekly files already used modern names (#808).
Schedules, injuries and rosters needed attention (#728/#971/#1269). Rosters
from 2012–2015 also have ARZ/BLT/CLV/HST/SL gamebook codes beyond the shared
relocation map.

If the device guard makes a path inert by default and one position produces
byte-identical output, avoid redundant repeats of that same inert path.
Still check every relevant caller and configuration and run changed GPU paths
on a GPU.

## Metrics and subgroups

- **Report variation across seeds.** A targeted NN fix needs a consistent
  subgroup direction across at least two seeds. The seed-42 win in #596 was
  flat at seed 123. For eager fantasy-point A/Bs, use three matched seeds and
  report the mean ± standard deviation of paired deltas in PPR RMSE and MAE.
  Increase to 5–8 seeds for a difference inside that spread. The
  [backbone normalization study](../docs/adr/0002-multi-target-decomposition-with-shared-nn-backbone.md)
  went from −0.022 ± 0.019 to +0.007 ± 0.034 at eight seeds.
- **Define the scoring basis.** Use `result["test_df"]` for subgroup analysis.
  The [default A/B metric](../src/tuning/ab_harness.py) calls
  [per_model_metrics](../src/evaluation/metrics.py) with ordinary
  `pred_{model}_total` and `fantasy_points`. For [cross-source comparisons](#evaluation-cohorts)
  use the certified `actual_projected_total` and matching model components.
  DST needs rescoring from raw heads because its normal total includes the
  points-allowed tier.
- **Hold the slice fixed.** Lead with RMSE and report MAE and signed bias
  (prediction minus actual) on the same rows. For pooled RMSE, take the square
  root of the mean squared error across rows. Averaging weekly RMSEs gives
  each week equal weight and can change the result.
- **Label synthetic diagnostics.** [Synthetic histories](../docs/adr/0029-synthetic-player-history-diagnostics.md)
  probe saved models' responses with no observed outcomes. Never use them
  as accuracy evidence or training labels.

## A/B harness

Use the [parallel entrypoints](experiments.md#running-code) and
[shared harness](../src/tuning/ab_harness.py). Avoid bespoke sequential loops.

- Config mutators work for all six positions. Frame injection works only for
  QB/RB/WR/TE. K/DST construct splits internally. Keep injected features
  available before kickoff, apply the same transformation to all splits and
  fit only on training data. The Ridge check cannot rule out feature leakage.
- Compare matched seeds and report deltas against the baseline. Read-only
  slicing of existing predictions needs no retraining. Check
  [result reuse](experiments.md#exact-result-reuse) before attributing a
  timing difference to faster training. Request fresh fits for timing.
- Both the harness and [ablation runner](../src/tuning/ablation_runner.py)
  use `resolve_jobs` and `FF_AB_JOBS`. Reuse `parallel_train` and `core_pool`,
  cap BLAS and use physical cores. [Isolation](../src/tuning/_execution.py)
  gives production runners a `RunContext` with explicit data and private output
  roots. Only legacy callbacks change directories and symlink `data/`.
  Supply a real data directory for legacy ablations to enable isolation.
- Use `--max-workers 1` for legacy timing runs. Follow the
  [GPU stop rules](stop-rules.md#gpu-execution) for deliberately eager specs
  and K/DST fallbacks. Never compare stacked and eager arms seed by seed.
  In stacked groups only attention varies across members. Other models repeat
  the first seed's values. Compute per-member metrics from `test_df`.
  Check the [device and dtype policy](platform.md#device-and-dtype-policy)
  before comparing regimes.

## GPU and Batch validation

- Exercise GPU-guarded code on Batch before merge, within the authorized scope.
  Before expanding a new A/B or feature-screen spec, dry-run it, execute
  **one real cell with one seed and one position**, and verify `"ok": true` in
  its JSON. `--list` and synthetic tests cover grid construction and mutators.
  In #1187–#1212, all six jobs failed when variants left zero features for
  `StandardScaler` or fewer than `ridge_pca_components`. A libomp crash on
  the affected macOS torch/LightGBM/sklearn stack prevented local validation.
- The [Batch contract](../docs/adr/0020-batch-gpu-execution-path-for-ab-harness.md#decision)
  covers `launch_ab`, `ab-batch.yml`, `FF_TUNE_AB_SPEC` dispatch and per-cell
  S3 checkpoint/resume. For unmerged code build `batch-image.yml` on that branch
  first. Use the full lowercase commit SHA with `--image-sha`. The
  [launcher](../src/tuning/launch_ab.py) clones the production GPU definition
  into a separate `ff-ab-job` definition for the experiment image.
- **Set spec variables locally and in the container.** The submitter imports
  environment-dependent specs such as `ab_feature_subscreen` and
  `ab_feature_confirm` to check `--max-cells`, write manifests and collect
  results. `--env` applies only inside the job. Use the form
  `FF_…=… python -m src.tuning.launch_ab … --env FF_…=…`.
  Otherwise default `pb*` arms may silently replace intended `drop_*` arms.
  `feature_selection substage` and `confirm` emit both settings. Verify
  hand-edited commands with `--dry-run` and check the intended variant list.

## Investigation details

- CPU and GPU branches can run concurrently. If logs stop at
  `[timing] phase=X`, check the matching CPU branch before blaming X+1.
- Production uses learned-query pooling (`AttentionPool`). Before describing
  self-attention, check `attn_self_layers`. No production position enables
  `SelfAttentionBlock`.
- Define `run()` locally in each position module. Tests monkeypatch
  `src.{pos}.run_pipeline.run_pipeline`. Closing over that function in a
  factory can bypass the patch.
- Measure code reduction after migration. A foundation PR can add lines.

## Evaluation cohorts

Apply [ADR-0024](../docs/adr/0024-fair-comparison-and-evaluation-cohorts.md)
on the same regular-season player-weeks for every graded source. Label the
2025 test season a development-season backtest because it informed A/B decisions.

1. **Match components.** Use [comparison_scoring.py](../src/shared/comparison_scoring.py)
   on forecasts and actuals. Missing components are unavailable. Never
   substitute full fantasy totals or a static expert summary for live accuracy.
2. **Distinguish placeholders from real zeroes.** Discard provider rows with
   all published scoring stats zero. A WR forecast with rushing yards only
   is a genuine forecast with a [zero shared score](../tests/shared/test_comparison_scoring.py).
   Keep zero actuals and model forecasts.
3. **Use independent sources.** **Models vs experts** and **Weekly accuracy** grade RotoWire
   and ESPN where eligible. NFL.com K lacks comparable components. NFL.com
   offense copies RotoWire's series at inconsistent times. Ten of 18 archived
   2025 weeks predate the final injury report.
4. **[Select cohorts](../src/shared/evaluation_cohorts.py) before checking coverage.**
   Neither `weekly_depth_starters` (pregame depth starters, all K/DST)
   nor `elite_top24` (prior-season importance) uses a graded forecast.
   Use those for headlines. `weekly_reference_top24` is secondary because selecting
   by archived RotoWire projections (ESPN for K) can penalize the selector.
   Never use each model's own top-N pool for cross-source errors. Actual weekly
   leaders support ranking and seasonal leaders are retrospective. Report
   missing cohorts explicitly in serialized Batch and local results.
5. **Grade the served model.** Follow the **Upcoming projections** ranking order in
   [SERVED_MODEL_CHAIN](../src/contracts/api.py). Start with `SERVED_MODEL`
   and disclose any fallback to the first graded model in the chain.
   The [paired bootstrap](../src/shared/comparison_uncertainty.py) resamples
   players with all their weeks together and selects the best expert on
   each draw. A winner requires the 95% intervals for served model minus
   best expert to exclude zero in the same direction for RMSE and MAE.
   Show the best-of-four gap only as context. Give no interval or verdict
   for `top12`, `top30` or `weekly_reference_top24`, and no verdict when
   the served comparison is missing.
6. **Disclose the information available.** Historical QB participation, closing
   lines, game-time weather and game-day roster status can use information
   unavailable at forecast time. The backtest covers players who played and
   the expert archives lack capture timestamps. Preserve `INFORMATION_SET_NOTE`
   on the reporting surfaces.
