# Tested and rejected approaches

Read the relevant subsystem, including its exceptions and reopening conditions:
[modeling/features](#modeling-and-features), [GPU execution](#gpu-execution),
[CI/serving](#ci-and-serving). These are rejected, conditional or superseded
approaches; they were not all shipped and reverted. Historical measurements are
retained in linked records and apply to their recorded regime.

<a id="stop-rules-things-that-have-been-tried-and-reverted"></a>
<a id="stop-rules--things-that-have-been-tried-and-reverted"></a>

## Modeling and features

- **Keep stat targets separate.** Training on `fantasy_points` would lose the
  [component contract](modeling.md#raw-stat-targets-never-fantasy-point-targets).
  The [auxiliary loss incident](../todo/fixed-archive/fixed-total-aux-loss-double-counted-adjustments-5ccf1550.md)
  double-counted about 1.9 points per game.
- **Keep windowed history out of attention.** The
  [static branch](modeling.md#attention-static-feature-whitelist-is-separate-per-position)
  excludes rolling, L3/L5/L8, EWMA and trend columns. A 2026-05-20 RB plan
  proposed them in four of five tasks to narrow the gap to LightGBM. The
  static input contract rules them out.
- **Use current role information as static context.** The 2026-06-07
  [RB experiment](https://github.com/alexanderdfree/Fantasy_Football_ML_AWS/blob/e7be5987e097cc53171fa5aa22679435a88de813/src/tuning/ab_history_token.py) added an expanding
  `snap_pct_raw` mean to history. Raw snaps, carry share, carries and
  production already captured past spot starts. Across three seeds the
  ascension cohort was 0.32 points worse (about 3σ) than the static-only
  arm, with flat MAE. An upcoming vacancy belongs in the general and
  attention-static allowlists.
- **Keep loss settings out of the [Optuna search](../src/tuning/tune_nn.py).**
  `head_losses`, `gated_targets`, deltas and weights interact. Sampling
  independently breaks [scale coupling](modeling.md#loss-weights-are-tuned-inverse-to-huber-delta)
  and expands the space beyond the original 30-trial budget. Compare explicit
  variants as in [the RB gate ablation](../src/tuning/ablate_rb_gate.py).
- **Reopen rookie features only with a tracked rookie metric or an RB/LightGBM
  study.** The [2026-05-29 reversion](../todo/fixed-archive/tested-rejected-draft-capital-combine-rookie-cold-start-features-benchmark-f-3be5bb00.md)
  followed a flat overall MAE result. Combine results added no measured
  signal beyond draft position. The `log(pick)` gain concentrated in LightGBM
  and rookies were about 14% of rows in that experiment.
- **Dormant attention-architecture extensions:** `attn_learn_temperature`,
  `attn_history_dropout`, `attn_use_swiglu_encoder`, `attn_entropy_coeff`,
  `attn_use_alibi_bias` (including `alibi_only`) and `attn_self_layers` stay
  default-OFF; do not re-propose without a tracked subgroup metric. The
  `selfattn` trials regressed and destabilized small positions. The exception is
  `attn_condition_queries_on_static` (`condq`), enabled for RB/WR/TE by owner
  decision; QB/K/DST remain OFF absent a tracked metric. Its RMSE screen wins
  did **not** transfer to the eager FP16 retrain `ac3686f` (RB/TE flat, WR worse).
  The reason for retaining it was the planned matchup features (#1210).
  Re-screen when those features land. Compare RMSE and MAE on the eager
  production pipeline, keeping the historical FP16 evidence separate from
  FP32 results.
  The `cond_proj` layer changes checkpoint shape. Check the training config,
  recorded [bundle](../src/prediction/bundle.py) constructor arguments and
  legacy [registry](../src/shared/registry.py) paths
  (`_flat_attn_kwargs_static` and `_nested_attn_kwargs_static`) together.
  See the per-position results, trade-offs and rejection evidence in [ADR-0004](../docs/adr/0004-attention-over-game-history.md#changelog)
  and [the experiment record](../todo/fixed-archive/tested-attention-architecture-default-off-extensions-prs-109-121-6-rejected-f1bf1cff.md).

## GPU execution

- **Per-architecture training-dtype defaults** require the
  [platform policy's comparability argument](platform.md#device-and-dtype-policy).
  GPU support alone is insufficient; FP16/BF16 remain opt-in.
- **Stacked and eager runs are never seed-by-seed comparable.** Sub-ULP kernel
  differences amplified by Adam fork trajectories even when the stacking
  machinery is bitwise-correct. Production training stays eager. Comparative
  tuning/A/Bs may stack under the owner-approved regime, but compare stacked
  against stacked and rebaseline before shipping to eager production. Keep
  `_ens{N}x{E}` studies and artifacts separate from coexisting eager history.
  The [Lever C evidence](../todo/gpu_launch_bound_levers.md#stacked-seed-evidence)
  retains the initial rejection, reversal, parity gates and width measurements.
- **Stacking is GPU-gated and width-coupled.** Local CUDA tuning/`ab_harness`
  defaults to `DEFAULT_STACKED_SEEDS=24`; CPU/MPS use lean 3-seed eager runs,
  and K/DST fall back to eager because they cannot vmap. Batch `launch_ab`
  defaults eager unless `--stacked-seeds` is explicit. Check
  [resolve_default_stacked_seeds](../src/tuning/ab_ensemble_seeds.py) and the
  actual entrypoint before launching. Overrides include `--stacked-seeds 0`,
  `--no-stacked-seeds` and `FF_TUNE_STACKED_SEEDS=0`. Do not narrow the default
  below the measured ~9-seed L4 crossover without new evidence; those historic
  eager-FP16/full-graph timings are not a universal hardware threshold.
- **Do not finish stacking deliberately eager ablations without reconfirming.**
  `attn_arch` and `scheduler_type` have stackable
  [ab_attn_arch](../src/tuning/ab_attn_arch.py) /
  [ab_scheduler_type](../src/tuning/ab_scheduler_type.py) specs; the former omits
  entropy (vmap side-channel), the latter plateau (`ReduceLROnPlateau` rejected
  by `train_stacked`). Their legacy `ablate_*` runners remain the eager/per-head
  table path. `rb_gate` needs per-head MAE/gate AUC unavailable through the
  stacked harness's `pred_attn_nn_total` (D/E were reverted `hurdle_poisson`).
  `batch_lr` measures throughput the fixed-epoch FP32/vmap regime cannot assess.
  The Ridge PCA and data ablations (`min_games`, `injury_features`) stay eager. The full rationale
  is retained with [Lever C](../todo/gpu_launch_bound_levers.md#stacked-seed-evidence).
- **In-process base-NN/attention-NN overlap (`FF_NN_OVERLAP`) is rejected.**
  Concurrent CUDA-graph capture conflicts across streams; graphs-off overlap
  is slower than sequential graphs-on and threads share global RNG. The
  [2026-06-22 RB/5080 measurements](../todo/gpu_launch_bound_levers.md#within-position-overlap-evidence)
  retain the 1.58× graphs-off mechanism result and ~6.7× domination by graphs.
  Do not re-propose the in-process flag. Process-based overlap and its Linux
  NVIDIA MPS variant are a separate untested track with their own gate;
  NVIDIA MPS is unavailable on WSL2/native Windows.
- **Epoch-boundary work is closed pending a material-overhead profile.**
  Val-tail padding and batching/deferring validation-MAE transfers change
  early-stopping/model selection; they are metric changes. Per-epoch `randperm`
  transfer is safe but negligible. The [2026-06-22 gate evidence](../todo/gpu_launch_bound_levers.md#epoch-boundary-evidence)
  retains the 1.5–5.7 s/position, <3–5% overhead and <0.3 s maximum savings on an
  orchestration-bound run. K/DST graphing remains blocked by the positional,
  all-tensor `make_graphed_callables` contract versus nested keyword histories
  and `None` leaves. Reopen only with a profile showing materially large
  epoch-boundary overhead.

## CI and serving

- **Shared-venv CI optimization** — reverted in #110 / #111 (2026-04-23). Artifact download (~25s/shard) is slower than the warm `uv` install (~10s). Wall-clock is the metric, not compute.
- **Module-level pre-warm under gunicorn `--preload`** — reverted in #148 / #149 (2026-04-27). The bind happens *after* preload import; a slow pre-warm causes ALB TCP-refused → unhealthy. Use a `post_fork` hook or a background thread instead.
- **Keep upcoming-week inference out of the serving container.** The original
  in-container build (#1069) was replaced in #1076 on 2026-06-08. Two-worker
  tasks hit worker OOM and a failed runtime PBP download even after a size
  increase to 4 vCPU / 8 GB. Run the [offline builder](../src/prediction/upcoming.py)
  via the [refresh workflow](../.github/workflows/refresh-upcoming-week.yml)
  or the configured [maintenance workflow](../infra/maintenance/README.md).
  The [serving reader](../src/artifacts/upcoming.py) downloads and reads the
  artifact. See [ADR-0018](../docs/adr/0018-live-upcoming-week-predictions-espn.md).
