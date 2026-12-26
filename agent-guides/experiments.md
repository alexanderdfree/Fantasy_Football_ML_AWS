# Tests, training and experiment entrypoints

## Running code

Before any compute-bearing run, including smokes and seed sweeps, find the
existing harness that best uses the available hardware. A sequential loop
can leave a GPU idle and overwrite served artifacts, as in the 2026-06-08
role-inheritance A/B. Reuse the shared runners (#1048). Start with a focused
unit subset or a single position and seed before expanding the grid.
`CONFIG_TINY` is a test fixture. Use `POSITION_CONFIG` for production evidence.

Commands live in [SETUP.md](../SETUP.md). Shortcuts:
- `python -m src.benchmarking.benchmark [POS ...]` — benchmark & refresh artifacts (writes a `{run_id}.json` file under `benchmark_history/`); **autodetects parallel multi-position fan-out on a many-core CUDA box** (delegates to `parallel_train`), sequential elsewhere — `-j N` / `--sequential` override.
  The [parallel runner](../src/benchmarking/parallel_train.py) checks for
  CUDA and at least 12 detected CPUs when choosing its default.
  Use `--no-sync` for a [local-only benchmark](operations.md#dashboard-history).
- `python -m src.rb.run_pipeline` runs one full position. Substitute the
  lowercase position package as needed.
- `python -m src.scripts.local_checks` runs Ruff and the [affected unit tests](../SETUP.md#run-tests).
  Use `--dry-run` to inspect selection and `--full` for all Python unit tests.
  Set `FF_PRE_PR_TIMINGS=1` in the hook environment to see the slowest tests
  and the time spent on each pre-PR check.
- `pytest -m unit tests/test_agent_context.py` is an example targeted check.
  `pytest -m unit` runs all unit tests. The full `pytest` suite needs
  `data/splits/*.parquet`. Pytest uses xdist by default for multi-file runs.
  [pytest-fair.sh](../scripts/pytest-fair.sh) shares CPU across concurrent
  runs where systemd user scopes are available.
- `ruff check .` and `ruff format --check .` match CI.

## A/Bs and ablations

Copy [ab_example.py](../src/tuning/ab_example.py) to define a spec. Inspect
the plan without training using
`python -m src.tuning.ab_harness --spec src.tuning.ab_example --list`.
The [harness](../src/tuning/ab_harness.py) isolates artifacts, schedules
positions, variants and seeds, and reports mean and standard deviation.
Keep both sides in the same execution regime. See the
[design](../todo/ab_harness_priority.md) and [validation rules](validation.md#ab-harness).

For an authorized GPU fleet run, use `python -m src.tuning.launch_ab --spec <spec>`
or [ab-batch.yml](../.github/workflows/ab-batch.yml). Add `--dry-run` to
the launcher to inspect the plan without AWS calls. For an unmerged branch,
build [batch-image.yml](../.github/workflows/batch-image.yml) there first and
verify the image matches the intended commit. The Batch launcher defaults
to unstacked training. Local CUDA A/Bs can default to stacking when the spec
supports it. Check the [GPU rules](stop-rules.md#gpu-execution) and
[Batch validation](validation.md#gpu-and-batch-validation) before comparing.

## Optuna tuning

Both tuners optimize validation PPR fantasy-point RMSE. They still fit raw
stat targets. Keep studies separate by objective and execution regime.

- `python -m src.tuning.tune_lgbm RB` averages across folds and seeds
  (42, 43, 44 by default). [LightGBM tuning](../src/tuning/tune_lgbm.py)
  defaults to `min(os.cpu_count() or 1, 16)` parallel trials. The local
  core pool leases threads per fit. Use `--n-jobs` to override trial count.
- `python -m src.tuning.tune_nn RB` tunes attention sizing, static backbone
  and scheduler. Supported CUDA positions default to 24 stacked seeds.
  Rebaseline winners with the unstacked production trainer before shipping.
  Stacked and production runs cannot be compared seed by seed.
- `python -m src.tuning.tune_nn RB --scope history` varies only
  `attn_max_seq_len` and [per-game token bundles](../src/tuning/attn_history_space.py)
  from `attn_history_stats` for QB/RB/WR/TE. Keep learning rate, attention
  sizing, batch, scheduler and static backbone fixed at `POSITION_CONFIG`.
  Joint tuning previously masked the smaller history effects (#1239).
  [Study storage](../src/tuning/tune_nn_storage.py) separates history and full
  scope. RB, WR and TE use `history_v5_fp_rmse_ppr_v1` and
  `scheduler_v5_fp_rmse_ppr_v1` because corrected reception expectations
  change validation scores. Unaffected positions keep the Torch 2.16 v4
  roots. The Batch launcher checks the selected image revision for matching
  study roots before submission. For older results, pass the complete
  historical version to
  `python -m src.tuning.aggregate_results --search-space-version`.
- Preview Batch tuning without submitting a job with
  `python -m src.tuning.launch_tune --positions RB --scope history --dry-run`.
  Omit `--dry-run` only for an authorized launch.
  [launch_tune](../src/tuning/launch_tune.py) forwards `FF_TUNE_SCOPE` and
  `FF_TUNE_STACKED_SEEDS` through the fixed `--mode=tune` entrypoint.

## Exact result reuse

[ADR-0030](../docs/adr/0030-exact-experiment-result-reuse.md) covers reuse
in the A/B harness and participating analysis commands. A matching full fit
can supply raw predictions and fitted artifacts. Scoring, metrics and cohorts
are recomputed. The result records the original run and separates lookup
time from fit time. Artifact-based analysis matches the pinned model contents
and inference inputs separately.

- Use `--fresh` on supporting CLIs, including `ab_harness` and `launch_ab`,
  or set `FF_FRESH=1` in the executing process to bypass fitted-result reuse.
  Production training, full training benchmarks and fits with callbacks run
  fresh by default. Stacked A/Bs can reuse the complete non-attention
  baseline while fitting attention again.
- **For fresh Batch timings, use both `--fresh` and a new run ID.** Omit
  `--run-id` to let [launch_ab](../src/tuning/launch_ab.py) generate one,
  or supply an unused ID. The [Batch worker](../src/tuning/ab_batch.py)
  checks S3 checkpoints before starting training. Reusing an ID can skip
  completed cells or entire stacked groups even with `--fresh`. Reserve an
  existing ID for resuming or collecting that run.
- The [result store](../src/training/result_store.py) defaults to
  `.cache/results` (`FF_RESULT_CACHE_DIR`). Batch defaults to `S3_BUCKET`.
  Elsewhere S3 requires `FF_RESULT_CACHE_BUCKET`. An empty override disables
  remote reuse. Only use trusted storage for serialized model/Python objects.
