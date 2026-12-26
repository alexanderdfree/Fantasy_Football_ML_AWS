### [FIXED] Parallel device override, raw totals and stale serving refreshes

**File(s)**  `src/benchmarking/parallel_train.py`, `src/shared/models.py`,
`src/prediction/historical.py`, `src/artifacts/snapshot_runtime.py`, `src/batch/launch.py` and
`src/scripts/wait_data_release.py`. The baseline was `e7be5987`. Implementation commits included
`29d5d668`, `13551603` and `320a3c19`. See the
regression cases in `tests/test_parallel_train.py`, `tests/test_app_inflight_refresh.py`,
`tests/batch/test_download_artifact_integrity.py` and
`tests/scripts/test_wait_data_release.py`. Comparison retry coverage lives in
`tests/serving/test_comparison_snapshot.py`.

**What**  Running the benchmark with four workers on a CPU-only host
requested CUDA in all six workers. The unused linear-model `predict_total`
also summed unlike raw units. On local inference refresh, a failed replacement
could leave the prior successful snapshot visible or block a later retry.
Unbound Batch downloads had separate candidate selection rules, and selecting
an older image after removing a producer could change the release lookup key.

**Fix**  Let each worker inherit the normal device resolver. Send raw predictions
through position scoring. Share targeted and aggregate refresh logic, invalidate
a failed generation and its comparison together. Keep healthy positions on the
originating worker and retry when the failed position's sentinel advances.
Local inference also retries degraded disk snapshots at startup, without a
sentinel change. Discard their comparison before publishing recovered predictions.
Identified downloads need the matching receipt. Unbound downloads use approved generations.
Benchmark collection verifies the staged metrics before accepting each generation
so missing or unreadable metrics can fall back to the prior approved model.
Retain the old Sleeper input only when the selected Git tree contains it.

**Prediction replay follow-up**  At `eea8ceb5`, an old inference specification
with a scoring adjustment could still trigger a raw sum and an extra adjustment
on a cache hit. `src/analysis/prediction_reuse.py` now follows fresh scoring and
retains the legacy kicker signs. `tests/analysis/test_prediction_reuse.py`
checks the same raw forecasts on a miss and hit for RB, K and DST across
all three scoring formats.

**Lesson**  Verify the actual subprocess environment, the transition from a
healthy snapshot to a failed replacement, and release selection across two
commits. A test of the current generation alone skips these boundaries.
