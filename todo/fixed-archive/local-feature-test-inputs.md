### [FIXED] Synthetic feature tests could fetch team statistics

- **Files** changed in [PR #1689](https://github.com/alexanderdfree/Fantasy_Football_ML_AWS/pull/1689)
  include [the QB matrix check](../../tests/shared/test_pipeline_branches.py)
  and [the split workflow check](../../tests/test_refresh_splits_workflow.py).
- **What happened.** Both tests supplied synthetic rows, but the feature builder
  still merged team box scores for each split. On a cold cache the loader could
  request team statistics for every configured season.
- **Fix.** Supply local team statistics and schedules for the QB matrix.
  Disable feature reuse there so every run exercises the merges. Exercise
  the schedule-only path for the missing-column assertion. Keep the real
  feature builder and the original assertions in both tests.
- **Lesson.** When profiling a synthetic test, check each loader that the
  production path calls. A warm local cache can hide network dependencies.
