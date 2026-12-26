### [FIXED] Runtime audit follow-ups for worker devices, A/B inputs, roster IDs and native diagnostics (#1565)

**File(s)** include `tests/test_parallel_train.py`, `.github/workflows/ab-batch.yml`,
`src/scripts/feature_manifest.py`, `src/data/nflcom_loader.py` and the analysis
callers in `src/analysis/{analysis_data_completeness,artifact_eval,cohort_analysis,covariate_shift}.py`.
These changes reconcile the September audit at `7af61481` against `649ae2f5`.

**What** went wrong

- A parallel worker requested CUDA on CPU-only machines. Batch dispatch rejected
  real variant names such as `-opp_def` and `nn_dropout=0`. The manifest review
  command missed reordered features and duplicate layers.
- Missing roster IDs could displace good NFL.com aliases or pass as real matches
  after string conversion. Some joined caches retained those strings.
- The artifact CLI, covariate report and late-week ablation passed ordinary player
  splits to diagnostics for K and DST. The ablation could overwrite local model
  outputs and compare full fantasy points against forecasts of fewer components.

**Fix** and verification

- #1672 restored device autodetection and explicit overrides. Exercise that fix
  in a child process with the shared benchmark scorer stubbed. Dispatch validates
  names and binds each one with `--only=NAME`. The manifest diff reports order
  and multiplicity. Tests cover shell arguments and CLI output.
- Validate identities before roster deduplication and reject stale string-null IDs
  on cache reads. Preserve genuine unmatched rows in the match-rate denominator.
  The NFL.com loader is a data producer, so merging changes the release fingerprint
  and scopes training to all six positions. NFL.com remains excluded from grading.
- Use `read_splits` for regular-season player rows and the native K/DST loaders
  for those positions, including the kicker history binding. Disable
  artifact and report writes during KEEP/CUT runs. Compare shared components
  on matching regular-season player-weeks, separate seasons in weekly rankings,
  and report paired MAE and RMSE without choosing a winner from the KEEP arm.
- Keep main's tuning namespace resolution, provider replay handling and serving
  configuration. Exercise these boundaries with a stubbed Batch collection,
  temporary sealed releases through the merge hooks, and six-position checkpoint
  shape tests. These checks do not establish production forecast performance.

**Scope and evidence**. The [original branch and its audit records](https://github.com/owner/Fantasy_Football_ML_AWS/tree/7af6148193390568a8c832ac165eec06143a3f8c/benchmark_history/audits)
remain available through the remote tag `audit-runtime-correctness-pre-split`.
The historical 36-cell comparison at `e3ed317f` predates the later fixes. The
[development results](../audit-development-20260923/README.md) describe only
their pinned revisions. Count arithmetic (#1613), expectation correction (#1608),
LightGBM sampling (#1606) and receiver history policy (#1607) remain independent.
The two mathematical repairs require technical validation. The two optional
modeling changes retain their selection and owner gates.

For positive reception counts, keep the conditional-error reporting change
with #1608 so it uses the fitted truncated mean while the loss retains the
raw rate. The original audit also changed the conditional mean for gated
Poisson heads in the rejected RB variants D and E. That experiment remains
deferred with its implementation preserved at `7af61481`. The log-rate change
in #1604 concerns ungated Poisson heads.

**Lesson**. Exercise the complete caller handoff. Command-line parsing, cache
reuse, checkpoint loading and split selection can each change the result even
when the underlying model function is correct.
