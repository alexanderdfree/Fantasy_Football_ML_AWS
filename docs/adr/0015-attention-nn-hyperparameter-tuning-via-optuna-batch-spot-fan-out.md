# ADR-0015: Attention-NN hyperparameter tuning via Optuna + Batch Spot fan-out

**Status:** Accepted

**Dependency compatibility (2026-09-10).** Optuna 5.0 enables multivariate TPE
and constant-liar sampling by default. The NN, LightGBM, and attention-knob
tuners explicitly retain `multivariate=False, constant_liar=False` so a
dependency upgrade does not silently change the existing study recipe.

**Decision.** Use one Optuna study per position and submit one GPU job per
selected position through [Batch](0013-spot-fan-out-via-aws-batch.md). The
[launcher](../../src/tuning/launch_tune.py) pins a compatible data release for
the selected image. Loss settings stay outside the search.

| Scope | Positions | Search |
|---|---|---|
| `full` (default) | QB, RB, WR, TE, K, DST | Attention sizing, static backbone, optimizer and scheduler |
| `history` | QB, RB, WR, TE | Sequence length and raw game-token bundles, holding the rest of the production recipe fixed |

**Context.** The original [LightGBM tuner](../../src/tuning/tune_lgbm.py)
used a sequential warm-host budget of roughly 50 five-second trials per
position. Attention trials took 5–10 times longer. The planning estimate of
30 two-minute trials for each of six positions came to six hours in sequence.
The following comparison describes that initial design. Trial concurrency
and seed handling have since changed.

**Options considered.**

| Option | Wall-clock (full retune) | Complexity | Resumes on Spot reclaim? |
|---|---|---|---|
| Hand-tune via `src/{pos}/config.py` edits (status quo) | n/a (per-knob × 6 positions, human-driven) | low | n/a |
| Optuna on the warm-EC2 path like `tune_lgbm.py` | ~6 hr sequential | low | no |
| **Optuna + Batch Spot fan-out, one position per host (chosen)** | ~30–60 min (parallel) | medium | yes (S3 study-DB checkpoint) |
| Ray Tune with distributed sampler | ~30 min (with intra-position parallelism) | high (heavy dep, RDS for shared storage) | yes |
| Per-trial parallelism on one host | n/a — single T4 oversubscribes; trials thrash VRAM | high | n/a |

**Chosen rationale.** Position-level jobs isolate failures and let separate
studies run concurrently. The original fleet fit six four-vCPU jobs in its
24-vCPU quota and ran one trial per GPU. The 2026-05-31 migration moved
the GPU jobs from T4 to L4. Check current capacity before launching. Within a job, the Batch defaults now select the backend and size
the worker pool automatically. On supported Linux L4 and A10G hosts this
uses NVIDIA MPS processes, bounded by available CPUs and container memory.
The thread backend shares one runtime. See [tune_nn.py](../../src/tuning/tune_nn.py)
for the backend and CUDA graph checks.

**Validation objective.** [Training](0002-multi-target-decomposition-with-shared-nn-backbone.md)
and tuning use Full PPR fantasy-point RMSE. Eager trials score the retained
checkpoint with the lowest validation RMSE. Eager studies reject the test-only
`FF_NN_FIXED_EPOCHS` override before loading data or a study. An individual
trial with no finite validation score is pruned. Inconsistent selection
metadata remains an error. Stacked trials minimize
the epoch mean of member RMSEs, each computed over all validation rows.
Hyperband receives the validation score each epoch. LightGBM tuning averages
RMSE across seeds and folds. Keep [search and final selection seasons](0001-temporal-split.md)
separate. Batch defaults to stacked seeds for QB/RB/WR/TE and eager trials
for K/DST. Recheck candidates against an eager production baseline.

**Study identity and restart.** [Storage naming](../../src/tuning/tune_nn_storage.py)
separates full and history objectives, reception expectation, execution
profile and stacked-seed regime. RB, WR and TE use `scheduler_v5_fp_rmse_ppr_v1`
and `history_v5_fp_rmse_ppr_v1`. QB, K and DST retain the applicable v4
namespaces. Keep legacy RB, WR and TE studies available for explicit historical
reads. Their completed trials used the previous reception expectation and
cannot count toward a corrected study's budget.
A Batch job checkpoints SQLite to
`s3://{bucket}/tune_nn/{version}/{pos}/study.db`. Thread mode uploads after
each trial. In MPS mode the parent uploads periodically and at completion.
The SIGTERM handler attempts a final upload. A retry restores the available
checkpoint and counts completed trials toward the requested budget.
Uncheckpointed work can be lost.

**Rejected alternatives and revisions.**

- **Loss configuration.** Loss weights and scales are coupled. The original
  Huber rule used `2.0/δ`, and the post-#870 MSE yardage convention uses
  `1/δ`. Sampling those independently yields inconsistent combinations.
  Even deriving weights after sampling deltas adds too many dimensions for
  the original trial budget. Use [explicit variants](../../src/tuning/ablate_rb_gate.py)
  and follow the [modeling stop rules](../../agent-guides/stop-rules.md#modeling-and-features).
- **Ray Tune and shared PostgreSQL.** Batch already distributes positions.
  SQLite checkpoints avoided another framework and the cost and operational
  complexity of a shared database.
- **Sequential warm EC2.** The six-position NN estimate was too slow.
  LightGBM has its own CPU trial and core-leasing policy.
- **Scheduler choice.** The initial design excluded `scheduler_type` because
  each family needs distinct parameters. The full scope now samples
  `onecycle` or `cosine_warm_restarts` with matching attention-specific
  overrides. History scope leaves the scheduler fixed.

**Consequence.** The [retuning workflow](../../.github/workflows/retune-nn-batch.yml)
runs only on manual dispatch. Its position matrix continues after individual
failures. If input parsing succeeded, aggregation runs even after a failed
position and collects available S3 results. Check each position's job before
using the recommendations. The workflow reuses the training image with
`--mode=tune`. It neither deploys models nor commits benchmark history.

**References.** [Container dispatch](../../src/batch/train.py),
[epoch callbacks](../../src/shared/training.py),
[attention pipeline](../../src/shared/pipeline.py),
[Batch retries and polling](../../src/batch/launch.py) and
[result aggregation](../../src/tuning/aggregate_results.py).
PR #269 introduced the tuner, epoch callback and pre-PR content check.
PR #272 added Batch fan-out, checkpointing and the workflow. Extending
`run(config=...)` to K/DST completed full-scope support.

## Changelog

- 2026-12-26 · Keep test-only fixed epochs out of persistent eager studies
  and isolate divergent trials without discarding other results (#1695).

- **2026-12-26** — Start separate full and history studies for the corrected
  reception expectation in RB, WR and TE (#1608). The selection objective
  remains validation PPR RMSE. Local and Batch runs resolve study names by
  position, as does result collection.

- 2026-12-26 · Score eager [NN trials](../../src/tuning/tune_nn.py) by the
  retained checkpoint's validation PPR RMSE. Preserve the stacked objective
  and the separation of eager and stacked studies.

- **2026-12-26** — Bump both NN study roots to v4 for Torch 2.16 and CUDA
  13.2. Preserve v3 databases and results. Completed trials on the previous
  runtime do not consume the new budget. Search parameters, objective and
  execution suffixes stay unchanged (PR #1685).

- **2026-09-18** — Tuning objective is validation PPR fantasy-point RMSE for the eager, stacked and history scopes (`tune_nn` forces `nn_selection_metric="fantasy_rmse_ppr"` per trial and the trainer's `epoch_callback` now reports the selection score; `tune_lgbm` averages fold/seed PPR RMSE with `selection_metric="fantasy_rmse_ppr"` in `lgbm_ppr_rmse_v1*` studies). NN studies move to `scheduler_v3_fp_rmse_ppr_v1*` / `history_v3_fp_rmse_ppr_v1*` (#1614's `scheduler_v3` / `history_v3` isolation roots plus this objective suffix); the `scheduler_v2*`, `scheduler_v3*`, `history_v2*`, `history_v3*` and `lgbm_seedavg_v1*` studies are orphaned, not migrated. `retune-nn-batch.yml` now aggregates the per-position namespaces `launch_tune` actually submits (`aggregate_results --batch-cuda-graph`, #1614's `resolve_batch_storage_versions`); it previously hard-coded `scheduler_v2_mps[_graph]`, which the stacked (`_ens24x30`) and full-graph (`_graphfull`) submit defaults never wrote. Production `POSITION_CONFIG` selectors are unchanged (ADR-0002, 2026-09-18). Ported from PR #1568.
- **2026-09-10** — Upgrade Optuna to 5.0.0 while preserving the previous
  TPE sampler settings explicitly at all three production construction sites.
- **2026-07-04** — Rejected loss-config bullet era-scoped post-#870 (`2.0/δ` stated as at-decision-time; `1/δ` for the MSE yards heads since the Huber→MSE switch). Docs-only audit sweep (#1407, PR #1461).
- **2026-06-11** — **Spot G+VT quota raised 24 → 64 vCPU** (ADR-0013 changelog has the infra detail). The "sized for six g6.xlarge exactly" framing above is now historical: the fleet can run up to 16 hosts, so a tune fan-out no longer starves a concurrent train run (or vice versa). The "Reconsider Ray Tune if the quota grows past one host per position" trigger is now formally met — but per-trial distribution is still launch-bound on host CPU, not quota (see [todo/gpu_launch_bound_levers.md](../../todo/gpu_launch_bound_levers.md)), so position-level fan-out remains the right shape; revisit only if per-position trial counts grow past what one host clears in a workday.
- **2026-06-10** — Study storage namespace now keys off the trainer's *actual* CUDA-graph capture decision (`cuda_graph_enabled()` in [src/shared/utils.py](../../src/shared/utils.py)) instead of raw `FF_CUDA_GRAPH` env-truthiness, which the 2026-06-05 autodetect cutover (ADR-0017) demoted to a force-OFF override — post-cutover an unset env on sm_80+ trains graphed (was mislabeled eager, so PR #1120's `scheduler_v2_graph` namespace was never selected on the box it was built for) and `FF_CUDA_GRAPH=1` on a T4 trains eager (was mislabeled graphed). PR #1120 completed the backend×capture namespace matrix (`scheduler_v2`, `scheduler_v2_graph`, `scheduler_v2_mps`, `scheduler_v2_mps_graph`); this change makes `tune_nn.main()` select within it correctly and records the same decision in the run log + results provenance. The Batch launcher's submit-side prediction is unchanged — it injects `FF_CUDA_GRAPH` explicitly as the same bool, and the tune CEs are all sm_80+.
- **2026-06-01** — Added the issue #720 attention-knob experiment runner in [src/tuning/attn_knob_experiments.py](../../src/tuning/attn_knob_experiments.py): a test-MAE fANOVA path over eight attention-only knobs and a 12-run Plackett-Burman main-effects screen, both operator-triggered and history-recorded under tuning artifacts. This is tuner-only research tooling; no production `POSITION_CONFIG`, model, feature, target, or loss path changes.
- **2026-05-20** — D15 added: attention-NN hyperparameter tuning via Optuna + Batch Spot fan-out (one g4dn.xlarge per position, mirrors D13). New `--mode={train,tune}` dispatch flag on [src/batch/train.py](../../src/batch/train.py) so the existing training container handles both jobs without a second image or job definition. `_S3Checkpoint` round-trips the SQLite study DB so Spot interruptions resume on Batch's retry. Trial objective reads `min(result["attn_history"]["val_loss"])` — val-only, no test contamination. K/DST's `run()` gained a `config=` kwarg (preserves existing callers via default `None`); K still injects its runtime-only `attn_history_builder_fn` closure on top so the nested attention path keeps working under the tuner. Pre-PR hook gained a content-inspector (`is_additive_and_safe`) so additive-only diffs to `src/shared/{pipeline,training}.py` skip the benchmark-freshness gate. PR arc: #269 (MVP tuner + hook), #272 (Batch fan-out), this PR (K/DST extension + ADR).
