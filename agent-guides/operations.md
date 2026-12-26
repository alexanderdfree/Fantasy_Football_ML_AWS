# CI, serving and infrastructure operations

<a id="ci-training"></a>

## CI & training

### Test scope and missing checks

[Run Tests](../.github/workflows/tests.yml) uses `uv.lock`, `Makefile` static
quality gates (`ruff`, `zizmor`, `actionlint`, `shellcheck`, `hadolint`,
`cfn-lint`, `deptry`, `vulture`, `ty`, and
[doc checks](../scripts/maintenance/check_docs.py)), and pytest with
per-position, serving and shared shards combining `.coverage.*` into one
Codecov upload with rolling duration weights. [Codecov](../codecov.yml) owns
the 80% component targets and diagnostic CLI exclusions.
[scope_positions.py](../src/scripts/scope_positions.py) computes **separate**
test, local benchmark and retraining scopes. Keep its
[contract tests](../tests/scripts/test_scope_positions.py) in sync.

- A documentation-only diff can have an empty test matrix. The workflow's
  detection and lint jobs still run. Recognized agent configuration and
  provider hooks select `shared`. Any unclassified non-documentation path
  selects every shard, even in a mixed diff. Keep this allowlist narrow.
- PRs changing the Batch Dockerfile, its ignore file or its requirements
  also build the training image on native Linux AMD64. This checks imports
  without publishing an image. Actual GPU execution still requires Batch.
- If **no checks** appear after a push, inspect
  `gh pr view <N> --json mergeStateStatus`. GitHub skips pull-request runs
  while a PR is `DIRTY`. Resolve conflicts and follow the
  [worktree and rebase rules](delivery.md#worktree-workflow) (#1602).
- If a mergeable PR loses `Run Tests` after rapid force-pushes, closing and
  reopening the PR can retrigger it (#83). The documented silent-stop
  exception requires local `pytest` before an otherwise authorized squash
  merge. Keep [all other gates](delivery.md#pr-and-merge-gates), including
  review and any pending or failing checks. Never use `--admin`. If branch
  protection still blocks the merge, the owner decides.

### Private deployment configuration

Set the Actions repository secret `S3_BUCKET` to the existing artifact bucket
name, without a URI scheme or prefix. Training, publishing and refresh jobs
read it from the environment. Callers of [the rollout workflow](../.github/workflows/_rollout.yml)
must forward the secret. Batch setup and image publishing check bucket access
with `HeadBucket` before changing the job role or publishing an image. The
operator and build role need `s3:ListBucket` on that bucket.
Use the same name locally for provisioning or pass
the bucket explicitly to an operator CLI. Scope it to the command when local
tuning should stay offline. [Batch launchers](../docs/batch_design.md#launcher-environment-variables-srcbatchlaunchpy)
also accept `FF_S3_BUCKET`. Local benchmark uploads and [agent memory transfers](../SETUP.md#sync-agent-auto-memory-across-machines-owner-only)
require separate opt-ins.

Keep deployment identifiers, workstation paths and private job references out
of public evidence. Retain measurements and content hashes. Label redacted
copies and distinguish their checksums from those of the remote originals.

### From source to a training run

1. Check retraining scope. Most shared pipeline edits affect all six
   positions. Changes confined to a position package select that position.
   Keep read-only diagnostics in [src/analysis](../src/analysis) and import
   shared helpers there. A reusable predicate can be integrated separately
   when production behavior needs to change.
2. [batch-image.yml](../.github/workflows/batch-image.yml) builds the training
   image. On successful automatic builds, `BATCH_ACTIVE=true` selects
   [Batch](../.github/workflows/train-batch.yml). Otherwise the
   [EC2 rollback workflow](../.github/workflows/train-ec2.yml) is eligible.
   Manual dispatch is the explicit emergency path around backend selection.
   Check live variables and job conditions before reporting which path ran.
3. `BATCH_SPLIT_ACTIVE=true` separates GPU NN and CPU Ridge/LightGBM jobs.
   Only the merge publishes the combined result. Unset selects monolithic
   Batch. Follow [ADR-0019](../docs/adr/0019-split-batch-training-gpu-nn-cpu-ridge-lgbm.md#decision)
   and the [build-plan runbook](../docs/training-build-plans.md). Bind the
   image and source, data release and publication intent before training.
   Branches and retries must agree on those identities.
4. For `workflow_run`, match the upstream `github.event.workflow_run.head_sha`.
   The run's own `headSha` can be a later `main` commit. Look for
   `append Batch benchmark run <sha7>` on `origin/main`, then check the full
   source SHA, output receipts and rollout separately. A history entry alone
   cannot establish which model is serving.

### Project facts & infrastructure

- [Batch setup](../infra/batch/setup.sh) configures one diversified GPU
  compute environment. Queue ordering cannot resolve Spot starvation in a
  healthy environment. Verify instance types, quotas and capacity limits
  before sizing a run. [ADR-0013](../docs/adr/0013-spot-fan-out-via-aws-batch.md#changelog)
  records the two-environment reversal and dated measurements. See the
  [Batch](../docs/batch_design.md) and [EC2](../docs/ec2_design.md) runbooks.
- Current setup avoids custom UserData. If reintroduced, Batch requires MIME
  multipart. A raw shell script can leave the environment `INVALID`. Recovery
  requires republishing corrected data, disabling the environment, updating
  it and enabling it again.
- Keep separate local layer-cache archives for training (AMD64) and serving
  (ARM64). An exact primary-key hit skips cache export and move because
  Actions would discard the updated archive. Misses and fallback restores
  still export to one backend. Preserve image builds, source-SHA validation
  and runtime smoke checks on both paths. Native timing rejected per-layer
  GHA uploads. Layer archives do not preserve `uv` cache mounts. Check for
  read-only storage when the budget is exhausted, isolate benchmark caches
  and remove them afterwards.
- Use the [platform policy](platform.md#device-and-dtype-policy) for wheel,
  hardware and dtype compatibility.
- [ADR-0032](../docs/adr/0032-declarative-foundation-oidc-and-runtime-packaging.md)
  and the [infra foundation guide](../infra/README.md) cover the declarative
  `ff-access` / `ff-foundation` CloudFormation stacks
  ([templates.py](../infra/foundation/templates.py),
  [manage.py](../infra/foundation/manage.py),
  [infrastructure.yml](../.github/workflows/infrastructure.yml)), zero-downtime
  GitHub OIDC cutover (`AWS_OIDC_*_ROLE_ARN` / `AWS_OIDC_ROLE_ARN` with static
  key fallback), digest-pinned Dockerfiles and opt-in decoupled runtime bundles
  (`FF_DEPENDENCY_RUNTIME_ACTIVE=true`, [images.lock.json](../infra/images.lock.json),
  [image-promote.yml](../.github/workflows/image-promote.yml)), and warm-AMI
  cost/expiry guardrails ([plan.py](../infra/warm_ami/plan.py),
  [deadline.py](../infra/warm_ami/deadline.py)).

## Serving and publication

Keep three identities distinct.

| Published object | Verification |
|---|---|
| Training data | [ADR-0026](../docs/adr/0026-coherent-training-data-releases.md) seals raw inputs and splits together. Verify the release and producer fingerprint. Keep historical inputs read-only and live writes in the overlay. |
| Model release | Check the selected position manifest, smoke outcome and immutable output receipt. A completed fit can differ from the approved selection. |
| Serving generation | Under the configured model prefix, `predictions_cache/current.json` selects an immutable manifest and four verified files. Preserve the complete snapshot and its model references. Loose files and the former `cache.tar.gz` cannot substitute. |

[ADR-0027](../docs/adr/0027-versioned-prediction-and-execution-contracts.md#artifact-and-serving-release-lifecycle)
governs the rollout. Build the complete compatible generation outside serving.
[deploy.yml](../.github/workflows/deploy.yml) verifies the source before ECS
mutation. Preserve post-training `ecs_rollout`. Polling weights cannot safely
reload architecture changes ([staleness incident](../todo/fixed-archive/fixed-attention-nn-mae-rmse-missing-for-qb-rb-wr-te-in-the-comparison-model-5a0bb8e1.md)).
Production artifact-only mode hydrates snapshots without loading models.
Local runtime inference persists revocations across workers.

- **Liveness.** [`/health`](../src/serving/routes.py) returns 200 during a
  cold start or useful partial service. An affirmative shared or position
  failure with no loaded positions returns 503. Sanitize public errors.
  Successful base-data retry or valid hydration clears the shared failure.
- **Readiness.** `/ready` requires a hydrated snapshot and returns 503 while
  warming. [Deployment](../src/artifacts/deployment.py) uses
  `/health?readiness=1` during mixed-version rollout, verifies the exact new
  revision, image and container, then switches to `/ready`. Require 200 in
  both phases and restore prior settings on failure.

### Scheduled maintenance

With `SERVICE_URL` set to the public HTTPS origin, the GitHub refresh checks
that the public endpoint has installed the exact publication. The separate
[freshness check](../.github/workflows/check-upcoming-week.yml) checks input
age, model availability, overdue inactive lists and started rows. It runs
quarter-hourly on game days and hourly on Tuesday and Wednesday during
September through January while GitHub owns refreshes. A failed check turns
the workflow red. To reproduce without publishing, run
`python -m src.maintenance.check_public` with the same environment variable.

For upcoming source warnings, compare `sources` with `data_quality` on
`/api/upcoming_week`. A pending roof issue retains model defaults until an
explicit announcement. Verify the matched event link before treating it as a
provider outage. A kicker note identifies the first listing on corroborating
charts. Official inactive lists govern exclusions. Contract coverage separates
deferred first-year signings from missing players. See
[ADR-0018](../docs/adr/0018-live-upcoming-week-predictions-espn.md).

[ADR-0028](../docs/adr/0028-scheduled-data-maintenance.md) and the
[runbook](../infra/maintenance/README.md) cover two Step Functions Standard
workflows for daily/intraday inference and Thursday corrections. Schedules
default to disabled with shadow output. Verify live stack mode, coordination
and cutover variables before attributing publication to AWS. The automatic
[maintenance image build](../.github/workflows/maintenance-image.yml) follows
a successful serving deployment and updates an installed runtime. Initial
installation is explicit.

### NFL roster releases

Check [ADR-0031](../docs/adr/0031-versioned-nfl-rosters.md) for the S3 layout,
permissions, rollout and replay steps. `FF_ROSTER_MODE` defaults to `off`.
Deploy the serving flag separately from the publisher. Compare the forecast's
`roster_release_id` with the published release for that run. A later roster-only
refresh can legitimately move `/api/rosters` ahead of the forecast.

## 2026 season tracker

[Season accuracy](../.github/workflows/season-accuracy.yml) builds all three
scoring formats on relevant main pushes, manual runs on main, and daily at
12:43 UTC during the season through January 2027. Late results and scoring
corrections enter on the next successful refresh. The job needs the same
bucket secret, region and AWS credentials as the upcoming-week publisher.
It lists versions and reads specific versions of
`models/predictions_cache/upcoming_week.json`. Only `--publish` writes to S3,
and only to `models/predictions_cache/season_accuracy_2026.json`.
The build uses CI runner time, version listing and read requests, transfer
and one aggregate object per publication. Retain the original versions.

The [reader](../src/serving/season_accuracy.py) refreshes on request after
60 seconds. Check `as_of` and `refresh_failed` on `/api/season_accuracy`.
The historical dashboard generation header identifies a different artifact.
On a failed update, compare the [local audit](../SETUP.md#2026-season-tracker)
with the previous publication. A changed forecast digest, fewer matched rows
in a graded game or a stale concurrent write blocks replacement. Verify the
version history and source coverage before retrying. Preserve any previous
good report while investigating.

## Dashboard history

- **Project → Training runs** needs benchmark JSON mirrored to S3.
  [`upload_history`](../src/benchmarking/benchmark.py) reads
  `FF_MODEL_S3_BUCKET` and `FF_MODEL_S3_PREFIX`. Use `--no-sync` to skip
  the upload while keeping local outputs. CI requires a successful upload.
  Keep this helper out of
  `src/shared/` to avoid retraining all positions.
- For notable model releases, tuning waves or fleet retrains, update the
  [owner-curated changelog](../src/serving/release_changelog.json) from the
  corresponding [benchmark run](../benchmark_history). Include `version`,
  ISO `date`, `family`, `model`, `title`, `summary` and `rmse`. Add `mae`,
  `r2` and `pr` when available. Use `prev_rmse` and `prev_mae` only for
  comparable scores of the same metric. Keep older MAE-only releases intact.
  [Timeline tests](../tests/test_app_timeline.py)
  check the schema. `/api/timeline` provides this log to **Project → Release
  notes** and computes comparisons for **Accuracy → Weekly accuracy**.

## Interpreting diagnostics

Raw split `fantasy_points` supports skill-position label analysis only
(QB/RB/WR/TE). K is near zero and DST absent in the
[original analysis](../src/analysis/late_week_effect_findings.md). Use
post-pipeline `result["test_df"]` for K/DST and the
[comparison rules](validation.md#evaluation-cohorts) for cross-source scoring.

The #623 return-from-absence analysis found overprediction after at least two
weeks away. Check RMSE, MAE and signed bias. Attention tied the plain NN on
returners and LightGBM showed no reliable robustness advantage in that run.
[Positional encoding](../src/shared/neural_net.py) uses slot indices, which
alone do not encode elapsed weeks. Recheck current effects with the
[`injury_return` cohort](../src/analysis/cohort_analysis.py).
