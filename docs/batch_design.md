# AWS Batch Training Design Doc

[train-batch.yml](../.github/workflows/train-batch.yml) runs scoped training
on Spot hosts after eligible image builds on `main`. Two repository variables
control the automatic path. Check their actual values and the run's selected
image before describing a deployment.

| Setting | When `true` | Otherwise, including unset |
|---|---|---|
| `BATCH_ACTIVE` | Select Batch | Select [warm EC2](ec2_design.md) |
| `BATCH_SPLIT_ACTIVE` | Submit GPU, CPU and merge jobs per position on Batch | Submit one full GPU job per position on Batch |

Manual dispatch of either training workflow bypasses the backend choice.
It requires the full source SHA of an existing image and can publish production
artifacts. See the [operator runbook](../infra/batch/README.md) for setup and
verification, and [training build plans](training-build-plans.md) for exact
data, output and recovery contracts.

## Problem

The warm EC2 implementation runs positions sequentially. Batch lets each
position train independently, with Spot capacity and cold starts determining
how much work overlaps. Scaling compute down between runs avoids keeping a
GPU host running. Storage, logs and queued work have separate lifecycles.
[ADR-0013](adr/0013-spot-fan-out-via-aws-batch.md) records the 2026-05-20
switch and subsequent capacity and timing observations.

## Architecture

```text
batch-image.yml on main → full-SHA image + GPU/CPU revision mappings
            ↓
train-batch.yml → select positions, image revisions and matching data
            ↓
immutable build plan → src.batch.launch --skip-upload
            ↓
per position   full GPU job    OR    nn (GPU) + cpu → merge (CPU)
            ↓
validate complete model → claim receipt → conditional model promotion
            ↓
verify run receipts → publish serving snapshot → append benchmark history
            ↓
ecs_rollout → check readiness
```

### Split GPU/CPU Mode

[ADR-0019](adr/0019-split-batch-training-gpu-nn-cpu-ridge-lgbm.md) defines
the split protocol. Each selected position gets three jobs.

1. `nn` trains the base and attention NNs on the GPU queue.
2. `cpu` trains Ridge and LightGBM on the CPU queue. The core pool leases
   the job's four CPU cores across training stages.
3. `merge` runs on CPU with Batch dependencies on both branches. It validates
   the staged manifests and tarballs, including position, source, branch,
   identity, size and checksum, then combines and smoke-tests the complete
   artifact. Only this job can publish the split result.

The two training branches write under `split-runs/<run_id>/<POS>/{nn,cpu}/`.
A complete six-position run therefore submits 18 jobs in split mode or six
in monolithic mode. The split validation on 2026-06-11 measured zero metric
delta in its recorded comparison. See ADR-0019 for that experiment's scope.

### Data Staging

[refresh-splits.yml](../.github/workflows/refresh-splits.yml) publishes
sealed data releases. The plan pins a release compatible with the selected
image's data producer, including raw inputs, splits and captured provider
responses. Training jobs materialize verified inputs before running a
position's loader. A failed or missing release blocks execution. The merge
job consumes staged outputs instead of retraining on fresh inputs.

## Directory Structure

| Path | Purpose |
|---|---|
| [src/orchestration/build_plan.py](../src/orchestration/build_plan.py) | Bind source, data, revisions, positions, seed and publication intents |
| [src/batch/launch.py](../src/batch/launch.py) | Submit, wait, record job IDs and collect exact outputs |
| [src/batch/train.py](../src/batch/train.py) | Container entrypoint for full and split training |
| [src/batch/benchmark.py](../src/batch/benchmark.py) | Collect remote metrics and write benchmark history |
| [src/batch/run_history.py](../src/batch/run_history.py) | Coordinate history for submitted jobs |
| [src/benchmarking/benchmark.py](../src/benchmarking/benchmark.py) | Local benchmark runner |
| [tests/batch/](../tests/batch/) | Launcher, worker and benchmark tests |

## Data Flow

| Object | Meaning |
|---|---|
| `data/by-producer/<fingerprint>/manifest.json` | Compatible release selected before submission |
| `build-plans/<id>/artifacts/<position>.json` | First accepted, smoke-approved output for the plan and position |
| `models/releases/v3/<POS>/manifest.json` | Versioned model pointers, including the stable model |
| `models/predictions_cache/current.json` | A complete serving generation selected separately from the weights |

CI verifies the plan's exact receipts before building the serving snapshot.
A different run can advance a global pointer. It cannot satisfy a missing
receipt. Standalone publication has a separate request identity and
`models/releases/v3/run-outputs/` receipts. Download-only retrieval without
a selected run can read the latest models, but cannot attribute them to a
particular run. See [ADR-0026](adr/0026-coherent-training-data-releases.md)
and [ADR-0027](adr/0027-versioned-prediction-and-execution-contracts.md).

## Training Container

### Dockerfile

[Dockerfile.train](../src/batch/Dockerfile.train) builds the AMD64 image
from a slim NVIDIA CUDA base, installs dependencies with uv and runs a CPU
import smoke test. It copies the source and requires `TRAIN_GIT_SHA` to
write `.training-source-sha`. The entrypoint is `python -m src.batch.train`.
Runtime variables cannot relabel the baked source. Verify CUDA execution
separately on a GPU.

### Container Environment Variables

| Variable | Purpose |
|---|---|
| `S3_BUCKET`, `S3_DATA_PREFIX` | Required worker bucket and optional data prefix (default `data`) |
| `TRAINING_DATA_DIR`, `MODEL_OUTPUT_DIR` | Default `/opt/ml/input/data/training` and `/opt/ml/model` |
| `FF_BUILD_PLAN_ID`, `FF_REQUIRE_BUILD_PLAN` | CI selects and requires a verified immutable plan |
| `FF_TRAIN_GIT_SHA`, `FF_TRAIN_IMAGE_ID` | Full Git SHA and image reference from the selected definition |
| `FF_DATA_RELEASE`, `FF_DATASET_ID`, `FF_DATA_FORMAT` | Matching release IDs and `data-release-v1` for new plans |
| `LOG_EVERY` | Batch launcher requests per-epoch logging with `1` |
| `REQUIRE_GPU` | Defaults to `1`. Split CPU and merge skip the check. Split NN requires CUDA even for K/DST. |

### Launcher Environment Variables (`src/batch/launch.py`)

| Variable | Description |
|---|---|
| `FF_S3_BUCKET` | Overrides `S3_BUCKET` on the launcher. Set one of the two for remote runs. |
| `FF_BUILD_PLAN_ID` | Select the immutable plan and its matching source and release variables |
| `FF_LEGACY_RUN_ID` | Standalone request ID, mutually exclusive with a plan. Reuse only when retrying the same request. |
| `FF_TRAIN_GIT_SHA` | Full image source SHA. The launcher checks the selected revision against it. |
| `FF_JOB_QUEUE`, `FF_JOB_DEFINITION` | Default `ff-training-queue` and `ff-training-job` |
| `FF_JOB_QUEUE_CPU`, `FF_JOB_DEFINITION_CPU` | Required for split jobs. CI sets `ff-cpu-training-queue` and `ff-training-cpu-job` only in split mode. |
| `FF_JOB_DEFINITION_REVISION`, `FF_JOB_DEFINITION_CPU_REVISION` | GPU and CPU revision numbers for the same image SHA |
| `FF_SPLIT_RUN_ID` | Staging namespace generated if absent in split mode |
| `FF_WAIT_TIMEOUT` | Launcher's wall-clock wait in seconds. Defaults to 10,800, raised to 18,000 in CI. |
| `FF_BATCH_JOB_IDS_FILE`, `FF_BATCH_LIFECYCLE_FILE` | Optional submitted-job and timing records used by CI recovery and reporting |

### Container Dependencies (`src/batch/requirements.txt`)

[pyproject.toml](../pyproject.toml) owns the pins. Regenerate with
`python -m src.packaging.dependencies`. The
[training requirements](../src/batch/requirements.txt) include the CUDA
torch wheel, scientific stack, provider loaders, boto3 and Optuna. Update
the generated file through the dependency tooling. The serving image uses
a separate [dependency set](../requirements-serving.txt).

## Position Pipeline Invocation

The [registry](../src/shared/registry.py) resolves the runner and reads the
position's `POSITION_CONFIG`. QB, RB, WR and TE receive train, validation and
test DataFrames. K and DST load their own inputs from the staged release.
Their `cpu_only` metadata relaxes the full-job GPU assertion. Both still
train an attention NN and use the GPU queue for full jobs in CI.

## Job Submission

[launch.py](../src/batch/launch.py) submits positions concurrently with
`ThreadPoolExecutor`. The launcher validates the selected image and request
before submission. CI uses `--skip-upload` with a plan. Standalone launches
without that flag can publish local data. Keep experiments isolated from the
production `models` prefix.

The launcher polls job status every ten seconds. A wait timeout does not
establish that a job stopped. CI rechecks the recorded job IDs after a failed
wait. Check exact job completion and receipt verification before retrying.
The June 2026 timeouts and history recovery are recorded in ADR-0013.

## Monitoring

| Question | Check |
|---|---|
| Which image ran? | Triggering image SHA, revision mappings and the selected plan. A `workflow_run`'s own head SHA may differ. |
| Is a job queued or running? | `aws batch describe-jobs --jobs "$JOB_ID"` and the matching CloudWatch stream under `/aws/batch/job` |
| Is latency startup or compute? | `[timing] phase=batch_lifecycle` separates `queue_provision` from `run`. ECS pull timestamps isolate the image pull. |
| Which metrics belong to this run? | Receipt-backed `benchmark_metrics.json` and the corresponding `benchmark_history/` record |
| What did the GPU do? | If available, pass the exact artifact's `gpu_profile_<POS>.csv` to `python -m src.scripts.analyze_gpu_profile --csv FILE`. |

## AWS Resources Required

Use [setup.sh](../infra/batch/setup.sh) and the [runbook](../infra/batch/README.md)
for provisioning. The following values describe the repository configuration.
Verify deployed resources, quotas and remaining capacity in the target region.

### ECR Repository

The shared AMD64 training repository is `ff-training`. Create it before the
first push. The workflow expects it to exist.

### IAM Roles

The task uses `BatchTrainingRole` with the [job policy](../infra/batch/iam-job-policy.json).
`ecsInstanceRole` is the host role and instance profile.
`ecsTaskExecutionRole` is shared with serving.

### Compute Environment

| Managed Spot environment | Instance pool | Configured vCPUs |
|---|---|---|
| `ff-gpu-spot` | `g6.xlarge` (L4) and `g5.xlarge` (A10G) | 0–64 |
| `ff-cpu-spot` | `c8a.xlarge` and `m8a.xlarge` | 0–64 |

The GPU environment uses `SPOT_PRICE_CAPACITY_OPTIMIZED`. Both GPU types
belong to one environment. The 2026-06-22 reversal in ADR-0013 explains why
queue ordering failed to provide capacity fallback. The June 11 quota
increase from 24 to 64 vCPUs is historical. Neither a configured ceiling
nor a quota guarantees Spot availability.

### Job Queue

`ff-training-queue` serves full and NN jobs.
`ff-cpu-training-queue` serves CPU and merge jobs in split mode.

### Job Definition

The GPU definition requests four vCPUs, 15,000 MiB and one GPU. The CPU
definition requests four vCPUs and 7,500 MiB. The configured timeout is
1,800 seconds per attempt. Up to three attempts cover host interruptions
(`Host EC2*`) and transient image pulls (`CannotPullContainerError*`).
Application failures exit immediately. Queue time lies outside this limit.

Keep the submission retry override in `launch.py` aligned with the seed
definitions in `setup.sh` and the revision registration in
[batch-image.yml](../.github/workflows/batch-image.yml). CI records the
GPU and CPU revision numbers at `job-def-revisions/<sha>.txt` and
`job-def-revisions/cpu/<sha>.txt`. These mappings prevent concurrent
builds from silently selecting each other's images.

### Build and Push Image

Prefer the image workflow. It builds on eligible `main` pushes or explicit
dispatch. Only `main` builds move `:latest`, and only those builds with
`BATCH_ACTIVE=true` register both production revisions. Branch builds can
supply a full-SHA image for [isolated A/B jobs](adr/0020-batch-gpu-execution-path-for-ab-harness.md).

## Cost

The 2026 design targeted roughly 60% lower compute rates with Spot.
Its estimate of $0.35 for six hosts assumed $0.35/hour and a ten-minute
window based on the 2026-05-21 monolithic run. That run used g4dn hosts
before the move to g6. It excluded CPU branches, retries and retained storage.
Measure actual usage by host and attempt, then include ECR, S3, snapshots
and CloudWatch separately.

## Setup Steps

Follow the [operator checklist](../infra/batch/README.md#first-time-setup)
for provisioning, image registration and verification. The
[build-plan guide](training-build-plans.md) covers data publication and
source ancestry. A seed definition pointing to `:latest` is insufficient for
a production run.

## Rollback

Disable split mode to return Batch to one full GPU job per position. To
change backends, verify the [warm host](../infra/ec2/README.md) first, then
set `BATCH_ACTIVE=false` for the next eligible automatic run. Neither setting
rolls back published models or changes a running job's plan.

## CPU Split Queue

CI sets CPU queue and definition variables only when splitting. Supplying
both on a standalone full launch can send K/DST to the legacy CPU route.
Leave both unset for a monolithic GPU run. Split CPU jobs use
`REQUIRE_GPU=0`, `FF_DEVICE=cpu` and `FF_CPU_BRANCH_CORES=4`. The definition
limits BLAS, OpenMP and LightGBM fallback threads to one and sets
`LOKY_MAX_CPU_COUNT=4`.

## CI/CD

The [image workflow](../.github/workflows/batch-image.yml) filters pushes
by path. The [shared detector](../.github/workflows/_detect-positions.yml)
and [scope rules](../src/scripts/scope_positions.py) separately decide
which positions train. CI can build an image and select no training work.
Batch uses concurrency groups keyed by event and source or dispatch SHA,
with cancellation disabled. Automatic runs also check a success marker.

[Tests](../.github/workflows/tests.yml) have their own shard selection.
[Serving deployment](../.github/workflows/deploy.yml) has separate path
filters, including wiki docs. Both post-training rollout and code deployment
serialize service updates and use the maintenance lease when configured.

## Cold-start optimization (image pull acceleration)

Time the build, queue, pull and training separately. A faster CI build does
not establish faster startup on a new Spot host.

### 2d. Slim CUDA base + pip torch (primary image-size lever, 2026-06-07)

The June 7 design replaced a roughly 3.7 GB compressed conda base with a
roughly 86 MB compressed NVIDIA CUDA base plus the CUDA torch wheel. The
wheel supplies the math libraries. Adding a second cuDNN runtime layer
would duplicate them. The Dockerfile installs Python, headers, g++, OpenMP
and CA certificates explicitly. The June 22 switch from cu126 to cu130
required a new numerical baseline. For current versions, check the
[Dockerfile](../src/batch/Dockerfile.train) and
[generated pins](../src/batch/requirements.txt).

### 2e. Warm pre-pulled custom AMI (cold-start lever, opt-in, 2026-06-22)

[ADR-0022](adr/0022-warm-prepulled-ami-cold-start.md) describes baking the
training image layers into an AL2023 ECS GPU AMI. The [Batch runbook](../infra/batch/README.md)
covers the builder and its permissions. Rebuild when the recommended AMI,
dependency recipe or dependency layers change.

Follow the [AMI operator workflow](../infra/batch/WARM_AMI.md) to verify
fresh hosts and measure ECS pull time separately from full Batch turnaround.
Activation requires three paired cold starts per GPU family, six-position
metric parity, at least 60 seconds median pull savings and no median turnaround
regression. The controller pins a numeric launch-template version for the
GPU environment and records the previous configuration for rollback. Use
that receipt with `warm_ami.py rollback`. Provisioning through `setup.sh`
preserves the attached template and rejects the retired `FF_BATCH_AMI_ID` override.

### 2b. Explicit COPYs in Dockerfile.train

The training build copies its requirements before `COPY src/ src/` to
preserve the dependency layer on application changes. The
[training-specific ignore file](../src/batch/Dockerfile.train.dockerignore)
controls the build context. It includes the source tree and excludes
tests and Python bytecode. The serving build uses a separate context policy.

### 2c. ECR pull-through cache for the base image

CI checks for the `dockerhub` rule and supplies `PULL_THROUGH_PREFIX`
to route the NVIDIA base through ECR when detected. Otherwise the build
uses Docker Hub. Check both the rule and the image build log. This changes
where the **builder** fetches the base. The Batch job pulls the completed
`ff-training` image from ECR in either case.

```bash
aws ecr describe-pull-through-cache-rules \
  --ecr-repository-prefixes dockerhub --region "$AWS_REGION" \
  --query 'pullThroughCacheRules[].ecrRepositoryPrefix' --output text
```

### 2a. SOCI (Seekable OCI) lazy loading

**Removed 2026-06-07.** A direct `ctr` test lazy-loaded in seven seconds
with 9 KiB transferred, while a production K job still paid a 103-second
overlayfs pull. The ECS agent on the tested Batch hosts ignored the
snapshotter. The launch template, UserData installer and CI index publisher
were removed. See the [incident record](../todo/fixed-archive/removed-soci-lazy-loading-never-worked-on-aws-batch-ecs-ec2-unsupported-cad86f95.md)
and [ADR-0013 history](adr/0013-spot-fan-out-via-aws-batch.md#changelog).

The May 21 experiment (Option B) paired version 0.13.0 on host and publisher.
It used a socket wait and a plugin-status wait to address silent fallback
during containerd startup ([issue 190](https://github.com/awslabs/soci-snapshotter/issues/190)).
After PR #295, four of five observed hosts initially appeared to benefit and
one took 131 seconds. The later ECS test above superseded that interpretation.
Option A, a Bottlerocket migration, was rejected because it changed the driver,
agent and debugging environment. Neither option is an activation procedure.

### Build & push

The manual [build_and_push.sh](../src/batch/build_and_push.sh) helper
requires committed source and defaults to the full Git SHA as its tag.
It passes the required build argument and pushes the image. It assumes a
pull-through rule unless `USE_PULL_THROUGH=0` is set. This script does
not register job definitions or publish the workflow revision mappings.

### Cold-start (baseline 2026-05-20 and Option B target)

These observations came from ECS and Batch timestamps on g4dn Spot hosts.
The right column records the abandoned SOCI target.

| Phase | Measured baseline | Historical Option B target |
|---|---|---|
| Spot allocation, boot, registration and claim | ~120 s | ~120 s |
| Image pull | ~122 s | ~5–10 s |
| Container start and entrypoint | ~10 s | ~10 s |
| Total | ~258 s, with a ~365 s outlier | ~135 s |

The early 60–90 second target assumed about 30 seconds for provisioning.
The observed wait already exceeded that target before image pull. Recheck
the current fleet's timestamps for any new comparison.
