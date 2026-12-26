# ff-training AWS Batch + Spot

[train-batch.yml](../../.github/workflows/train-batch.yml) sends each selected
position to an AWS Batch GPU Spot pool, optionally splitting CPU work onto a
second queue. See the [Batch design](../../docs/batch_design.md) for the job
graph and the [publication guide](../../docs/training-build-plans.md) for
data releases, build plans and output verification.

## First-time setup

Install Python 3 and use AWS CLI v2 and the GitHub CLI with the intended account and region.
[Job definitions](../../src/batch/job_definition.py) share the same CPU limits,
thread caps and retry policy during setup, image builds and job submission.
Check `AWS_REGION` against the repository variable and local CLI configuration.
The script defaults to `us-east-1`. Provisioning can modify existing resources.

1. Export `S3_BUCKET` with the existing artifact bucket name. Setup scopes
   the Batch job role to that bucket. Configure the matching `S3_BUCKET`
   repository secret for GitHub Actions. Create the `ff-training` ECR repository
   before the first [image build](../../.github/workflows/batch-image.yml).
2. Check the default VPC and at least two eligible default subnets per pool.
   [setup.sh](setup.sh) checks for **64 vCPUs each** in the GPU G/VT Spot
   and Standard Spot quotas. Confirm available capacity separately.
3. With the required IAM, EC2, Batch and logging permissions, run
   `bash infra/batch/setup.sh`. Reruns can update policies, queue routing and
   compute environments, including temporary disable/enable cycles. Inspect
   in-flight work before reconciliation.
4. Verify resources below. The initial job definitions reference `:latest`.
   To obtain production revisions, run a `main` image build with
   `BATCH_ACTIVE=true`. It registers both definitions and saves revision
   mappings by full source SHA. Check the training scope first because a
   successful image workflow on `main` can trigger automatic training.
5. Verify a [compatible data release](../../docs/training-build-plans.md)
   exists for the selected image before dispatching training.

| Resource | Repository configuration |
|---|---|
| Job role | `BatchTrainingRole` |
| EC2 role and instance profile | `ecsInstanceRole` |
| Execution role, shared with serving | `ecsTaskExecutionRole` |
| Security group | `ff-batch-sg`, egress only |
| GPU environment | `ff-gpu-spot`, one diversified `g6.xlarge` + `g5.xlarge` pool |
| GPU queue and definition | `ff-training-queue`, `ff-training-job` |
| CPU environment | `ff-cpu-spot`, `c8a.xlarge` + `m8a.xlarge` |
| CPU queue and definition | `ff-cpu-training-queue`, `ff-training-cpu-job` |
| CloudWatch log group | `/aws/batch/job`, seven-day retention |

## Cold-start optimization

The 2026-05-20 baseline was about 258 seconds on a cold host, including
roughly 122 seconds of image pull. Check actual pull timestamps separately
from queue and training times. See the [design measurements](../../docs/batch_design.md)
and [ADR-0013](../../docs/adr/0013-spot-fan-out-via-aws-batch.md).

### ECR pull-through cache (one-time, after `setup.sh`)

The optional `dockerhub` rule changes where CI retrieves the NVIDIA base.
Check for a configured rule in the build region and confirm the log reports
that the base image was routed through ECR.

```bash
aws ecr describe-pull-through-cache-rules \
  --ecr-repository-prefixes dockerhub --region "${AWS_REGION:?set the build region}" \
  --query 'pullThroughCacheRules[].ecrRepositoryPrefix'
```

Without a detected rule, the workflow pulls the base directly from Docker
Hub. For a configured cache, check the CI identity's permissions on
`repository/dockerhub/*`, including `ecr:BatchImportUpstreamImage`,
`ecr:CreateRepository`, `ecr:BatchCheckLayerAvailability`,
`ecr:GetDownloadUrlForLayer` and `ecr:BatchGetImage`. Batch hosts pull the
finished training image from ECR in either case.

### Warm pre-pulled AMI (opt-in — the active cold-start lever, ADR-0022)

[ADR-0022](../../docs/adr/0022-warm-prepulled-ami-cold-start.md) describes
an optional custom GPU machine image with the training layers pre-pulled.
The [builder](build-warm-ami.sh) resolves the ECS GPU AMI **even during a
dry run**. The dry run reads the SSM parameter and prints the plan without
launching a builder.

```bash
bash infra/batch/build-warm-ami.sh "${IMAGE_URI:?set a trusted training image URI}" --dry-run
```

For an authorized bake, use the same command without `--dry-run`. The
builder launches a temporary instance, pulls the image through SSM, stops
the host and creates an AMI. Its profile (default `ecsInstanceRole`) needs
ECR pull and `AmazonSSMManagedInstanceCore`. Verify the builder terminated
and record the AMI, source image, snapshots and previous launch template.
Base-layer changes such as new CUDA or torch pins justify a fresh bake.
Application changes alone can reuse cached base layers.

To attach the selected AMI, run
`FF_BATCH_AMI_ID="${AMI_ID:?set the verified AMI ID}" bash infra/batch/setup.sh`.
The `ff-warm-ami-lt` version applies to the GPU environment only.
Leaving the variable unset preserves the existing attachment. Check the
next fresh host's `pullStartedAt` and `pullStoppedAt` against the Batch
lifecycle ledger before reporting an improvement.

For rollback, restore the recorded template or explicitly detach it if the
environment originally had none. Confirm the environment is idle, disable
`ff-gpu-spot`, apply the intended launch-template update and re-enable it,
waiting for `VALID` between changes. Verify the resulting template and AMI
on a fresh host. Plain `setup.sh` does not detach a template.

### SOCI snapshotter — ⚠️ REMOVED 2026-06-07 (did not work on Batch)

The tested ECS-managed EC2 hosts ignored the SOCI snapshotter. The old
`ff-batch-lt` template, UserData installer and CI index publisher were
removed. The [incident record](../../todo/fixed-archive/removed-soci-lazy-loading-never-worked-on-aws-batch-ecs-ec2-unsupported-cad86f95.md)
and [design history](../../docs/batch_design.md) retain the experiment
and failure evidence.

## Verification

Check both compute environments and queues. Expect two entries in each
response, all `ENABLED` and `VALID`. Verify GPU diversification in the same
environment and check which launch template, if any, is attached.

```bash
aws batch describe-compute-environments \
  --compute-environments ff-gpu-spot ff-cpu-spot \
  --query 'computeEnvironments[].[computeEnvironmentName,state,status,computeResources.instanceTypes,computeResources.launchTemplate]'
aws batch describe-job-queues --job-queues ff-training-queue ff-cpu-training-queue \
  --query 'jobQueues[].[jobQueueName,state,status,computeEnvironmentOrder]'
```

Preview job structure locally with the [project environment](../../SETUP.md#install).
These dry runs avoid submission and do not validate live image or data pins.

```bash
python -m src.batch.launch --dry-run --positions K --seed 42
FF_JOB_QUEUE_CPU=ff-cpu-training-queue FF_JOB_DEFINITION_CPU=ff-training-cpu-job \
  python -m src.batch.launch --dry-run --positions K --seed 42 --split
```

For a real workflow, set `IMAGE_SHA` to the full 40-character Git SHA of
an already-built training image with registered revisions. Check the GPU
mapping first. Include `--split` in the resolution check if the repository
has `BATCH_SPLIT_ACTIVE=true` to check the CPU revision too.

```bash
python -m src.scripts.resolve_training_image batch --sha "${IMAGE_SHA:?set the built image source SHA}"
```

**Manual dispatch bypasses backend selection, incurs compute charges and
can publish production models, history and predictions and roll ECS.**
Start with one position when that publication is intended.

```bash
gh workflow run train-batch.yml --ref main -f positions=K -f seed=42 \
  -f image_sha="${IMAGE_SHA:?set the built image source SHA}"
```

Check the selected plan, exact job IDs and successful receipt for each
position. A split run must finish both training branches and the merge.
Verify the benchmark history entry, published serving generation and
`ecs_rollout` before judging the result. If the launcher times out, check
the original job IDs before resubmitting. A full six-position run may
queue for capacity even when all resources are healthy.

## Switch the active trainer

| Repository variable | Automatic behavior |
|---|---|
| `BATCH_ACTIVE=true` | Select Batch on an eligible successful image build on `main` |
| `BATCH_ACTIVE=false` or unset | Select [warm EC2](../ec2/README.md) |
| `BATCH_SPLIT_ACTIVE=true` | Submit GPU NN, CPU Ridge/LightGBM and CPU merge jobs per position on Batch |
| `BATCH_SPLIT_ACTIVE=false` or unset | Run one full GPU job per position on Batch |

Check the target backend first. Use `gh variable set BATCH_ACTIVE --body true`
to select Batch or `gh variable set BATCH_ACTIVE --body false` to select EC2.
Neither change creates resources or starts training by itself. For EC2, check
the host and `EC2_TRAINER_INSTANCE_ID`. For Batch, verify the matching
revision mappings after the next image build.

## Cost

Both compute environments have a configured minimum of zero vCPUs. Check
actual usage, retries, CPU branches and retained resources such as ECR
layers, S3 objects, logs and AMI snapshots. The 2026-05-21 g4dn baseline
was about $0.16 for a full run. The later $0.35 g6 estimate used six
hosts for ten minutes each. Neither figure estimates a current invoice.

## Teardown

[teardown.sh](teardown.sh) is destructive. Check for active jobs and other
users of the instance role and profile before running
`bash infra/batch/teardown.sh`. It deregisters job definitions, deletes
queues and environments, and attempts to remove the legacy SOCI template,
security group, instance profile and Batch-specific roles. Verify the
result, including resources that were still in use.

The script preserves the shared execution role, service-linked roles,
ECR repository, pull-through rule and log group. It does not remove the
warm AMI, its snapshots or the `ff-warm-ami-lt` template.

## What lives where

| File | Purpose |
|---|---|
| [setup.sh](setup.sh) | Provision and reconcile the two pools, IAM, queues and initial definitions |
| [build-warm-ami.sh](build-warm-ami.sh) | Optional custom GPU AMI builder |
| [teardown.sh](teardown.sh) | Remove the Batch resources described above |
| [Job trust](iam-trust-policy-job.json), [instance trust](iam-trust-policy-instance.json) | ECS task and EC2 host role trust |
| [iam-job-policy.json](iam-job-policy.json) | Training bucket, ECR and log permissions |

## Why Batch + Spot, not warm EC2

Independent jobs let positions overlap when Spot capacity is available.
The warm EC2 workflow runs them sequentially on one host. The original
choice and subsequent measurements are in
[ADR-0013](../../docs/adr/0013-spot-fan-out-via-aws-batch.md). The separate
CPU branches and merge-only publication rule are in
[ADR-0019](../../docs/adr/0019-split-batch-training-gpu-nn-cpu-ridge-lgbm.md).
