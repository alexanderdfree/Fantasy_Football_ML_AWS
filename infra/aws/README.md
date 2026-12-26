# AWS serving infrastructure

This directory provisions the dashboard's ECS Fargate service, Application Load
Balancer (ALB) and ACM certificate. The ARM64 service reads published predictions
from S3. Training runs separately on [Batch](../batch/README.md) or
[EC2](../ec2/README.md). See the [publication contract](../../docs/training-build-plans.md)
and [scheduled maintenance](../maintenance/README.md) for the artifact producers.

## One-time setup

Use the [project Python environment](../../SETUP.md#install), AWS CLI v2,
Docker with buildx and jq. Confirm the account, region, default VPC with public
subnets and access to the existing artifact bucket. Export `S3_BUCKET` with
the bucket name only and configure the matching `S3_BUCKET` repository secret
for GitHub Actions. Bootstrap uses the local value for both the serving role
policy and the task definition. Run from the repository root. Set `DOMAIN`
and `DNS_ZONE` to the real application host and zone. The defaults
`fantasy.example.com` and `example.com` are placeholders.

### Prepare approved models and a serving generation

[bootstrap.sh](bootstrap.sh) checks **both** prerequisites before changing
infrastructure. A newly trained system may already have both.

1. Verify approved artifacts for all six positions. If a position has never
   been published, use training or run `bash infra/aws/seed_s3_models.sh` from
   the matching source checkout with validated local weights under
   `src/<position>/outputs/models/`. Each seed needs `benchmark_metrics.json`
   with the matching `git_sha` and must pass the model smoke test. Seeding
   initializes missing manifests only. Existing manifests must pass
   verification. Weights are outside Git.
2. Verify a complete serving snapshot. If missing, publish a compatible data
   release first, then build the snapshot offline in a dedicated checkout.
   The builder replaces local data, model and cache files. Use real directories
   for `data/raw` and `data/splits` and pin the matching release ID. The seeder
   alone never publishes predictions.

These read-only S3 checks mirror the bootstrap preflight. They validate the
model objects and complete snapshot files. Bootstrap registers the task
template directly, without binding it to a specific data release or generation.

```bash
export AWS_REGION=us-east-1
bash infra/aws/seed_s3_models.sh --verify-only
python -m src.artifacts.serving_snapshot wait \
  --bucket "$S3_BUCKET" --prefix models --timeout 0
```

To publish a missing generation with approved models, set `RELEASE_ID` to the
verified canonical data release in a clean environment without a previous run's
plan or request variables.

```bash
FF_MODEL_S3_BUCKET="$S3_BUCKET" FF_MODEL_S3_PREFIX=models \
  FF_DATA_RELEASE="${RELEASE_ID:?set the data release ID}" FF_DEVICE=cpu \
  FF_ALLOW_RUNTIME_INFERENCE=1 python -m src.prediction.build_snapshot
```

### Provide the serving image and create the service

Create the `fantasy-predictor` ECR repository if absent. Use an existing
compatible ARM64 image via `IMAGE_TAG`, or push an initial image from the
matching checkout. The default bootstrap tag is `bootstrap`.

```bash
ACCOUNT_ID=$(aws sts get-caller-identity --query Account --output text)
REGISTRY="$ACCOUNT_ID.dkr.ecr.$AWS_REGION.amazonaws.com"
aws ecr get-login-password --region "$AWS_REGION" \
  | docker login --username AWS --password-stdin "$REGISTRY"
docker buildx build --platform linux/arm64 --provenance=false \
  -t "$REGISTRY/fantasy-predictor:${IMAGE_TAG:-bootstrap}" --push .
```

Bootstrap uses `BENCHMARK_REPO_SLUG`, then `GITHUB_REPOSITORY`, then a GitHub
`origin` remote for the wiki, support and training-run links. Set
`BENCHMARK_REPO_SLUG=owner/repository` explicitly for a checkout without a
GitHub remote. Use the actual owner and repository name.

Run `bash infra/aws/bootstrap.sh` once the checks pass and the image exists.
Follow the ACM validation instructions, then create the application CNAME from
the requested subdomain to the ALB DNS name printed at the end. Resource IDs
are saved in the ignored `infra/aws/.env.out`. Confirm HTTPS and a 200 response
from `/ready`.

**Complete the first deployment.** Run a compatible [code deployment](../../.github/workflows/deploy.yml)
after bootstrap. Its `serving_snapshot wait --bind-data` step pins the release
to the rendered task. Check the running task definition for `FF_DATA_RELEASE`,
`FF_DATA_PRODUCER_SHA256` and `FF_SERVING_SNAPSHOT_GENERATION`. Verify that
the values match the selected release, producer and snapshot. Without these
pins, [data advancement](../../src/scripts/advance_data_release.py) waits for
the first compatible code deployment.

Rerunning bootstrap on an existing service reconciles IAM and deploys the
unpinned template again, removing any previous pins. Use the deployment
workflow for routine updates. If bootstrap must be repeated, restore and
verify the pins through that workflow before relying on subsequent rollouts.

## Ongoing

- [deploy.yml](../../.github/workflows/deploy.yml) handles eligible pushes to
  `main` (including bundled wiki documents) and manual dispatch. It builds a
  source-tagged ARM64 image, composes the task definition from the live service
  and repository settings, and checks the compatible serving generation before
  rolling out. The task renderer sets `BENCHMARK_REPO_SLUG` from
  `github.repository` on every deploy. Verify the running task's value and
  follow a source link from **Project → Project wiki → Project Overview**.
  The rollout verifies the new revision and container. A `/warm`
  probe is advisory. Use `/ready` for readiness.
- After training, CI verifies the run's exact artifacts, publishes a complete
  generation under `models/predictions_cache/current.json` and runs
  the [shared rollout job](../../.github/workflows/_rollout.yml) for Batch and EC2.
  A new weight manifest alone cannot update an artifact-only
  worker (`FF_ALLOW_RUNTIME_INFERENCE=0`). See
  [ADR-0027](../../docs/adr/0027-versioned-prediction-and-execution-contracts.md).
- [Live forecasts](../../.github/workflows/refresh-upcoming-week.yml) follow a
  separate publication and polling path. Check the
  [maintenance cutover settings](../maintenance/README.md#production-cutover)
  before deciding which publisher owns a refresh.

## Compare serving task sizes

The [two-zone Fargate Spot trial](../../todo/validation/aws-resources-2026-12-26.md#serving)
compares warm reads, refreshes and worker replacement separately. Account for
the first serialization on each worker and generation when sizing a task.

The default remains 2 vCPU and 8 GiB per task. Compare smaller candidates with
the [offline capacity diagnostic](../../src/analysis/serving_capacity.py)
before a production change. Use a local Linux Docker engine with cgroup v2
and `memory.peak`, preferably native ARM64, and a locally built serving image.
Supply two directories containing `current.json` and `generations/` from
different verified, production-sized serving generations of the **same**
data release. The diagnostic stages private copies and never mounts the inputs.

```bash
docker build -t fantasy-serving:capacity .
python -m src.analysis.serving_capacity --image fantasy-serving:capacity \
  --cache "$FIRST_CACHE" --refresh-cache "$SECOND_CACHE" --clients 4 \
  --requests-per-path 100 > /tmp/serving-capacity.jsonl
```

The diagnostic runs one fresh two-worker task at a time. The client has its
own CPU and memory budget and shares the task's isolated loopback network.
Each JSON line identifies the image, generations and size. Compare memory
peaks, throughput and per-route p95/p99 under concurrent reads, a snapshot
change and a graceful worker reload. The report separates Docker startup
through worker creation from the client's readiness and warm probes. A
transition wave overlaps refresh, then the second half of measured requests
must return the new snapshot. Failed checks exit nonzero. The test
exercises local hydration and excludes S3 transfers, ALB and Fargate startup.
Validate each candidate against representative peak traffic and real refreshes
in an isolated environment before promoting it.

To select a tested size, set repository variable `FF_SERVING_TASK_SIZE` to
`1vCPU-4GiB`, `1vCPU-2GiB` or `0.5vCPU-2GiB` and run the normal code deployment.
Invalid values fail before task registration. Clear the variable and redeploy
to return to the template, or select `2vCPU-8GiB`. Size selection preserves
the service's replica count. Data-only advances inherit the running size and
rollbacks restore the prior task revision. Bootstrap uses the template.

## Cost control

[teardown.sh](teardown.sh) takes the service offline. It removes the service,
listeners, ALB and target group, and attempts to remove their security groups.
Check for groups still in use. The cluster, IAM roles, ECR repository, certificate
and log group remain. Verify storage, logging and independent training or
maintenance charges separately. The April 2026 estimates of about $54/month
running and $0.10/month after teardown described the original deployment only.

## Files

| File | Purpose |
|---|---|
| `bootstrap.sh` | Reconcile infrastructure and deploy a task revision |
| `teardown.sh` | Cost-control delete of ALB + service + SGs |
| `seed_s3_models.sh` | Verify approved model manifests or initialize missing ones from local outputs |
| `enable_bucket_versioning.sh` | Enable S3 bucket versioning on the artifacts bucket (operator-run once, idempotent) so a buggy GC prune or console misclick can be recovered. |
| `task-definition.json` | ECS task def template (ARM64 Fargate, 2 vCPU / 8 GB, `/ready` check, artifact-only runtime). Bootstrap fills the account, region, image, repository slug and model bucket. |
| `task-role-policy.json` | Read model/serving generations and benchmark history; scoped listing and prior-version recovery for the upcoming artifact |
| `task-trust-policy.json` | Trust policy letting ECS tasks assume both the execution and task roles |
| `.env.out` | Resource IDs from the last bootstrap run (gitignored) |

Prior-version recovery requires S3 versioning, `GetObjectVersion` for only
`models/predictions_cache/upcoming_week.json`, and `ListBucketVersions` with that
exact prefix. Bootstrap replaces `__S3_BUCKET__` in `task-role-policy.json`
before applying these statements.
Deploy does not reconcile IAM: apply those statements before rolling out recovery
(or use bootstrap for full infrastructure reconciliation). The task remains a
read-only consumer and cannot publish prediction caches.
