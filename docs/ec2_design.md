# EC2 24/7 Training Design Doc

The warm EC2 trainer is the **rollback path**. The repository variable
`BATCH_ACTIVE` selects [Batch](batch_design.md) when set to `true` and EC2
otherwise. Verify the variable, host and current image before relying on it.
“24/7” describes the original design. The host can stop between runs.

For setup, verification and shutdown see the [EC2 runbook](../infra/ec2/README.md).
[ADR-0007](adr/0007-ec2-warm-instance-over-batch-sagemaker.md) and
[ADR-0009](adr/0009-warm-training-host.md) explain the original decision.
[ADR-0013](adr/0013-spot-fan-out-via-aws-batch.md) records the switch to Spot
fan-out on 2026-05-20.

## Problem

In the original design, starting a fresh Batch host could take 3–5 minutes
for a GPU training step of about two minutes. A warm host reuses image layers
and runs scoped updates quickly, at the expense of processing positions
sequentially. The idle timer limits running time between pushes.

## Architecture

```text
Eligible main push → batch-image.yml → ff-training:<full-source-sha>
                         ↓ successful workflow_run
                   train-ec2.yml ← manual dispatch with image_sha
                         ↓
             Select positions, resolve image digest,
             pin compatible data and register source
                         ↓
             Start host → SSM online → bootstrap check
                         ↓
             Install ff-train → one sequential SSM command
                         ↓
             Check each receipt → append benchmark history
                         ↓
             Publish serving snapshot → verify ECS rollout
```

<a id="directory-structure-new"></a>

## Directory structure

| Component | Responsibility |
|---|---|
| [launch-instance.sh](../infra/ec2/launch-instance.sh) | Quota check, host resources, bootstrap assets and launch |
| [user-data.sh](../infra/ec2/user-data.sh) | First boot, Docker, scratch storage, logs, timer and the `ff-train` template |
| [ec2_wrapper.py](../src/scripts/ec2_wrapper.py) | Validate and refresh the same wrapper atomically on existing hosts |
| [train-ec2.yml](../.github/workflows/train-ec2.yml) | Coordinate SSM, verify outputs, publish history and predictions, and roll the service |
| [auto-shutdown.sh](../infra/ec2/auto-shutdown.sh) | Check activity and the training lock every 15 minutes via the systemd timer |

## Data Flow

EC2 uses the same [sealed data release](adr/0026-coherent-training-data-releases.md)
as Batch for a given selection. The workflow selects a release compatible with
the image's data-producing sources before starting the instance. It passes
matching `FF_DATA_RELEASE`, `FF_DATASET_ID` and `FF_DATA_FORMAT=data-release-v1`.
The container verifies and installs raw inputs and splits for that release,
including the inputs for K and DST. Treat `/opt/ff/scratch` as disposable.

EC2 uses an explicit `FF_LEGACY_RUN_ID` of
`ec2:<workflow-run-id>:<attempt>` in place of a Batch build plan. The name
“legacy” refers to the request protocol. The release remains pinned.
Per-position run receipts under `models/releases/v3/run-outputs/` identify the
approved objects. The stable model pointer at
`models/releases/v3/<POS>/manifest.json` and the published serving snapshot at
`models/predictions_cache/current.json` have separate lifecycles. See
[training and publication identities](training-build-plans.md).

## Training Container

[Dockerfile.train](../src/batch/Dockerfile.train) bakes the full Git SHA into
the shared training image. [Image resolution](../src/scripts/resolve_training_image.py)
turns the selected full-SHA ECR tag into an immutable digest. `ff-train`
checks the source and publication protocol, then runs the digest-pinned
image with `--gpus all`. It forwards the image identity, source SHA, release and
request ID. The bootstrap may pre-pull `:latest` to warm layers. Training never
selects that mutable tag.

## Instance Spec

The launch script selects an Ubuntu 22.04 Deep Learning GPU PyTorch AMI and a
`g6.xlarge` with one L4. The design moved from `g4dn.xlarge`/T4 on 2026-06-22.
It requests an encrypted 100 GB gp3 root volume with deletion on termination,
termination protection and IMDSv2 with hop limit 2.

The egress-only security group uses SSM for management. First boot binds a
scratch directory from `/opt/dlami/nvme` when mounted. Verify the actual mount
after a stop/start. The timer checks the training lock and the last activity
timestamp, then schedules a stop after more than four idle hours by default.

## IAM

The `ff-training-ec2-profile` instance profile uses `ff-training-ec2-role`.
[launch-instance.sh](../infra/ec2/launch-instance.sh) attaches
`AmazonSSMManagedInstanceCore` and `CloudWatchAgentServerPolicy`. The
[inline workload policy](../infra/ec2/iam-instance-policy.json) covers S3
object access and listing for the training bucket, ECR authentication and
pulls from `ff-training`, and CloudWatch Logs for `/ff/training`. It grants no
ECR push or Batch administration permissions.

## CI: .github/workflows/train-ec2.yml

1. On a successful [training image build](../.github/workflows/batch-image.yml)
   on `main`, the [shared detector](../.github/workflows/_detect-positions.yml)
   diffs the image commit against its first parent.
   [scope_positions.py](../src/scripts/scope_positions.py) owns the mapping.
   An empty scope skips training. Manual dispatch bypasses the backend selection
   gate, requires `image_sha` and accepts `positions` and `seed`. Empty
   positions on dispatch mean all six.
2. Resolve the digest, check `EC2_TRAINER_INSTANCE_ID`, wait up to one hour
   for matching data, and register source ancestry. Start the instance, wait
   for SSM to report `Online` and verify `/opt/ff/config/bootstrap-complete`.
3. Refresh the wrapper and run all selected positions sequentially in one SSM
   command. The command and manual status poll each allow 7,800 seconds.
   The ordinary short waiter is used for the bootstrap probe and wrapper installation. Inspect Actions
   and `/ff/training` for logs. The workflow uses the `train-ec2` concurrency
   group with cancellation enabled and attempts to cancel the remote command
   on failure or cancellation. Check its status before retrying.
4. Verify the selected digest and download each checksum-verified receipt's
   artifact. A recent modification time cannot identify this run. Append the
   EC2 benchmark to `benchmark_history/` and mirror it to S3 before the new
   service tasks start. The history push retries up to three times.
5. Build the serving snapshot with the same identities and `FF_BUILD_POSITIONS`
   for the trained subset. The serialized `ecs_rollout` job advances the
   verified release, using the maintenance lease when configured. Check that
   job separately even if the benchmark commit already exists.

## Cost

The June 2026 design estimated about $78/month for active weeks and $8/month
for a stopped host. It assumed $0.8048/hour for on-demand compute in
`us-east-1` (about $587/month continuously or $70/month for four hours on
five days per week), a 100 GB gp3 volume, and small log and management costs.
Check the actual host, usage, retained volumes and current rates before budgeting.

## Setup Steps

See the [EC2 operator runbook](../infra/ec2/README.md#first-time-setup).

<a id="rollback-now-the-default-direction"></a>

## Route automatic training back to EC2

Confirm the host, instance ID, SSM access, source image and compatible release.
Setting `BATCH_ACTIVE=false` routes the next eligible automatic training run to
EC2. The setting alone provisions nothing and starts no job. A deliberate
manual dispatch can exercise either backend independently and can publish
models, history and serving artifacts.

## Reactivating Batch image-sync

Both backends share the image build. Only `main` builds with
`BATCH_ACTIVE=true` register new Batch GPU and CPU job-definition revisions.
After switching back, verify the selected image's revision mappings before
submitting jobs. An image built while EC2 was selected can exist without
matching Batch revisions. See the [Batch runbook](../infra/batch/README.md).
