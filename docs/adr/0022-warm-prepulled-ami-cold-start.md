# ADR-0022: Warm Pre-pulled GPU AMI For Batch Cold-Start

**Status:** Accepted
**Date:** 2026-06-22
**Supersedes:** none
**Related:** ADR-0013 (Spot fan-out via AWS Batch), ADR-0019 (split Batch training)

## Context

The June 2026 measurements below motivated this decision; they are not current
canary results. Production training runs on AWS Batch GPU Spot hosts (g6/L4, g5/A10G). The
attention NN is launch-bound, but the *production wall-clock* is
orchestration-bound, not GPU-bound: the ~1-min GPU step sits inside a ~258 s
cold-start — ~120 s Spot provisioning (a fixed G-family floor) + **~122 s
training-image pull** + ~10 s container start — plus Spot queue latency. The
image pull is the single largest *controllable* chunk, re-paid on every fresh
Spot host.

SOCI lazy-loading (the prior attempt at this) was removed 2026-06-07 because the
ECS agent ignores the snapshotter on ECS-managed EC2 — SOCI-on-ECS is
Fargate-only, and Fargate has no GPU (see ADR-0013 changelog, §2a of
[batch_design.md](../batch_design.md)). Its `ff-batch-lt` launch template +
`infra/batch/userdata.sh` daemon were deleted. The CE has paid the full pull
since.

The W0 instrumentation (`src/batch/launch.py`, `[timing] phase=batch_lifecycle`)
now decomposes each job's wall-clock into `queue_provision` (submit→RUNNING,
including the pull) vs `run` (training), giving a live baseline this lever is
measured against.

## Decision

Add an **opt-in** warm pre-pulled custom AMI:

- `infra/batch/build-warm-ami.sh <ecr-image-uri[:tag]>` builds an AMI **from**
  the latest ECS-GPU-optimized AMI (same NVIDIA driver + ECS agent + Docker
  lineage) with the training image's layers pre-pulled into the container store,
  via SSM Run Command on a short-lived CPU builder. `--dry-run` prints the
  plan. A completed bake emits the new AMI id and manifest.
- Follow the [operator workflow](../../infra/batch/WARM_AMI.md) for paired
  measurements and activation. The controller pins a numeric launch-template
  version for the GPU environment, preserving all other template settings.
  It records the previous version or stock configuration for rollback.
- `setup.sh` leaves the launch template alone. It rejects the retired
  `FF_BATCH_AMI_ID` override before contacting AWS.

Rebuild when the recommended source AMI or dependency layers change. A change
limited to application code can reuse cached dependencies.

## Consequences

- A faster image pull can come with slower training on a newly booted host.
  Require separate paired execution, pipeline and end-to-end timings on each
  GPU family. The [September smoke evidence](../../todo/validation/warm-ami-2026-09.json)
  illustrates this risk and remains ineligible for activation.
- The intended change adds cached layers without changing training code or
  numerical settings. A new source AMI can still change driver/runtime behavior;
  require the measured correctness gate before activation.
- Keep the candidate AMI, numeric template and activation receipt for recovery.
  Only the GPU environment changes. The c8a CPU fleet is untouched.
- The controller checks the GPU torch and common dependency layers. CPU-only
  torch changes leave the GPU recipe unchanged.

## Rejected Alternatives

- **SOCI lazy-loading.** Removed 2026-06-07 — ECS agent ignores the snapshotter
  on ECS-managed EC2 (Fargate-only). This is the reason a warm AMI (no
  snapshotter) is the surviving lever.
- **`imageId` directly in `computeResources`.** Simpler, but on AWS's deprecation
  path for ECS-on-EC2 and gives no home for version pinning; the launch template
  is the supported, future-proof path and matches the prior-art reconcile.
- **Always-on warm pool (`minvCpus > 0`).** A running host can avoid provisioning
  and pulling an image. It also incurs idle GPU Spot cost between runs.
- **Bottlerocket GPU AMI.** Changes OS family (driver baking, agent
  customization, debugging surface); higher risk than baking layers onto the
  existing AL2023 ECS-GPU lineage.

## Changelog

- 2026-12-26 · Bind bakes to the GPU digest and split dependency manifests.
  Also require no median increase in first-job execution or pipeline time
  for either GPU family. The [full Spot trial](../../todo/validation/aws-resources-2026-12-26.md#warm-image)
  reproduced slower execution on both families despite shorter pulls. Keep
  stock hosts. The measured candidate is ineligible for activation.

- 2026-12-25 · Make the measured controller the sole activation path, require
  runtime and artifact evidence for every position, and verify cleanup job
  ownership before termination (PR #1633).

- 2026-09-24 · Align baking with AL2023, pin source/image inputs, remove builder
  state, record dependency identity, and add a measured canary/activation/rollback
  controller. Require three paired cold starts per L4/A10G family, six-position
  metric parity, 60-second median image-pull savings and no median total-time
  regression. Pin the selected launch-template version and preserve fleet
  capacity/network settings. Operational steps: [warm AMI guide](../../infra/batch/WARM_AMI.md).

- 2026-06-22 · Initial decision: opt-in warm pre-pulled GPU AMI
  (`build-warm-ami.sh` + `FF_BATCH_AMI_ID` launch-template wiring in
  `setup.sh`), default-unset/no-op, GPU-CE-scoped. Capability added; live
  activation is a separate gated step.
