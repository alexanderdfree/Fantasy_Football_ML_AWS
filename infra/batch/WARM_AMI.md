# Pre-pulled AMI operator workflow

The bake pins an available x86_64 AL2023 ECS GPU source AMI and an ECR image
digest. It disables ECS on the temporary builder, pulls the image, verifies its
layers, removes registry credentials and builder registration state, then
snapshots the stopped host. The builder is terminated on success or failure.
The default CPU builder pulls the GPU image. Both training images can share
a source SHA, so the bake accepts only the `ff-training` repository and the
controller verifies the GPU digest for that SHA.
Before launching the builder, the script checks that the supplied registry
matches the configured account's canonical ECR repository URI in this region.
The manifest stays ineligible until the AMI is available and tagged. The
`check` command verifies the live source and candidate images, tags and
GPU digest before comparing the current base image and dependency layers.

```sh
export S3_BUCKET="${S3_BUCKET:?set the training bucket}"
FF_WARM_AMI_BUILDER_TYPE=m7a.large FF_WARM_AMI_MANIFEST=bake.json \
  bash infra/batch/build-warm-ami.sh ACCOUNT.dkr.ecr.us-east-1.amazonaws.com/ff-training:FULL_SHA
python infra/batch/warm_ami.py check --input bake.json
python infra/batch/warm_ami.py canary --input bake.json --output smoke.json --smoke
python infra/batch/warm_ami.py canary --input bake.json --output canary.json
python infra/batch/warm_ami.py assess --input canary.json
python infra/batch/warm_ami.py activate --input canary.json --output activation.json
python infra/batch/warm_ami.py rollback --input activation.json --output rollback.json
```

`warm-ami.yml` provides these operations as a dispatch-only workflow. Each run
keeps its evidence and operator log in private S3 under
`experiments/warm-ami/control/<workflow-run>-<attempt>/`. The Actions summary
contains the operation status and recovery prefix. Do not attach the raw
receipts to public artifacts. Supply the preceding manifest, canary or activation
JSON object key for the next operation. The workflow uses the configured
`S3_BUCKET` secret and accepts keys under its controller prefix only.
Canaries checkpoint their controller state to
S3 before creating or submitting work. A local operator can enable the same
recovery journal with `--checkpoint-prefix experiments/warm-ami/control/<id>`.

Branch builds intentionally skip production job registration. For a local
branch canary, add `--template-revision N` to pin the worker settings of an
active `ff-training-job:N`. The workflow accepts the same number as
`template_revision` and the full measured commit as `image_sha`.
The controller records that exact template and
registers only a temporary canary definition with the verified branch GPU
digest. It never writes a production revision mapping. Without this option,
canaries require a source revision mapping for the measured executable.

The temporary definition retains numerical settings, CPU thread limits
and worker resources while replacing production data and publication
coordinates. The workflow forwards the same graph and local cache switches
as `train-batch.yml`. Local operators should match those settings when
invoking the controller. Each successful job must report the expected
effective configuration through Batch. The report stores a fingerprint
instead of the worker environment. Activation checks it against the current
image's pinned production revision and workflow overrides. A changed worker
configuration or missing fingerprint requires a new trial.

For a code-only change, `canary --image-sha FULL_SHA` can test a later
application revision on the existing AMI. The controller verifies the baked
digest and tags, the recommended base AMI, both source recipes and every ECR
layer except the final application and source stamp layers. A mismatch
requires a new bake. The report keeps `bake` unchanged and records the
separately pinned `execution` digest and source SHA for both arms. Release
selection, registration and receipts use the measured executable. Activation
rechecks that binding and current fleet freshness.

Canaries create temporary **Spot** environments and queues derived from the
current GPU fleet's network, instance role and launch-template settings. Each
arm is capped at one 4-vCPU instance, with zero minimum capacity. Stock and warm
arms use the same source AMI lineage, image digest, sealed data and seed. An RB
job runs first on a new host; additional jobs compare all six positions over
three pairs on each of L4 (`g6.xlarge`) and A10G (`g5.xlarge`). The ordinary
training launcher and checksum-verified artifact receipts remain in use.
Models are published only under the canary's experiment prefix.

The controller records ECS `pullStartedAt`/`pullStoppedAt`, EC2 instance/AMI
identity, Batch queue-plus-provision time, container startup, execution and total
turnaround. These are distinct measurements: queue time is not image-pull time.
See the [ECS Task API](https://docs.aws.amazon.com/AmazonECS/latest/APIReference/API_Task.html).
Activation requires all of the following on each GPU family:

- Three successful paired cold starts, each on a distinct host.
- A successful job for each measured position on the expected AMI and GPU,
  with matching position, source revision and data release in the receipt.
- Matching model and cohort metrics within small floating-point tolerance,
  with finite, nonnegative MAE and RMSE on every raw target and the total
  for each model. All six positions must be represented.
- At least 60 seconds of median paired image-pull savings. For the first RB
  job on each cold host, the median paired savings must also be nonnegative
  for each of total turnaround, Batch execution and the training pipeline.
- Matching current dependency recipe and ECR dependency-layer digests.

The one-pair smoke validates infrastructure, timing availability and RB
metric parity. It cannot authorize activation. `--smoke-instance g5.xlarge` selects A10G for this bounded
check; the full gate still requires both GPU families. A missing dataset, insufficient Spot capacity, missing
timing evidence or failed metric comparison leaves the current fleet unchanged.
Use `--data-release` for an explicit compatible private release when current
main has no published matching producer snapshot. Both automatic and explicit
selection require the exact producer fingerprint and matching individual file
hashes before allocation. Never relabel old inputs.

The [September smoke](../../todo/validation/warm-ami-2026-09.json) saw a
shorter pull but slower pipeline on A10G before Spot reclamation. To
investigate, compare each cold/warm pair's `jobs.RB.lifecycle` with
`jobs.RB.metrics.phase_seconds` in the canary file. Use `jobs.RB.log_stream`
in the Batch log group to compare the `batch_resources` CPU, memory and disk
counters on images with that instrumentation. Execution includes process
startup and upload. The pipeline is a subset. Do not add those timings.
An incomplete or slower run cannot justify a switch.

The [December full trial](../../todo/validation/aws-resources-2026-12-26.md#warm-image)
saved about 69 seconds of pull time but added 28–38 seconds to median paired
turnaround. Keep the stock image. This measurement used the cohort contract
before #1683. It cannot qualify an activation under the expanded contract.
A separate initialization pilot also showed
why a launch-template field alone cannot establish the effective disk setting.
The Batch-generated template omitted the requested rate and the attached
volume used default initialization. The controller leaves volume settings alone.

Remove the retired `FF_BATCH_AMI_ID` override from setup invocations. Use the
controller for activation and retain the original activation receipt for rollback.
Activation requires an idle valid fleet, creates a numeric launch-template
version that preserves existing settings, and changes only its AMI selection.
The controller checks the non-image template settings against the measured
canary and rejects competing `computeResources.imageId` or
`ec2Configuration[].imageIdOverride` values before and after activation.
Repeat the canary after a template change. Every configured instance type
must have passing paired measurements. An untested GPU type or a family
wildcard blocks activation.
It preserves purchase mode, minimum/maximum capacity, instance types and network
settings. If the active template uses `$Latest`, the controller creates a separate
template to preserve the prior selection until the update.
After saving the receipt the controller rechecks fleet identity, capacity,
the selected launch template and idleness immediately before submitting an
update. This cannot reserve the fleet against a concurrent submission.
The controller refuses policies that terminate jobs on infrastructure updates.
It keeps the fleet's timeout and verifies the resulting policy. Rollback
uses the timeout from the original activation receipt. An omitted timeout
uses the [AWS Batch default of 30 minutes](https://docs.aws.amazon.com/batch/latest/APIReference/API_UpdatePolicy.html).

If a rollout leaves Batch `INVALID`, use `rollback` with the original
activation receipt written before the update. On an idle fleet the
controller verifies the environment, cluster, candidate AMI and pinned
template revision against the receipt. It disables placement, restores
the previous template, waits for `VALID` and re-enables placement only if
the original fleet was enabled. A mismatch or running job blocks recovery.
If the controller stops after the previous template is already restored,
inspect the saved rollback and original activation receipts. Check the
live fleet and cluster ARNs, numeric template or stock selection, absence
of AMI overrides, resource membership, zero running tasks and `VALID` status.
If everything matches and the original fleet was enabled, an operator can
restore placement with an enable-only update to that environment and verify
`ENABLED` and `VALID`. A fresh rollback will deliberately refuse a different
active template.
For other causes, inspect the status reason and follow
[AWS Batch recovery guidance](https://docs.aws.amazon.com/batch/latest/userguide/invalid_compute_environment.html).

Canary cleanup checks ownership tags before terminating its unfinished jobs or
deleting its queues, environments and launch templates. Its temporary job
definition survives between pairs. Both final cleanup and explicit recovery
check the active definition's family and run tags before deregistering it.
Cleanup continues across independent arms, checkpoints each success and
reports all failures. If teardown fails or the runner is interrupted,
download the latest state and retry the remaining work.

```sh
python infra/batch/warm_ami.py cleanup --input canary.json
```

Keep the previous AMI while the candidate is in service so rollback remains
available. `check` compares dependency layers rather than only application
source. Code-only image rebuilds can reuse the baked dependencies. Changes to
the GPU torch and common pins, the base image or the Docker dependency layers
require a new bake and canary.
No scheduled rebuild or permanent warm pool is enabled by this workflow.
