# ADR-0009: Warm training host

**Status:** Accepted

**Decision.** Retain the single-host EC2 alternative to [Batch fan-out](0013-spot-fan-out-via-aws-batch.md).
The [EC2 workflow](../../.github/workflows/train-ec2.yml) handles automatic
training when `BATCH_ACTIVE` differs from `true`. Confirm a provisioned trainer,
its `EC2_TRAINER_INSTANCE_ID` and bootstrap status before using this path.
The 2026-05-20 estimate of about $8/month while stopped covered EBS only.

The workflow starts the host when necessary, waits for SSM, installs the current
`ff-train` wrapper and runs the selected positions sequentially in one training
command. It pins a compatible [data release](0026-coherent-training-data-releases.md)
and the image digest. The collector checks each position's receipt against the
source, image and run ID before building the serving snapshot.

**Context.** [ADR-0007](0007-ec2-warm-instance-over-batch-sagemaker.md)
chose a warm host for short sequential jobs. Image pulls and provisioning
could take as long as a two-minute training job. The historical hourly
estimates were about $0.53 for g4dn and $0.80 for g6, making idle time
expensive enough to justify automatic shutdown.

**Chosen (composed).**

| Component | Mechanism | Why it matters |
|---|---|---|
| Deep Learning AMI (Ubuntu 22.04, PyTorch) | Bootstrap the g6.xlarge with GPU drivers, Docker, SSM and ECR authentication | Reuse a configured host between runs |
| Cached training layers | User data pre-pulls `ff-training:latest` on first boot. The wrapper pulls the selected digest if absent and verifies the baked SHA. | The cached tag never selects the training revision |
| SSM Run Command | Egress-only security group and IAM-scoped invocation | CI needs no inbound SSH access |
| `ff-train` | Acquire the host-wide training lock for each invocation | Prevent overlapping training on the host |
| [Idle timer](../../infra/ec2/auto-shutdown.timer) | Check every 15 minutes. The [shutdown script](../../infra/ec2/auto-shutdown.sh) defaults to four idle hours and respects the training lock. | Stop compute charges between sessions |
| [CloudWatch configuration](../../infra/ec2/cloudwatch-agent.json) | SSM streams command output to `/ff/training`. The optional agent also ships local log files. | Logs survive the stop/start cycle |

**Historical timings.** The original g4dn/T4 design estimated about 90 seconds
at first boot, 25 seconds on a restart and two seconds to start a cached
container. A six-position sequential run took about 120 minutes. The later
g6/L4 change did not establish an equivalent end-to-end timing.

**Batch comparison (2026-05-20).** The earlier design used explicit image
copies and `.dockerignore` to reduce image size from about 8 GB to 5–6 GB.
Pull-through caching targeted build time. The published SOCI index went unused
on the default AMI, so cold starts measured about 258 seconds against the
60–90 second target. The index step was removed on 2026-06-07. See the
[Batch design](../batch_design.md) and the changelog for the subsequent
image and AMI changes.

**Rejected alternatives.** Reserved capacity implied a longer commitment
than the workload needed. Spot risked interrupting a sequential run, while
an always-on host accumulated idle charges. Lambda lacked the required GPU
and would have reintroduced cold starts.

**References.** [EC2 design](../ec2_design.md),
[instance provisioning](../../infra/ec2/launch-instance.sh),
[bootstrap and wrapper](../../infra/ec2/user-data.sh),
[training image](../../src/batch/Dockerfile.train) and
[build script](../../src/batch/build_and_push.sh).
The original work covered Batch cold starts (`4145257`, `8a50eec`, `ffb3119`),
EC2 integration (`4b96c41`, `deb3cc7`) and SSM polling (`ec5ab17`).

## Changelog

- **2026-06-30** — The 2026-05-20 cold-start snapshot below (SOCI index realized but the snapshotter not consuming on the default Batch AMI `ami-03dd7084ddd63d5d0`; ~258 s) is historical. SOCI was removed 2026-06-07 — it cannot work on ECS-managed EC2 ([batch_design.md](../batch_design.md) §2a). The realized cold-start levers are now the slim cu130 base (§2d) and the warm pre-pulled AMI (ADR-0022).
- **2026-06-22** — EC2 rollback host swapped g4dn.xlarge/T4 → g6.xlarge/L4 (T4 retired from training; the rollback now matches the Batch L4 fleet and the cu130 image). Config/docs only — the path stays disabled (`BATCH_ACTIVE=true`); the live warm instance + `EC2_TRAINER_INSTANCE_ID` are re-provisioned out-of-band when the rollback is next exercised. Note the g6/L4 is sm_89 (sm_80+), so the rollback now runs CUDA-graphed like the Batch fleet (the old T4 stayed eager).
- **2026-06-01** — Corrected the rollback runbook text to match `train-ec2.yml`: one sequential SSM command on the single T4 host, about 120 minutes wall-clock. Documentation-only.
