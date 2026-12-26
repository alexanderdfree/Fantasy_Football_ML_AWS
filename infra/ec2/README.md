# ff-training EC2 trainer

The warm EC2 trainer is the fallback for [Batch](../batch/README.md).
[train-ec2.yml](../../.github/workflows/train-ec2.yml) wakes an on-demand
`g6.xlarge` (L4), runs selected positions sequentially and publishes verified
artifacts. Check the live host, image and repository variables before relying
on this route. See the [EC2 design](../../docs/ec2_design.md) for the data,
image and rollout contracts.

## First-time setup

Use AWS CLI v2 and the GitHub CLI with the intended account and region.
Export `S3_BUCKET` with the existing training bucket name and configure the
matching `S3_BUCKET` repository secret for GitHub Actions. The launch script
uses the local value for companion files, the role policy and first-boot user data.
[launch-instance.sh](launch-instance.sh) needs a default VPC, the training
bucket, access to IAM, EC2, Secrets Manager, S3 and CloudWatch Logs, and
at least four on-demand G-instance vCPUs. On an existing host, setup checks
the current bucket grant with `iam:GetRolePolicy` before uploading files or
changing IAM. To switch buckets, migrate the [installed wrapper](../../docs/ec2_design.md)
and its policy together. Rerunning bootstrap alone cannot change first-boot
configuration. Check that the returned instance is the intended trainer
before setting its ID.

```bash
bash infra/ec2/launch-instance.sh
```

Record the selected host in the `EC2_TRAINER_INSTANCE_ID` repository secret. Keep `BATCH_ACTIVE`
unchanged for a manual verification. Set it to `false` only when switching
future automatic training to EC2.

```bash
printf '%s' "${INSTANCE_ID:?set the verified trainer ID}" | gh secret set EC2_TRAINER_INSTANCE_ID
```

## Verification

Use the same AWS CLI region and `INSTANCE_ID` as setup. Check SSM reachability,
then inspect the bootstrap marker, GPU, scratch mount and timer in the SSM session.

```bash
aws ssm describe-instance-information \
  --filters "Key=InstanceIds,Values=$INSTANCE_ID" \
  --query 'InstanceInformationList[0].PingStatus'
```

After the status is `Online`, run `aws ssm start-session --target "$INSTANCE_ID"`.
On the host, check the following.

```bash
cat /opt/ff/config/bootstrap-complete
nvidia-smi
findmnt -T /opt/ff/scratch
systemctl is-active ff-auto-shutdown.timer
```

For a single-position CI run, set `IMAGE_SHA` to the full 40-character Git
SHA of an existing compatible training image. **Manual dispatch can start the
host, publish production models and predictions, append benchmark history and
roll ECS even when Batch is selected.** Check for other running EC2 jobs
before dispatch. This workflow cancels superseded runs.

```bash
gh workflow run train-ec2.yml --ref main -f positions=K -f seed=42 \
  -f image_sha="${IMAGE_SHA:?set the built image source SHA}"
```

CI resolves the tag to a digest, pins a compatible release, registers the
source, updates the host wrapper and passes one
`ec2:<workflow-run-id>:<attempt>` request ID to each position. Look for
the exact verified receipt, benchmark entry, published serving generation
and successful `ecs_rollout`. Inspect `/ff/training` for logs. A bare
`ff-train K 42` lacks these pins. Direct operators must supply the same
[publication identities](../../docs/training-build-plans.md), including
`FF_TRAIN_IMAGE` as a digest URI and a unique `FF_LEGACY_RUN_ID` reused
only for retries of that request.

The [SSM runner](ssm.sh) handles instance startup, command submission,
polling, cancellation and logs for training and both manual diagnostics.
[RB ablation](../../.github/workflows/ablate-rb-gate.yml) and
[LightGBM tuning](../../.github/workflows/retune-lgbm.yml) use the shared
[diagnostic command builder](diagnostic.py) with the same trainer lock.
Both pin the current image digest and a compatible release before starting
the instance, then verify the image’s baked source SHA before executing.
They do not publish production models. Training
records history through the [same script as Batch](../../scripts/record-benchmark.sh)
before rollout.

## Auto-shutdown

Bootstrap enables `ff-auto-shutdown.timer`. Every 15 minutes it checks
`/opt/ff/logs/last-activity` and `/var/lock/ff-train.lock`. More than four
hours of inactivity with no training lock schedules `shutdown -h +1`.
CI can wake the instance on the next eligible training run.

To extend the warm window, configure `IDLE_HOURS` in a systemd override.
Run these commands as root in the host session.

```bash
mkdir -p /etc/systemd/system/ff-auto-shutdown.service.d
printf '[Service]\nEnvironment=IDLE_HOURS=8\n' \
  > /etc/systemd/system/ff-auto-shutdown.service.d/override.conf
systemctl daemon-reload
```

For a temporary pause, use `systemctl disable --now ff-auto-shutdown.timer`
and re-enable it afterward with `systemctl enable --now ff-auto-shutdown.timer`.
Verify the timer is active before leaving the host unattended.

## Teardown

Termination deletes the root volume. Confirm the active training route has
moved off this host, no running tasks depend on it, and both the instance
and security group belong to this trainer. Use the operator shell in the
intended region. The break-glass key, secret and log group remain.

```bash
aws ec2 modify-instance-attribute --instance-id "${INSTANCE_ID:?set the verified trainer ID}" --no-disable-api-termination
aws ec2 terminate-instances --instance-ids "$INSTANCE_ID"
aws ec2 wait instance-terminated --instance-ids "$INSTANCE_ID"
```

After confirming termination and checking that the resources are unshared,
remove the role, profile and security group.

```bash
aws iam detach-role-policy --role-name ff-training-ec2-role \
  --policy-arn arn:aws:iam::aws:policy/AmazonSSMManagedInstanceCore
aws iam detach-role-policy --role-name ff-training-ec2-role \
  --policy-arn arn:aws:iam::aws:policy/CloudWatchAgentServerPolicy
aws iam delete-role-policy --role-name ff-training-ec2-role --policy-name ff-training-workload
aws iam remove-role-from-instance-profile --instance-profile-name ff-training-ec2-profile --role-name ff-training-ec2-role
aws iam delete-instance-profile --instance-profile-name ff-training-ec2-profile
aws iam delete-role --role-name ff-training-ec2-role
aws ec2 delete-security-group --group-id "${SG_ID:?set the trainer security group ID}"
```

## What lives where

| File | Purpose |
|------|---------|
| `launch-instance.sh` | Bootstrap: quota check, IAM, SG, key, `run-instances`. Idempotent. |
| `user-data.sh` | Cloud-init (first boot): NVMe mount, ECR credsStore, `ff-train` helper, breadcrumb. |
| `iam-trust-policy.json` | `ec2.amazonaws.com` assume-role trust. |
| `iam-instance-policy.json` | Inline least-priv policy (S3 r/w, ECR read, CW Logs). |
| `cloudwatch-agent.json` | Ships `/var/log/ff-train/*.log` to `/ff/training` log group. |
| `auto-shutdown.sh` + `.service` + `.timer` | Idle watcher; stops (not terminates) the instance. |

## Cost guardrails

Monitor the `Project=fantasy-predictor` tag and actual running hours. The
original budget examples were $100/month and $300/month. A stopped trainer
still retains the root volume.

## Why this path remains as a rollback

Between 2026-04-19 and 2026-05-19, this was the primary path for fast updates
to a single position. Early comparisons put sequential six-position training
at about 120 minutes versus 25–30 minutes for parallel Spot jobs. See
[ADR-0013](../../docs/adr/0013-spot-fan-out-via-aws-batch.md) for the later
measurements. Whether the fallback host is available today requires a live
check.
