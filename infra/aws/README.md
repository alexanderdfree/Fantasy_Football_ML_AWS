# AWS serving infrastructure

_Last verified: 2026-04-21._

Stands up the ECS Fargate + ALB + ACM stack that serves `fantasy.example.com` (override `DOMAIN` / `DNS_ZONE` env vars for your domain).

Training infra lives in `infra/ec2/` — this directory is serving-only.

## One-time setup

Prereqs: AWS CLI v2 configured, Docker with buildx (for ARM64), jq.

```bash
# 1. Seed S3 with model tarballs from local git-committed models.
#    Harmless no-op if you later overwrite with real EC2 training output.
bash infra/aws/seed_s3_models.sh

# 2. Push one ARM64 seed image to ECR (bootstrap refuses to run without it).
ACCOUNT_ID=$(aws sts get-caller-identity --query Account --output text)
aws ecr get-login-password --region us-east-1 \
  | docker login --username AWS --password-stdin \
      "$ACCOUNT_ID.dkr.ecr.us-east-1.amazonaws.com"
# (bootstrap creates the repo, but we need the image tag "bootstrap" to exist
#  before the ECS service can start — create the repo first if needed)
aws ecr describe-repositories --repository-names fantasy-predictor --region us-east-1 \
  >/dev/null 2>&1 || aws ecr create-repository --repository-name fantasy-predictor --region us-east-1
docker buildx build --platform linux/arm64 \
  -t "$ACCOUNT_ID.dkr.ecr.us-east-1.amazonaws.com/fantasy-predictor:bootstrap" \
  --push .

# 3. Bootstrap everything else. Pauses for Namecheap CNAME validation records.
bash infra/aws/bootstrap.sh
```

`bootstrap.sh` writes resource IDs to `infra/aws/.env.out` and prints the ALB
DNS name at the end. Add the application CNAME in your DNS zone (default `example.com`, set via `DOMAIN` and `DNS_ZONE`):

```
CNAME  fantasy  -> <ALB DNS>
```

The apex and `www` records belong to the portfolio site. The application
certificate covers `fantasy.example.com` (or your configured `DOMAIN`); bootstrap also updates an existing
HTTPS listener to use that certificate.

## Ongoing

- **Code pushes** → `.github/workflows/deploy.yml` rebuilds the ARM64 image,
  pushes to ECR, re-registers the task def, and force-redeploys the service.
  No manual action.
- **Fresh models from EC2 training** → `src/batch/train.py` uploads to
  the versioned key `s3://ff-predictor-training/models/{POS}/history/{ts}-{sha7}/model.tar.gz` and atomically promotes the pointer in `s3://ff-predictor-training/models/{POS}/manifest.json` (the flat `models/{POS}/model.tar.gz` mirror was removed in #282/#288). The running Fargate
  task picks them up automatically via the in-flight manifest poller (`src.shared.model_sync.start_refresh_poller`, started in `gunicorn.conf.py`) — no restart or force-deploy required.

## Cost control

`bash infra/aws/teardown.sh` stops the meter: deletes the service, ALB, TG,
and SGs. Keeps cluster, IAM roles, ECR repo, ACM cert, and log group so
re-running `bootstrap.sh` is fast (no ACM revalidation).

Baseline with stack up: ~$54/month. After teardown: ~$0.10/month (ECR storage).

## Files

| File | Purpose |
|---|---|
| `bootstrap.sh` | Idempotent full stand-up |
| `teardown.sh` | Cost-control delete of ALB + service + SGs |
| `seed_s3_models.sh` | Upload git-committed models to S3 so Gap 1 sync has data |
| `enable_bucket_versioning.sh` | Enable S3 bucket versioning on the artifacts bucket (operator-run once, idempotent) so a buggy GC prune or console misclick can be recovered. |
| `task-definition.json` | ECS task def template (ARM64 Fargate, 2 vCPU / 8 GB, `/ready` check, artifact-only runtime). Placeholders `__ACCOUNT_ID__`, `__REGION__`, `__ECR_URI__`, `__IMAGE_TAG__`, `__FF_MODEL_S3_BUCKET__` are substituted by `bootstrap.sh`. |
| `task-role-policy.json` | Read model/serving generations and benchmark history; scoped listing and prior-version recovery for the upcoming artifact |
| `task-trust-policy.json` | Trust policy letting ECS tasks assume both the execution and task roles |
| `.env.out` | Resource IDs from the last bootstrap run (gitignored) |

Prior-version recovery requires S3 versioning, `GetObjectVersion` for only
`models/predictions_cache/upcoming_week.json`, and `ListBucketVersions` with that
exact prefix. Bootstrap reconciles these statements from `task-role-policy.json`.
Deploy does not reconcile IAM: apply those statements before rolling out recovery
(or use bootstrap for full infrastructure reconciliation). The task remains a
read-only consumer and cannot publish prediction caches.
