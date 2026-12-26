#!/bin/bash
# Cloud-init for the ff-training g6.xlarge. Runs once as root on first boot.
# Companion files (CW agent config, auto-shutdown units) are fetched from
# s3://__S3_BUCKET__/infra/ec2/ using the instance profile.
#
# On success, writes /opt/ff/config/bootstrap-complete. CI refuses to run
# training until this breadcrumb exists.

set -euxo pipefail

mkdir -p /var/log/ff-train
exec > >(tee -a /var/log/ff-train/user-data.log) 2>&1

echo "=== ff-training bootstrap $(date -Iseconds) ==="

REGION="__REGION__"
BUCKET="__S3_BUCKET__"
INFRA_PREFIX="infra/ec2"
ACCOUNT_ID=$(aws sts get-caller-identity --query Account --output text --region "$REGION")
IMAGE="${ACCOUNT_ID}.dkr.ecr.${REGION}.amazonaws.com/ff-training:latest"

# --- 1. NVMe instance store at /opt/ff/scratch --------------------------
# The DLAMI pre-provisions the instance store as LVM (vg.01/lv_ephemeral)
# mounted at /opt/dlami/nvme. Trying to mkfs the raw device fails with
# EBUSY, so bind-mount a subdirectory of that volume onto /opt/ff/scratch
# instead. Preserves ephemeral-SSD speed without fighting DLAMI's layout.
#
# /opt/ff/cache lives on the ROOT EBS volume, NOT instance store. The
# feature-engineering cache (src/shared/feature_cache.py) is mounted there
# so it survives the auto-shutdown stop/start cycle — instance store data
# is wiped on stop, but EBS persists. ~200MB total across all positions,
# trivial relative to the root volume.
mkdir -p /opt/ff/scratch /opt/ff/logs /opt/ff/config /opt/ff/cache
if mountpoint -q /opt/dlami/nvme && ! mountpoint -q /opt/ff/scratch; then
  mkdir -p /opt/dlami/nvme/ff-scratch
  grep -q " /opt/ff/scratch " /etc/fstab || \
    echo "/opt/dlami/nvme/ff-scratch /opt/ff/scratch none bind,nofail 0 0" >> /etc/fstab
  mount --bind /opt/dlami/nvme/ff-scratch /opt/ff/scratch
fi
chown -R ubuntu:ubuntu /opt/ff
chmod 755 /opt/ff /opt/ff/scratch /opt/ff/logs /opt/ff/config /opt/ff/cache

# --- 2. Ensure Docker + SSM agent are enabled ---------------------------
# SSM agent is guaranteed running — we're being invoked through it. DLAMI
# installs via snap (snap.amazon-ssm-agent.amazon-ssm-agent.service), not
# the classic amazon-ssm-agent.service, so the conventional enable would
# fail. Just make sure Docker is up; SSM is already up.
systemctl enable --now docker

# --- 3. ECR credential helper (fixes 12h token expiry) ------------------
# DLAMI doesn't ship amazon-ecr-credential-helper — install it explicitly
# so `credsStore: ecr-login` resolves. Without it, docker pull fails after
# the first 12h token expires even though a manual `docker login` works.
DEBIAN_FRONTEND=noninteractive apt-get update -y
DEBIAN_FRONTEND=noninteractive apt-get install -y amazon-ecr-credential-helper
install -d -m 755 -o ubuntu -g ubuntu /home/ubuntu/.docker
cat > /home/ubuntu/.docker/config.json <<'JSON'
{"credsStore": "ecr-login"}
JSON
chown ubuntu:ubuntu /home/ubuntu/.docker/config.json
# Root also pulls images (SSM runs as root by default).
install -d -m 755 /root/.docker
cp /home/ubuntu/.docker/config.json /root/.docker/config.json

# --- 4. CloudWatch agent for /var/log/ff-train/*.log --------------------
# DLAMI variants don't all ship amazon-cloudwatch-agent preinstalled.
# Install if missing, then configure. Tolerate install failure — SSM command
# output goes straight to /ff/training via --cloud-watch-output-config, so
# CW-agent is defense-in-depth, not the only log path.
CW_CTL="/opt/aws/amazon-cloudwatch-agent/bin/amazon-cloudwatch-agent-ctl"
if [ ! -x "$CW_CTL" ]; then
  wget -q https://s3.${REGION}.amazonaws.com/amazoncloudwatch-agent-${REGION}/ubuntu/amd64/latest/amazon-cloudwatch-agent.deb \
    -O /tmp/cw-agent.deb && dpkg -i /tmp/cw-agent.deb || \
    echo "CW agent install failed, skipping"
fi
if [ -x "$CW_CTL" ]; then
  CW_CONFIG_DIR="/opt/aws/amazon-cloudwatch-agent/etc"
  mkdir -p "$CW_CONFIG_DIR"
  aws s3 cp "s3://${BUCKET}/${INFRA_PREFIX}/cloudwatch-agent.json" \
    "${CW_CONFIG_DIR}/amazon-cloudwatch-agent.json" --region "$REGION"
  "$CW_CTL" -a fetch-config -m ec2 -s \
    -c "file:${CW_CONFIG_DIR}/amazon-cloudwatch-agent.json" || \
    echo "CW agent configure failed, continuing"
fi

# --- 5. /usr/local/bin/ff-train — single entry point for SSM and humans
cat > /usr/local/bin/ff-train <<EOF
#!/usr/bin/env bash
# Usage: FF_TRAIN_IMAGE=repo@sha256:digest FF_TRAIN_GIT_SHA=full-sha \
#        FF_LEGACY_RUN_ID=stable-request-id ff-train POS [SEED]
# Runs training for one position inside the ff-training container. A flock
# prevents concurrent invocations from racing on the scratch dir or S3
# artifact. last-activity timestamp feeds the auto-shutdown timer.
set -euo pipefail
POS="\$1"
SEED="\${2:-42}"
IMAGE="\${FF_TRAIN_IMAGE:?Set FF_TRAIN_IMAGE to an immutable image digest}"
SOURCE_SHA="\${FF_TRAIN_GIT_SHA:?Set FF_TRAIN_GIT_SHA to the image source SHA}"
LEGACY_RUN_ID="\${FF_LEGACY_RUN_ID:?Set FF_LEGACY_RUN_ID to a stable request identity}"
if ! [[ "\$SOURCE_SHA" =~ ^[0-9a-f]{40}\$ ]] || ! [[ "\$IMAGE" =~ @sha256:[0-9a-f]{64}\$ ]]; then
  echo "ff-train requires a full source SHA and digest-pinned image" >&2
  exit 1
fi
_t_total=\$SECONDS

exec 200>/var/lock/ff-train.lock
flock -n 200 || { echo "ff-train: another run is in progress"; exit 2; }

mkdir -p /opt/ff/scratch/input /opt/ff/scratch/model /opt/ff/scratch/raw /opt/ff/logs
# Mark activity at start so auto-shutdown sees "busy" even if this run
# outlasts IDLE_HOURS before docker completes.
date -Iseconds > /opt/ff/logs/last-activity

# The caller selected an immutable digest; a cached copy is already exact.
_t_pull=\$SECONDS
if ! docker image inspect "\$IMAGE" >/dev/null 2>&1; then
  docker pull "\$IMAGE"
else
  echo "[image] selected immutable digest is cached"
fi
# Reject old images without the ordered-publication protocol, and verify that
# declared source identity describes the actual executable before GPU work.
docker run --rm --entrypoint python \\
  -e FF_TRAIN_GIT_SHA="\$SOURCE_SHA" "\$IMAGE" -c \\
  'import os, sys; from src.artifacts.source import image_source_sha; from src.artifacts.publication import prepare_training; sys.exit(0 if image_source_sha() == os.environ["FF_TRAIN_GIT_SHA"] else "Pinned image source SHA mismatch")'
echo "[timing] phase=docker_pull seconds=\$((SECONDS - _t_pull))"

_t_run=\$SECONDS
docker run --rm --gpus all \\
  -e S3_BUCKET=${BUCKET} \\
  -e S3_DATA_PREFIX=data \\
  -e LOG_EVERY=1 \\
  -e REQUIRE_GPU=1 \\
  -e AWS_DEFAULT_REGION=${REGION} \\
  -e FF_FORCE_REFRESH="\${FF_FORCE_REFRESH:-0}" \\
  -e FF_TRAIN_GIT_SHA="\$SOURCE_SHA" \\
  -e FF_TRAIN_IMAGE_ID="\$IMAGE" \\
  -e FF_LEGACY_RUN_ID="\$LEGACY_RUN_ID" \\
  -e FF_DATA_RELEASE="\${FF_DATA_RELEASE:-}" \\
  -e FF_DATASET_ID="\${FF_DATASET_ID:-}" \\
  -e FF_DATA_FORMAT="\${FF_DATA_FORMAT:-}" \\
  -e FF_MODEL_S3_PREFIX="\${FF_MODEL_S3_PREFIX:-models}" \\
  -v /opt/ff/scratch/input:/opt/ml/input/data/training \\
  -v /opt/ff/scratch/model:/opt/ml/model \\
  -v /opt/ff/scratch/raw:/opt/ml/code/data/raw \\
  -v /opt/ff/cache:/opt/ml/code/.cache \\
  "\$IMAGE" --position "\$POS" --seed "\$SEED" 2>&1 \\
  | tee -a "/var/log/ff-train/\${POS}.log"
echo "[timing] phase=docker_run seconds=\$((SECONDS - _t_run))"
echo "[timing] total=\$((SECONDS - _t_total))"

date -Iseconds > /opt/ff/logs/last-activity
EOF
chmod 755 /usr/local/bin/ff-train

# --- 6. Auto-shutdown units (installed but disabled) --------------------
aws s3 cp "s3://${BUCKET}/${INFRA_PREFIX}/auto-shutdown.sh" \
  /usr/local/bin/ff-auto-shutdown --region "$REGION"
chmod 755 /usr/local/bin/ff-auto-shutdown
aws s3 cp "s3://${BUCKET}/${INFRA_PREFIX}/auto-shutdown.service" \
  /etc/systemd/system/ff-auto-shutdown.service --region "$REGION"
aws s3 cp "s3://${BUCKET}/${INFRA_PREFIX}/auto-shutdown.timer" \
  /etc/systemd/system/ff-auto-shutdown.timer --region "$REGION"
systemctl daemon-reload
systemctl enable --now ff-auto-shutdown.timer

# --- 7. GPU driver + warm image pull ------------------------------------
nvidia-smi --query-gpu=driver_version --format=csv,noheader | awk -F. '{
  if (int($1) < 580) { print "CUDA 13 requires driver 580 or later, found " $0; exit 1 }
  else { print "Driver OK: " $0 }
}'

# No `docker login` — credsStore: ecr-login handles auth on every pull.
# The helper explicitly returns "not implemented" for login/store calls
# because it fetches credentials lazily.
docker pull "$IMAGE"

# --- 8. Breadcrumb ------------------------------------------------------
date -Iseconds > /opt/ff/config/bootstrap-complete
echo "=== ff-training bootstrap complete ==="
