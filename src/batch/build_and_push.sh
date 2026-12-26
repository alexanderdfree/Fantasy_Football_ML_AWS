#!/usr/bin/env bash
# Build and push the training image for AWS Batch.
#
# Combines the cold-start optimizations from docs/batch_design.md:
#   - 2b: explicit COPYs in Dockerfile.train (nothing to do here — just `docker build`)
#   - 2c: pull-through cache base image (PULL_THROUGH_PREFIX build-arg)
#
# (SOCI lazy-loading was removed 2026-06-07 — the ECS agent does not pull through
# the soci snapshotter on Batch's ECS-managed EC2, so the index was never
# consumed; see docs/batch_design.md §2a.)
#
# Prereqs:
#   - AWS CLI authenticated:            aws sts get-caller-identity
#   - Docker running and jq installed for CPU builds
#   - ECR repo exists:                  aws ecr describe-repositories --repository-names "$ECR_REPO"
#   - (optional, for 2c) ECR pull-through cache rule for Docker Hub, ecrPrefix=dockerhub
#
# Env overrides (all optional):
#   AWS_REGION             default us-east-1
#   TRAIN_DEVICE           gpu (default) or cpu
#   ECR_REPO               GPU repository, default ff-training
#   ECR_REPO_CPU           CPU repository, default ff-training-cpu
#   IMAGE_TAG              default the full built Git SHA
#   USE_PULL_THROUGH       1 (default) to use <acct>.dkr.ecr/dockerhub/ base, 0 to hit Docker Hub directly
#   PULL_THROUGH_PREFIX    override the prefix string entirely
set -euo pipefail

BUILD_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$BUILD_ROOT"
source infra/batch/training-ecr.sh
TRAIN_GIT_SHA=$(git rev-parse --verify HEAD)
if [[ -n "$(git status --porcelain --untracked-files=normal -- src .dockerignore requirements.txt .github/workflows/refresh-splits.yml)" ]]; then
  echo "ERROR: commit source changes before building an identified training image" >&2
  exit 1
fi

AWS_REGION="${AWS_REGION:-us-east-1}"
ECR_REPO="${ECR_REPO:-ff-training}"
TRAIN_DEVICE="${TRAIN_DEVICE:-gpu}"
case "$TRAIN_DEVICE" in
  gpu) ;;
  cpu)
    ECR_REPO_CPU="${ECR_REPO_CPU:-ff-training-cpu}"
    if [[ "$ECR_REPO_CPU" == "$ECR_REPO" ]]; then
      echo "ERROR: use distinct CPU and GPU repositories for the same source tag" >&2
      exit 1
    fi
    ECR_REPO="$ECR_REPO_CPU"
    ;;
  *) echo "ERROR: TRAIN_DEVICE must be gpu or cpu" >&2; exit 1 ;;
esac
IMAGE_TAG="${IMAGE_TAG:-$TRAIN_GIT_SHA}"
if [[ "$IMAGE_TAG" == latest || ( "$IMAGE_TAG" =~ ^[0-9a-f]{40}$ && "$IMAGE_TAG" != "$TRAIN_GIT_SHA" ) ]]; then
  echo "ERROR: latest is promoted only by CI and SHA tags must match the checkout" >&2
  exit 1
fi
USE_PULL_THROUGH="${USE_PULL_THROUGH:-1}"

if [[ "$TRAIN_DEVICE" == cpu ]]; then
  check_training_cpu_repository "$AWS_REGION" "$ECR_REPO"
fi
existing=$(training_image_digest "$AWS_REGION" "$ECR_REPO" "$IMAGE_TAG")
ACCOUNT_ID=$(aws sts get-caller-identity --query Account --output text)
REGISTRY="${ACCOUNT_ID}.dkr.ecr.${AWS_REGION}.amazonaws.com"
IMAGE_URI="${REGISTRY}/${ECR_REPO}:${IMAGE_TAG}"

if [[ -z "${PULL_THROUGH_PREFIX:-}" && "$USE_PULL_THROUGH" == "1" ]]; then
  PULL_THROUGH_PREFIX="${REGISTRY}/dockerhub/"
fi
PULL_THROUGH_PREFIX="${PULL_THROUGH_PREFIX:-}"

echo "==> Account:    ${ACCOUNT_ID}"
echo "==> Region:     ${AWS_REGION}"
echo "==> Image:      ${IMAGE_URI}"
echo "==> Base prefix: ${PULL_THROUGH_PREFIX:-<Docker Hub>}"

echo "==> docker login to ECR"
aws ecr get-login-password --region "$AWS_REGION" \
  | docker login --username AWS --password-stdin "$REGISTRY"

if [[ -n "$existing" ]]; then
  verify_existing_training_image "$REGISTRY/$ECR_REPO@$existing" "$TRAIN_GIT_SHA" "$TRAIN_DEVICE"
  echo "==> Reusing $IMAGE_URI at $existing"
  exit 0
fi

echo "==> docker build"
docker build \
  --platform linux/amd64 \
  --build-arg PULL_THROUGH_PREFIX="$PULL_THROUGH_PREFIX" \
  --build-arg TRAIN_DEVICE="$TRAIN_DEVICE" \
  --build-arg TRAIN_GIT_SHA="$TRAIN_GIT_SHA" \
  -f src/batch/Dockerfile.train \
  -t "$IMAGE_URI" \
  .

echo "==> docker push"
docker push "$IMAGE_URI"

echo "==> Done. ${IMAGE_URI} is live."
