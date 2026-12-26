#!/usr/bin/env bash
# Shared by Batch setup, the image workflow and the local push command.

check_training_cpu_repository() {
  local region=$1 repository=$2 response
  if ! response=$(aws ecr describe-repositories --repository-names "$repository" \
      --region "$region" --output json 2>&1); then
    if [[ ${3:-} != provision || "$response" != *RepositoryNotFoundException* ]]; then
      printf '%s\n' "$response" >&2
      return 1
    fi
    aws ecr create-repository --repository-name "$repository" --region "$region" \
      --image-tag-mutability IMMUTABLE_WITH_EXCLUSION \
      --image-tag-mutability-exclusion-filters filterType=WILDCARD,filter=latest
    return
  fi
  if ! jq -e '.repositories[0] |
      .imageTagMutability == "IMMUTABLE_WITH_EXCLUSION" and
      .imageTagMutabilityExclusionFilters == [{"filterType":"WILDCARD","filter":"latest"}]' \
      >/dev/null <<< "$response"; then
    echo "ERROR: $repository must protect all tags except latest. See infra/batch/RESOURCES.md." >&2
    return 1
  fi
}

training_image_digest() {
  local region=$1 repository=$2 tag=$3 digest
  if ! digest=$(aws ecr describe-images --repository-name "$repository" --region "$region" \
      --image-ids "imageTag=$tag" --query 'imageDetails[0].imageDigest' --output text 2>&1); then
    if [[ "$digest" == *ImageNotFoundException* ]]; then
      return 0
    fi
    printf '%s\n' "$digest" >&2
    return 1
  fi
  if [[ ! "$digest" =~ ^sha256:[a-f0-9]{64}$ ]]; then
    echo "Malformed image digest for $repository:$tag" >&2
    return 1
  fi
  printf '%s\n' "$digest"
}

verify_existing_training_image() {
  # A retry must smoke the original bytes, never push a different rebuild.
  docker run --rm --network none --platform linux/amd64 --entrypoint python "$1" \
    -c 'import pathlib, sys, torch, lightgbm, sklearn, scipy, pandas, numpy, pyarrow
assert pathlib.Path(".training-source-sha").read_text().strip() == sys.argv[1]
assert (torch.version.cuda is None) == (sys.argv[2] == "cpu")' "$2" "$3"
}

promote_training_image() {
  local region=$1 repository=$2 sha=$3 digest latest manifest
  digest=$(training_image_digest "$region" "$repository" "$sha") || return 1
  if [[ -z "$digest" ]]; then
    echo "Missing image $repository:$sha" >&2
    return 1
  fi
  latest=$(training_image_digest "$region" "$repository" latest) || return 1
  if [[ "$latest" == "$digest" ]]; then
    return 0
  fi
  manifest=$(aws ecr batch-get-image --repository-name "$repository" --region "$region" \
    --image-ids "imageDigest=$digest" --query 'images[0].imageManifest' --output text) || return 1
  aws ecr put-image --repository-name "$repository" --region "$region" \
    --image-manifest "$manifest" --image-digest "$digest" --image-tag latest >/dev/null
}
