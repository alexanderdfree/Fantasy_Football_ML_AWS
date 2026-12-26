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

# ECR returns the tags attached to the actual latest digest. The only
# acceptable existing alias has exactly one full source commit tag.
latest_training_source() {
  local region=$1 repository=$2 tags
  if ! tags=$(aws ecr describe-images --repository-name "$repository" --region "$region" \
      --image-ids imageTag=latest --query 'imageDetails[0].imageTags' --output json 2>&1); then
    if [[ "$tags" == *ImageNotFoundException* ]]; then
      return 0
    fi
    printf '%s\n' "$tags" >&2
    return 1
  fi
  if ! jq -er 'select(type == "array" and index("latest") != null) |
      map(select(test("^[0-9a-f]{40}$"))) | select(length == 1) | .[0]' <<< "$tags"; then
    echo "Cannot resolve a unique source for $repository:latest" >&2
    return 1
  fi
}

# Compare only commits on the fetched first-parent main history. Smaller
# ranks are newer. Missing history or an off-main image blocks publication.
training_main_rank() {
  git rev-list --first-parent FETCH_HEAD | awk -v sha="$1" '
    $0 == sha { print NR; found = 1 }
    END { if (!found) exit 1 }
  ' || { echo "Training source $1 missing from main" >&2; return 1; }
}

promote_training_images() {
  local region=$1 sha=$2 repository source current candidate digest manifest i=0
  local -a digests manifests
  shift 2
  candidate=$(training_main_rank "$sha") || return 1
  # Prepare all writes before advancing either alias. A later failed build
  # has no alias, while a successful manual build counts regardless of paths.
  for repository in "$@"; do
    source=$(latest_training_source "$region" "$repository") || return 1
    if [[ "$source" == "$sha" ]]; then
      digests+=("")
      manifests+=("")
      continue
    fi
    if [[ -n "$source" ]]; then
      current=$(training_main_rank "$source") || return 1
      if (( current < candidate )); then
        echo "$repository:latest already points to newer source $source. Keeping all aliases."
        return 0
      fi
    fi
    digest=$(training_image_digest "$region" "$repository" "$sha") || return 1
    if [[ -z "$digest" ]]; then
      echo "Missing image $repository:$sha" >&2
      return 1
    fi
    manifest=$(aws ecr batch-get-image --repository-name "$repository" --region "$region" \
      --image-ids "imageDigest=$digest" --query 'images[0].imageManifest' --output text) || return 1
    if [[ -z "$manifest" || "$manifest" == None ]]; then
      echo "Missing manifest for $repository@$digest" >&2
      return 1
    fi
    digests+=("$digest")
    manifests+=("$manifest")
  done
  for repository in "$@"; do
    if [[ -n "${digests[i]}" ]]; then
      aws ecr put-image --repository-name "$repository" --region "$region" \
        --image-manifest "${manifests[i]}" --image-digest "${digests[i]}" --image-tag latest >/dev/null || return 1
    fi
    i=$((i + 1))
  done
}
