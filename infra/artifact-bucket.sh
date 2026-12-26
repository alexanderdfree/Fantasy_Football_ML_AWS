#!/usr/bin/env bash
# Source before any AWS calls. These values become IAM resources and shell
# literals in EC2 user data, so reject wildcards and substitution characters.
: "${S3_BUCKET:?Export S3_BUCKET with the existing artifact bucket name}"
if [[ ! "$S3_BUCKET" =~ ^[a-z0-9][a-z0-9.-]{1,61}[a-z0-9]$ ]]; then
  echo "Invalid S3_BUCKET. Use a bucket name without a URI scheme or prefix." >&2
  exit 1
fi
if [[ ! "$REGION" =~ ^[a-z0-9-]+$ ]]; then
  echo "Invalid AWS_REGION." >&2
  exit 1
fi

render_artifact_template() {
  sed -e "s|__REGION__|$REGION|g" -e "s|__S3_BUCKET__|$S3_BUCKET|g" "$1"
}

put_artifact_policy() (
  local policy_file
  policy_file="$(mktemp)"
  trap 'rm -f "$policy_file"' EXIT
  render_artifact_template "$1" > "$policy_file"
  aws iam put-role-policy --role-name "$2" --policy-name "$3" \
    --policy-document "file://$policy_file"
)
