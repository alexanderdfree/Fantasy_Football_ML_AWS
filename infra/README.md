# AWS Infrastructure Foundation

Declarative CloudFormation templates and lifecycle tooling for IAM OIDC roles,
immutable pinned container repositories, CloudTrail auditing, monthly cost alerts,
and warm-AMI hard-deadline builders. Merging template changes leaves live stacks
unchanged until a reviewed change set is applied.

## Offline validation

Run `make infra-check` from the repository root. It renders account-free
templates from [templates.py](foundation/templates.py) into `infra/.local/templates/`,
validates them alongside [maintenance template](maintenance/template.yaml) with
`cfn-lint`, and runs `tests/infrastructure/`.

## Live deployment and OIDC cutover

Tracked files never store real AWS account IDs or personal emails. Before live
operations, export `FF_AWS_ACCOUNT_ID`, `FF_GITHUB_OIDC_SUB`
(`repo:<owner>/<repo>:ref:refs/heads/main`), `FF_ALERT_EMAIL`, and
`FF_DOCKERHUB_CREDENTIAL_ARN`.

1. **Apply `ff-access` first (local admin):**
   ```sh
   uv run --no-sync python infra/foundation/manage.py --output infra/.local/access-plan.json plan access
   ```
   Review the change set and deploy it via `aws cloudformation execute-change-set`.
2. **Enable GitHub Actions OIDC:** Set repository variables from the `ff-access`
   outputs (`AWS_OIDC_INFRA_ROLE_ARN`, `AWS_OIDC_IMAGE_ROLE_ARN`,
   `AWS_OIDC_SERVING_ROLE_ARN`, `AWS_OIDC_BATCH_ROLE_ARN`,
   `AWS_OIDC_DATA_ROLE_ARN`, or fallback `AWS_OIDC_ROLE_ARN`) and repository
   secret `FF_AWS_ACCOUNT_ID`. Workflows prefer OIDC automatically once set and
   fall back to legacy static secrets until cutover completes; delete
   `AWS_ACCESS_KEY_ID` and `AWS_SECRET_ACCESS_KEY` after verifying live runs.
3. **Plan and apply `ff-foundation` or `ff-maintenance`:** Use
   [infrastructure.yml](../.github/workflows/infrastructure.yml) (`operation=plan`),
   inspect the uploaded plan artifact, then rerun with `operation=apply` passing
   the exact `change_set_id` and `template_sha256`. Stateful resources
   (`AWS::S3::Bucket`, `AWS::DynamoDB::Table`, `AWS::ECR::Repository`) are
   protected against automated removal.
4. **Verify live state:** Require `VERIFIED_CONFIGURATION` from `manage.py verify`,
   `PASSED` from `manage.py simulate-access`, and `IN_SYNC` from `manage.py drift`.

## Pinned dependency runtime and warm AMIs

- Promote verified CUDA dependency-runtime digests into `ff-training-pinned`
  using [image-promote.yml](../.github/workflows/image-promote.yml) and record
  the digest in [images.lock.json](images.lock.json).
- Bound paid warm-AMI builder leases with [plan.py](warm_ami/plan.py) and
  [deadline.py](warm_ami/deadline.py) (`--max-usd` and `--expires-utc`) so an
  independent EventBridge Scheduler rule (`ff-watched-deadline`) terminates the
  tagged host even if the invoking client crashes.
