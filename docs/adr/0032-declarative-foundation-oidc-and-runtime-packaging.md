# ADR-0032: Declarative AWS Foundation, GitHub OIDC, Static Hardening, and Decoupled Runtime Packaging

- **Status:** Accepted
- **Date:** 2026-12-26
- **Related:** [ADR-0010](0010-trunk-based-ci-cd-with-test-gated-deploys.md), [ADR-0013](0013-spot-fan-out-via-aws-batch.md), [ADR-0027](0027-versioned-prediction-and-execution-contracts.md), [ADR-0028](0028-scheduled-data-maintenance.md)

## Context

The repository accumulated operational drift across five DevOps surfaces:

1. **Unreproducible dev tooling and ad-hoc linters.** Runtime manifests were generated from `pyproject.toml`, but no cross-platform `uv.lock` pinned the full transitive graph, and CI checked only `ruff` rather than workflow security (`zizmor`), Actions syntax (`actionlint`), shell (`shellcheck`), Dockerfiles (`hadolint`), CloudFormation (`cfn-lint`), unused deps/code (`deptry`, `vulture`), types (`ty`), and documentation links.
2. **Long-lived AWS IAM access keys and imperative AWS setup.** Workflows authenticated with `AWS_ACCESS_KEY_ID` / `AWS_SECRET_ACCESS_KEY`, while ECR repositories, pull-through cache, CloudTrail auditing, budgets, and log retention lacked a declarative CloudFormation source of truth.
3. **Mutable container base images and monolithic training rebuilds.** Dockerfiles used floating tags and `# syntax=` directives, rebuilding multi-gigabyte CUDA layers even when only Python source changed.
4. **Unbounded warm-AMI builder hosts and duplicated CI test overhead.** Warm-AMI EC2 builds had no offline cost ceiling or AWS-side termination deadline; test shards uploaded individual Codecov payloads without rolling duration weights.
5. **Unchecked AI review quota loops and noisy/unrestricted local agent settings.** Sustained AI quota exhaustion could leave review workflows failing repeatedly, while local Claude Code settings lacked destructive-command `Bash(...)` deny rules and exposed unrelated SaaS MCP servers and non-code skills in agent context.

## Decision

1. **Cross-platform `uv.lock` and unified `Makefile` quality gates.** Commit `uv.lock` covering macOS ARM64, Linux x86_64/ARM64, and Windows AMD64 alongside dedicated `[dependency-groups]` (`lint`, `foundation`, `infra-test`, `dev`) without changing existing runtime pins in `requirements*.txt`. Provide a root `Makefile` running Ruff, `zizmor`, `actionlint`, `shellcheck`, `hadolint`, `cfn-lint`, `deptry`, `vulture`, `ty`, `check_docs.py`, and packaging/infra checks locally and in CI.
2. **Zero-downtime GitHub OIDC migration and declarative CloudFormation foundation.** Define `ff-access` (GitHub OIDC provider, five `main`-locked least-privilege roles, and `ff-watched-deadline`) and `ff-foundation` (ECR repos including immutable `ff-training-pinned`, Docker Hub pull-through cache, multi-region CloudTrail with deny-delete bucket policy, monthly budget, SNS alerts, and log retention) in `infra/foundation/templates.py`, operated via change sets and drift detection in `infra/foundation/manage.py` and `.github/workflows/infrastructure.yml`. All AWS workflows assume OIDC roles first when `vars.AWS_OIDC_*_ROLE_ARN` / `vars.AWS_OIDC_ROLE_ARN` is set, falling back to legacy keys until cutover, with SHA-pinned Actions and `persist-credentials: false`.
3. **Digest-pinned Dockerfiles and opt-in decoupled runtime/execution bundles.** Pin every base image across all four Dockerfiles (`Dockerfile`, `infra/maintenance/Dockerfile`, `src/batch/Dockerfile.train`, `src/batch/Dockerfile.runtime`) to `@sha256:` digests and drop floating `# syntax=` headers. Split large ML virtualenvs into disjoint `nvidia` / `torch` / `triton` / `remainder` layers via pure-stdlib `src/packaging/venv_layers.py`. Support decoupled dependency-runtime images (`infra/images.lock.json`, `.github/workflows/image-promote.yml`) and self-hashed application bundles (`src/packaging/{dependency_manifest,execution_bundle,application_bootstrap}.py`, `src/orchestration/bundle_stage.py`) gated behind `FF_DEPENDENCY_RUNTIME_ACTIVE=true`.
4. **Offline warm-AMI cost/expiry plans, duration-balanced sharding, AI quota protection, and agent setting hardening.** Add `infra/warm_ami/{plan,deadline}.py` with conservative USD caps, strict UTC expiry, write-once plans, and EventBridge Scheduler termination deadlines. Add `tests/file_shards.py`, `tests/shard_plugin.py`, and `scripts/validation/unit_tests.py` for AST-detected `exclusive`/`deadline` lanes and rolling 3-run median weights, combined `.coverage.*` / Codecov upload in `tests.yml`, and `scripts/maintenance/check_ai_quota_limit.py` in `gemini-review.yml`. Add destructive-command `Bash(...)` deny guards and unrelated MCP/skill context-pruning to `.claude/settings.json` without personal connector IDs.

## Consequences

- Existing `main` training, serving, and maintenance paths keep zero-downtime compatibility; live AWS cutover to OIDC, `ff-access` / `ff-foundation` stacks, and `FF_DEPENDENCY_RUNTIME_ACTIVE=true` happens explicitly post-merge.
- Every workflow, Dockerfile, shell script, CloudFormation template, dependency pin, and Markdown doc is continuously gated in `tests.yml` and `infrastructure.yml`.
- Numerical pipelines, feature schemas, and model artifacts are untouched.
