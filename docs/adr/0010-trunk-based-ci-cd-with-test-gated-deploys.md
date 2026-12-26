# ADR-0010: Trunk-based CI/CD with test-gated deploys

**Status:** Accepted

**Decision.** Use the pull request as the test gate for changes to `main`.
[Run Tests](../../.github/workflows/tests.yml) runs on pushes to `main` and on
PRs targeting `main`, `codex/**` or `claude/**`. The test matrix depends on
change scope. Verify the PR checks for the exact head before merging.

On a qualifying push to `main`, [batch-image.yml](../../.github/workflows/batch-image.yml)
builds the training image and [deploy.yml](../../.github/workflows/deploy.yml)
deploys the Flask service. Each has its own path filters and manual dispatch.
Neither waits for that push's test run. The design relies on the pre-merge
gate, so check the actual branch protections before assuming enforcement.

**Context.** A single maintainer needs traceable releases and rollback without
maintaining long-lived environment branches.

**Options considered.**

| Option | Ceremony | Rollback | Single-dev fit |
|---|---|---|---|
| Trunk-based + test-gated (chosen) | Low | SHA-tagged images | Excellent |
| Env branches (dev/staging/prod) | High | Revert + redeploy | Overkill |
| Manual deploy | None | Manual | Easy to skip tests |

**Chosen rationale.** Tag images by source SHA. The training build registers
new GPU and CPU job-definition revisions only on `main` with
`BATCH_ACTIVE=true`. A branch build for experiments leaves those definitions
and `:latest` untouched. Before rollback, verify that the selected revision,
image and input release are available and compatible. The serving workflow
checks the snapshot against the rendered task definition before updating ECS.
See [training build plans](../training-build-plans.md) and
[serving releases](0027-versioned-prediction-and-execution-contracts.md).

**Rejected alternatives.** The project had no separate staging service to
justify environment branches. Manual deployments made it easy to skip
checks. Commit `ffb3119` introduced the automated workflow.

## Benchmark bookkeeping

Only actual training runs produce committed benchmark records. Non-training commits are already represented by Git/CI; the web and iOS History views exclude training-skipped rows, so a dedicated skip-marker workflow and per-commit JSON files are unnecessary. Parsers retain the legacy `training_skipped` field for older S3 records and API clients.

## Changelog

- **2026-09-10** — Retired the skip-training sentinel workflow and removed its 391 tracked placeholder records, including one added on main during the cleanup. Actual benchmark results and the bundled serving fallback are retained.
