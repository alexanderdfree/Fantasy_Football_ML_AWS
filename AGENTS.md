# AGENTS.md

Shared instructions for Claude Code, Codex and Gemini. Keep this file under
8 KiB. Read the relevant sections of the [topic guides](agent-guides/README.md)
before changing a subsystem. Load only the guidance the task needs.

## Start with the task

1. Check `git rev-parse --show-toplevel` and `git status -sb`. Edit inside this
   checkout and verify the diff here. Never silently edit the parent checkout.
2. Before planning and again before opening a PR, fetch `origin/main`, inspect
   recent commits and all of `git log HEAD..origin/main`, and check open PRs
   (including drafts) for overlap. Check shipped files on `origin/main`.
3. Respect the user's current scope, prior authorization and pending decisions.
   Validate tentative mechanisms before building a subsystem. If a gate or
   feasibility issue blocks the goal, explain the evidence and options. Never
   bypass the gate or silently drop scope.
4. Reconcile implemented behavior in code and config with the relevant
   [architecture decision](docs/ARCHITECTURE.md) and deployed behavior in live
   artifacts. Verify changing facts such as versions, quotas and flags at their
   source. Use memory and dated reports to locate evidence.

## Read only what applies

| Task | Start here |
|---|---|
| Understand the project or add a position | [Overview](README.md) · [Layout and callers](agent-guides/project.md) |
| Change features, targets, losses or NN wiring | [Model contracts](agent-guides/modeling.md) · [Stop rules](agent-guides/stop-rules.md#modeling-and-features) |
| Investigate accuracy, data effects or an invariant | [Production validation](agent-guides/validation.md#production-path) · [Investigation](agent-guides/investigation.md) |
| Test, train, tune, benchmark or run A/Bs | [Harnesses](agent-guides/experiments.md) · [Environment](agent-guides/environment.md) · [Commands](SETUP.md) |
| Change device, dtype or performance behavior | [Platform policy](agent-guides/platform.md#device-and-dtype-policy) · [GPU stop rules](agent-guides/stop-rules.md#gpu-execution) |
| Work on CI, AWS, serving or artifacts | [Operations](agent-guides/operations.md) · [Build plans](docs/training-build-plans.md) · [Stop rules](agent-guides/stop-rules.md#ci-and-serving) |
| Edit, review, open or merge a PR | [Delivery](agent-guides/delivery.md) and the active provider's [Codex](CODEX.md), [Claude](CLAUDE.md) or [Gemini](GEMINI.md) guide |
| Find an existing plan or fix | Search [open work](TODO.md) or the [incident index](todo/fixed-archive.md), then open matching records |
| Maintain docs, instructions or memory | [Placement, evidence and budgets](agent-guides/context-maintenance.md) |

## Invariants to preserve

### Models and evaluation

- All six positions (`qb/rb/wr/te/k/dst`) predict raw NFL stats. Score them with
  `predictions_to_fantasy_points` afterwards. Never train on fantasy totals.
  Check all six positions and every caller of a shared change.
- Use `POSITION_CONFIG` in production and `CONFIG_TINY` for tests. Update feature
  allowlists and fixtures together. Attention has separate non-temporal static
  features and raw per-game history tokens. Keep rolling, EWMA and other window
  aggregates out of both.
- Match training and inference features. Preserve per-head non-negativity and
  coupled loss weights and scales. Keep NN forward, loss and aggregation in
  `torch` so gradients survive.
- **Evaluation cohorts (ADR-0024)** require identical regular-season player-weeks
  and scoring components for forecasts and actuals. Use [shared scoring](src/shared/comparison_scoring.py)
  and the [cohort rules](agent-guides/validation.md#evaluation-cohorts). Missing
  components and all-zero provider placeholders are unavailable. Never fall
  back to full totals or grade NFL.com offense (a stale RotoWire copy).
- Headline `weekly_depth_starters` and `elite_top24` use no graded forecast.
  A winner needs paired intervals for the served model (`SERVED_MODEL`) minus
  the best expert to exclude zero in the same direction on MAE and RMSE.
  Best-of-four is context only. Give no verdict for hindsight cohorts or the
  secondary `weekly_reference_top24`. Weekly actual leaders support ranking,
  seasonal leaders retrospective analysis. Never use a model's own top-N pool
  for cross-source MAE, substitute static expert summaries for live accuracy
  or omit unavailable cohorts from Batch or local results.

### Running and shipping models

- Validate on the production pipeline with its loader, NaN handling and config.
  Verify inputs directly even when Ridge MAE matches. Check activation conditions
  and positive controls. GPU-only claims require GPU evidence.
- Find the existing parallel harness before any compute run. Start with a
  targeted unit subset or one smoke cell. Isolate A/B outputs and compare like
  regimes. Production training stays eager. Stacked and eager results cannot be
  compared seed by seed. Check [result reuse](docs/adr/0030-exact-experiment-result-reuse.md)
  before treating a run as fresh training or timing it.
- Use platform autodetection and existing overrides. CUDA defaults to FP32 with
  TF32 where supported. FP16, BF16 and Mac MPS are opt-in. Native Windows needs
  `OPENBLAS_NUM_THREADS=1`. Hardware support alone establishes neither a default
  nor a speedup.
- Build features and predictions outside the production serving container.
  Serve verified [snapshots](docs/adr/0027-versioned-prediction-and-execution-contracts.md).
  Edit `src/serving/frontend/` and run `npm run build` there. Never hand-edit
  the committed `static/js/app.js` bundle.
- Put tuning and ablations in `src/tuning/`, diagnostics in `src/analysis/`.
  Check [change scope](src/scripts/scope_positions.py) for six-position retrain
  triggers. Keep datasets, model weights and large media out of git.

## Delivery and evidence

- Use a feature branch, run appropriate local checks and the pre-PR scope judge,
  then open a PR. Require current green CI and review. Merge only when authorized,
  including explicit owner sign-off for `solve-issues`. Never use `--no-verify`
  or `--admin`. The [silent-stop exception](agent-guides/operations.md#ci-training)
  requires local validation.
- Before merging NN, feature, loss or target changes, compare the affected
  production pipelines across seeds and relevant subgroups. Unit tests and
  green CI alone cannot establish metric neutrality.
- Run each gate separately from dependent mutations. Verify checkout before
  rebasing and clear all conflict markers. Merge only the checked head with
  `gh pr merge <N> --squash --match-head-commit <sha>`. Never use
  `--delete-branch` in worktrees. Verify MERGED and the latest squash content
  before separately deleting the remote branch.
- Update the owning guide and link evidence. Record durable decisions in the
  ADR and changelog, non-trivial fixes once in the incident archive. Trivial
  edits need neither. The [docs-only opt-out](agent-guides/delivery.md#docs-only-exception)
  excludes behavioral changes, rendered response strings and the opt-out logic.
- Size large inputs first. Save logs and payloads to temporary files, preserve
  exit status and report selected fields. Never dump session JSONL, minified
  bundles or full endpoint payloads into chat. Recheck truncated or garbled
  results with a narrower query.
