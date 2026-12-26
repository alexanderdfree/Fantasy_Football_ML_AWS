# ADR-001: Fantasy Football Predictor — Consolidated Architecture

**Status** Accepted on 2026-04-16. This page summarizes the system and indexes
the individual architecture decision records (ADRs). D1 links to ADR-0001.

### Update history

See the [ADR changelog](adr/CHANGELOG.md) for recent changes and each decision's
changelog for evidence and trade-offs. The [original update history](architecture-history.md)
covers the period before the index split on 2026-05-31.

## Table of Contents

1. [Context](#1-context)
2. [System Overview](#2-system-overview)
3. [Decision Log](#3-decision-log)
4. [Cross-Cutting Consequences](#4-cross-cutting-consequences)
5. [Open Issues / Follow-Ups](#5-open-issues-and-follow-ups)
6. [References](#6-references)

## 1. Context

The project predicts weekly NFL stat lines for quarterbacks, running backs, wide
receivers, tight ends, kickers and team defenses. The dashboard shows historical
performance and a separate forecast for the next unplayed week. It supports
Standard, Half-PPR and PPR scoring. Lineup optimization, salary constraints and
betting recommendations are outside the scope of these projections.

Three constraints shape the design.

- **Time matters.** The [configured split](../src/config.py) uses 2012 for
  context, 2013–2023 for training, 2024 for validation and 2025 for testing.
  Repeated use of 2025 for development makes it a backtest. Live inputs for
  later weeks leave these season boundaries intact. New releases can recover
  2012 snap history from a verified supplement. [Coverage](adr/0026-coherent-training-data-releases.md)
  distinguishes missing observations from zero participation.
- **Positions have different signals and limited histories.** Each has its own
  feature lists, training eligibility and targets. The models predict component
  stats. [Scoring](../src/shared/aggregate_targets.py) then applies weights,
  penalties and tiers. Changing the display format needs no retraining.
- **Training and web requests have different resource needs.** The training
  image can fit models on GPUs. Offline jobs build predictions. The slim
  [serving image](../Dockerfile) reads published results on CPU.

## 2. System Overview

```text
Historical sources → verified data release → position training
                                               ↓
                                      smoke-tested bundles
                                               ↓
                         ┌─────────────────────┴───────────────────┐
                         ↓                                         ↓
             Historical prediction builder             Live inputs + history
                         ↓                                         ↓
              Immutable serving generation                Upcoming-week JSON
                         ↓                                         ↓
                         └───────────── Flask on ECS ──────────────┘
```

1. **Prepare the data.** [Release manifests](../src/data/release.py) identify
   raw inputs and splits. The [build plan](../src/orchestration/build_plan.py)
   binds a Batch run to its code, image, release, positions and expected outputs.
2. **Fit and compare.** The [pipeline](../src/shared/pipeline.py) compares
   Ridge, LightGBM and neural networks. The base NN and attention NN give two
   independent neural predictions. No ensemble combines the four columns.
   [Comparison scoring](../src/shared/comparison_scoring.py) uses the same
   projected components and regular-season player-weeks across sources.
   See [D24](adr/0024-fair-comparison-and-evaluation-cohorts.md) for eligibility,
   ranking and uncertainty.
3. **Publish models.** For automatic training after a successful image build,
   `BATCH_ACTIVE=true` selects [Batch](../.github/workflows/train-batch.yml).
   Otherwise the [EC2 workflow](../.github/workflows/train-ec2.yml) handles
   eligible runs. Batch can split CPU and NN work, then validate the merge.
   Both paths pin data and verify the run's own output receipts. See the
   [build-plan runbook](training-build-plans.md) for plan and standalone identities.
4. **Build prediction and roster artifacts.** The [historical builder](../src/prediction/build_snapshot.py)
   publishes predictions, metrics, fingerprint and browser snapshot together.
   The [upcoming-week builder](../src/prediction/upcoming.py) combines historical
   data with an isolated live overlay. In active mode it pins a verified
   [league roster](adr/0031-versioned-nfl-rosters.md) that also supplies the
   player directory. The [refresh workflow](../.github/workflows/refresh-upcoming-week.yml)
   yields to [scheduled AWS maintenance](adr/0028-scheduled-data-maintenance.md)
   when configured. Check the effective flags and artifacts before describing
   a deployment.
5. **Serve requests.** Production uses `FF_ALLOW_RUNTIME_INFERENCE=0`. Workers
   load a verified [generation](../src/artifacts/serving_snapshot.py), capture
   one consistent snapshot per request and download the [live artifact](../src/artifacts/upcoming.py)
   separately. `/health` reports liveness. `/ready` requires a loaded historical
   artifact. Check live forecast freshness separately.

## 3. Decision Log

The status column records design decisions. Deployment flags and job receipts
determine which paths ran for a particular release.

| # | Decision | Status |
|---|---|---|
| D1 | [Temporal split (2013–23 train / 2024 val / 2025 test)](adr/0001-temporal-split.md) | Accepted |
| D2 | [Multi-target decomposition with shared NN backbone](adr/0002-multi-target-decomposition-with-shared-nn-backbone.md) | Accepted |
| D3 | [Three model families, independent predictions](adr/0003-three-way-model-comparison-no-ensemble.md) | Accepted |
| D4 | [Attention over game history (all positions)](adr/0004-attention-over-game-history.md) | Accepted |
| D5 | [Output-constraint stack](adr/0005-output-constraint-stack.md) | Accepted |
| D6 | [Explicit per-position feature allowlist](adr/0006-explicit-per-position-feature-allowlist.md) | Accepted |
| D7 | [EC2 warm instance over Batch/SageMaker](adr/0007-ec2-warm-instance-over-batch-sagemaker.md) | Accepted |
| D8 | [Two Docker images](adr/0008-two-docker-images.md) | Accepted |
| D9 | [Warm training host](adr/0009-warm-training-host.md) | Accepted |
| D10 | [Trunk-based CI/CD with test-gated deploys](adr/0010-trunk-based-ci-cd-with-test-gated-deploys.md) | Accepted |
| D11 | [Smoke-test gate + always-stable artifact (manifest v3)](adr/0011-smoke-test-gate-always-stable-artifact.md) | Accepted |
| D12 | [Training-step perf composition (torch.compile rejected on T4)](adr/0012-training-step-perf-composition.md) | Accepted |
| D13 | [Spot fan-out via AWS Batch (overrides D7 when BATCH_ACTIVE=true)](adr/0013-spot-fan-out-via-aws-batch.md) | Accepted |
| D14 | [Serving prediction cache and post-fork warm-up](adr/0014-serving-prediction-cache-post-fork-pre-warm.md) | Superseded by D27 |
| D15 | [Optuna tuning and Batch Spot fan-out](adr/0015-attention-nn-hyperparameter-tuning-via-optuna-batch-spot-fan-out.md) | Accepted |
| D16 | [External opportunity / quality / value signals (ff_opportunity, ESPN QBR, contracts)](adr/0016-external-opportunity-quality-value-signals.md) | Accepted |
| D17 | [Platform autodetection & per-arch optimization policy](adr/0017-platform-autodetection-per-arch-optimization-policy.md) | Accepted |
| D18 | [Live upcoming-week predictions via ESPN + S3 artifact build](adr/0018-live-upcoming-week-predictions-espn.md) | Accepted |
| D19 | [Split Batch training: GPU NN and CPU Ridge/LightGBM](adr/0019-split-batch-training-gpu-nn-cpu-ridge-lgbm.md) | Accepted |
| D20 | [Batch GPU execution path for the shared A/B harness](adr/0020-batch-gpu-execution-path-for-ab-harness.md) | Accepted |
| D21 | [Systematic knob + feature-family screens as stacked A/B-harness specs](adr/0021-systematic-doe-screens-on-ab-harness.md) | Proposed |
| D22 | [Warm pre-pulled GPU AMI for Batch cold-start](adr/0022-warm-prepulled-ami-cold-start.md) | Accepted |
| D23 | [React frontend built with esbuild into a committed bundle](adr/0023-react-frontend-esbuild-committed-bundle.md) | Accepted |
| D24 | [Shared comparison truth and pregame evaluation cohorts](adr/0024-fair-comparison-and-evaluation-cohorts.md) | Accepted |
| D25 | [Scoped agent guidance and incident retrieval](adr/0025-scoped-agent-guidance-and-incident-retrieval.md) | Accepted |
| D26 | [Coherent training-data releases and isolated live overlays](adr/0026-coherent-training-data-releases.md) | Accepted |
| D27 | [Versioned prediction, execution and serving contracts](adr/0027-versioned-prediction-and-execution-contracts.md) | Accepted |
| D28 | [Scheduled data maintenance and inference](adr/0028-scheduled-data-maintenance.md) | Accepted, opt-in |
| D29 | [Synthetic player-history diagnostics](adr/0029-synthetic-player-history-diagnostics.md) | Accepted |
| D30 | [Exact experiment result reuse](adr/0030-exact-experiment-result-reuse.md) | Accepted |
| D31 | [Versioned NFL rosters](adr/0031-versioned-nfl-rosters.md) | Accepted, opt-in |

## 4. Cross-Cutting Consequences

- **A position-specific change can stay local.** Shared loaders, targets,
  preparation and prediction contracts have multiple callers. Check
  [change scope](../src/scripts/scope_positions.py) before estimating retraining.
  Keep the position configs, fixtures and inference inputs aligned.
- **Feature checks have different purposes.** The temporal split and explicit
  allowlists help expose leakage. Clipping limits outliers after scaling.
  Validate feature availability and timing independently of clipping.
- **Model approval and serving release are separate.** A candidate can appear
  in `current` without approval. Model consumers use `stable` and
  `previous_stable`. A promotion or rollback alone leaves the published
  dashboard generation unchanged. [D11](adr/0011-smoke-test-gate-always-stable-artifact.md)
  covers model approval and [D27](adr/0027-versioned-prediction-and-execution-contracts.md)
  covers snapshot publication, consistency and rollout.
- **Reproducibility depends on inputs and execution.** Model bundles retain
  ordered features and fitted transforms. Benchmarks record phase timings.
  [D30](adr/0030-exact-experiment-result-reuse.md) allows eligible experiments
  to reuse complete fits and rescore predictions. Distinguish lookup time from
  the original fit time when reporting performance.
- **The two images have different dependencies.** Keep the generated training
  and serving requirements consistent with [pyproject.toml](../pyproject.toml).
  Serving must work without the training stack.

<a id="5-open-issues--follow-ups"></a>
<a id="5-open-issues-follow-ups"></a>

## 5. Open Issues and Follow-Ups

Use [TODO.md](../TODO.md) for ongoing work. One deliberate exception to seasonal
resets is the [kicker rolling window](../src/k/features.py). It uses earlier games
across seasons to increase the sample size. A change in team or role can make
that context stale. The [rolling helper](../src/shared/feature_build.py) shifts
the series before computing each window, excluding the current game.

## 6. References

### Source files by subsystem

| Responsibility | Start here |
|---|---|
| Inputs and features | [Loader](../src/data/loader.py), [preprocessing](../src/data/preprocessing.py), [splits](../src/data/split.py), [engineering](../src/features/engineer.py), [weather](../src/shared/weather_features.py) |
| Position configs | [QB](../src/qb/config.py), [RB](../src/rb/config.py), [WR](../src/wr/config.py), [TE](../src/te/config.py), [K](../src/k/config.py), [DST](../src/dst/config.py) |
| Model implementations | [Linear and tree models](../src/shared/models.py), [neural networks](../src/shared/neural_net.py), [losses and training](../src/shared/training.py) |
| Execution and prediction | [Training context](../src/training/context.py), [bundles](../src/prediction/bundle.py), [predictor](../src/prediction/predictor.py), [evaluation](../src/evaluation/) |
| Serving and clients | [Flask app](../src/serving/app.py), [routes](../src/serving/routes.py), [API contract](../src/contracts/api.py), [dashboard](../src/serving/frontend/README.md), [iOS](../ios/README.md) |
| Training infrastructure | [Image](../src/batch/Dockerfile.train), [launcher](../src/batch/launch.py), [training entrypoint](../src/batch/train.py), [Batch](../infra/batch/README.md), [EC2](../infra/ec2/README.md) |
| CI and deployment | [Tests](../.github/workflows/tests.yml), [training image](../.github/workflows/batch-image.yml), [deploy](../.github/workflows/deploy.yml), [ECS runbook](../infra/aws/README.md) |

### Related design docs

- [Method contracts](method_contracts.md) and [validation evidence](design-contracts-validation.md)
- [Batch design](batch_design.md) and [warm EC2 design](ec2_design.md)
- [Expert comparison](expert_comparison.md) and [RB feature history](rb_feature_history.md)
- [Archived designs](archive/README.md) for weather, recurrent networks and ensembles
- [Resolved incidents](../todo/fixed-archive.md) for evidence and recovery notes

### Commit timeline of inflection points

These milestones describe the implementation at the time. Later changes are
indexed in the [ADR changelog](adr/CHANGELOG.md).

| Commit | Phase | What changed |
|---|---|---|
| `974f00d` | Prototype | Monolithic local pipeline |
| `f400a5c` | Data | Knowledge cutoff set to 2012 (D1) |
| `99d7086` | Modeling | Attention V4 + model consolidation (D2, D4) |
| `fe507e0` | Modeling | Softplus → clamp output constraints (D5) |
| `18170a6` | Modeling | Gated TD head + allowlist refactor (D5, D6) |
| `f343c20` | Modeling | LightGBM added (D3) |
| `eedacfc` | Infra | SageMaker attempt |
| `57d52f9` | Infra | Pivot to AWS Batch (D7) |
| `0e814a1` | Infra | Docker optimization — two images (D8) |
| `4145257`, `8a50eec` | Infra | Batch cold-start stack (D9) |
| `ffb3119` | Infra | CI/CD + test gating + final batch infra (D10) |
| `cc0c627` | Modeling | DST attention NN + migrate DST targets from 5 mixed-bucket heads to 10 raw stats (D2, D4, D5) |
| `2500ecc` | Modeling | Per-position `POSITION_CONFIG.attn_static_features` allowlist — rolling/EWMA/trend features blocked from the attention-NN static branch (D4, D6) |
| `801b61a` | Modeling | K nested attention — outer over games + inner per-kick pool; attention now covers all six positions (D4) |
| `c7fa2d7` | Infra | Smoke-test gate + manifest v2 (stable/current/previous + history[5]) + S3 bucket versioning (D11) |
| `8c42e88` | Infra | ECS force-rollover after train so promoted artifacts get loaded (D11 closure) |
| `a533990` | Serving | PPR / Half-PPR / Standard end-to-end scoring switch (D2 extension) |
| `20cda09`, `668fa81` | Repo | Layout reorganization; `src/{POS}/` → `src/{pos}/` rename + symbol prefix drop |
| `48ef419` | Training | Feather cache + async DataLoader + cuDNN benchmark + phase timings (D12 wins) |
| `3167b56` | Training | `torch.compile` short-circuit — +32% on T4 (D12 rejection) |
| `0c66171` | Modeling | K/DST eval totals use signed/tiered aggregator (was reporting bogus `total_r2`) |
| `dff43fb` | Modeling | Drop K `ATTN_L1_FEATURES` — K now matches DST/skill convention (D4, D6) |
| `349aa4a` | Training | Static-pad attention (−30% attn train) + disk-backed feature-engineering cache (−86× on prepare_data hits) (D12) |
| `056423b` | Serving | Benchmark History tab — per-PR rows fetched from S3 at boot, auto-updates without redeploy |
| PR #215 | Infra | `infra/batch/` provisioning scripts (CE/JQ/JD/IAM) for Spot fan-out (D13) |
| PR #216 | Infra | `batch-image.yml` cold-start opts — ECR pull-through cache + SOCI v2 lazy-load (D13) |
| PR #217 | Infra | `train-batch.yml` workflow + `train-ec2.yml` gate on `BATCH_ACTIVE` + `launch.py --skip-upload` (D13) |
| PR #1069 | Serving | Live upcoming-week predictions homepage (new default tab) — ESPN-sourced slate, QB/RB/WR/TE projections for the next unplayed week (D18) |
