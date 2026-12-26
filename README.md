# Fantasy Football Weekly Points Predictor

This project forecasts weekly NFL performance for quarterbacks, running backs,
wide receivers, tight ends, kickers and team defenses. It predicts individual
stats, then scores them for Standard, Half-PPR or Full PPR leagues. The same
projection can support all three formats without retraining.

[Run locally](#quick-start) · [Read the results](#evaluation) ·
[Explore the architecture](docs/ARCHITECTURE.md) · [Find the code](#repo-layout)

## What it Does

The [Flask and React dashboard](src/serving/frontend/src/App.jsx) groups
pages by task.

| Section | What you can do |
|---|---|
| Players | Compare upcoming projections and look up past results by player and week. |
| Accuracy | Follow published pregame forecasts in **2026 season tracker**. Inspect historical scores in **Model accuracy** or compare shared stats in **Models vs experts** and **Weekly accuracy**. |
| Models | Use the [model guide](src/serving/frontend/src/views/ModelGuide.jsx) to interpret the four forecast columns and inspect their architecture. |
| Project | Browse training runs, release notes and the project wiki. |

For example, a receiver projected for 60 yards and four catches with no
touchdowns or lost fumbles scores 6 points in Standard, 8 in Half-PPR and 10 in
Full PPR. The [scoring function](src/shared/aggregate_targets.py) uses these
position-specific inputs.

| Position | Predicted stats |
|---|---|
| QB | Passing and rushing yards and touchdowns, interceptions, lost fumbles |
| RB | Rushing and receiving yards and touchdowns, receptions, lost fumbles |
| WR, TE | Receiving yards and touchdowns, receptions, lost fumbles |
| K | Field-goal points by kick distance, extra points, missed field goals and missed extra points |
| D/ST | Sacks, interceptions, fumbles recovered and forced, safeties, defensive touchdowns, blocked kicks, special teams touchdowns, points and yards allowed |

Kicker and defense scores stay the same across formats. Missed kicks cost
points. Team defenses earn tier bonuses for points and yards allowed.

## Research Question

When do neural networks with separate prediction heads or attention over
past games outperform a linear model? Each position compares Ridge regression,
a PyTorch neural network with a shared backbone and one head per stat, an
attention variant that reads game histories, and LightGBM. The
[benchmark example](#evaluation) shows how the differences vary by position.

## Architecture at a glance

1. **Prepare the data.** Combine [nflverse](https://github.com/nflverse) game
   statistics with participation, roster, injury, matchup, weather and betting
   information. Build features and split by season. A
   [data release](docs/adr/0026-coherent-training-data-releases.md) ties the
   inputs and split files together.
2. **Train and evaluate.** Fit each model to raw stats. Use validation Full
   PPR root mean squared error (RMSE) to [select Ridge penalties, neural
   checkpoints and LightGBM tree counts](agent-guides/modeling.md#training-selection-and-tuning).
   Record both per-stat errors and fantasy-point metrics.
3. **Publish projections.** After model validation, an offline builder generates
   predictions for the dashboard. The [serving image](Dockerfile) reads verified
   snapshots with runtime inference disabled. A local checkout can also run
   inference from trained model files.

## Quick Start

Follow [Setup](SETUP.md) for the virtual environment, platform requirements
and CUDA alternative. For a fresh CPU environment, install the development
dependencies from the repository root. If you already installed a manifest
during setup, skip the install command.

```bash
python -m pip install -r requirements-dev.txt
python -m pytest -m unit
```

[Prepare the data](SETUP.md#first-time-data-pull-and-split) before training.
Start with one position. The first command previews the plan without training.

```bash
python -m src.benchmarking.benchmark RB --dry-run
python -m src.benchmarking.benchmark RB --no-sync
```

Omit `RB` to train all six positions. The benchmark writes local model files
and a [history record](benchmark_history/). `--no-sync` skips the S3 history
upload. It still replaces local outputs, so use the
[A/B harness](src/tuning/ab_harness.py) for isolated experiments.

**Before launching the dashboard**, follow the [local serving instructions](SETUP.md#run-the-flask-app-locally)
to copy the complete RB model directory from `rb/outputs/models/` to
`src/rb/outputs/models/` in a fresh checkout. Then start Flask and open
[the dashboard](http://127.0.0.1:5050/).

```bash
python -m src.serving.app
```

See [benchmark options](SETUP.md#run-benchmarks) for walk-forward evaluation
and [test instructions](SETUP.md#run-tests) for the full suite.

## Evaluation

The **2026 season tracker** (`#season-accuracy`) grades the last production
feed update before each scheduled kickoff. Choose a position and scoring
format, then expand a week to inspect individual publication times and
coverage. A game can have results for only some projected players. Scores
use the player-weeks shared by all four models, including genuine zeroes.
See the [selection and grading rules](docs/adr/0018-live-upcoming-week-predictions-espn.md#published-forecast-tracker).

Accuracy reports default to **RMSE**. A miss of ten points contributes four
times as much squared error as a miss of five points. Mean absolute error
(MAE) gives that larger miss twice the weight. Both are in fantasy points,
and lower is better.

The [regression benchmark](src/config.py) uses 2012 for historical context,
trains on 2013–2023 (2015–2023 for kickers), validates on 2024 and scores 2025.
Earlier A/B decisions used 2025 outcomes. See [training policy comparisons](SETUP.md#compare-training-policies)
for the separate development and confirmation seasons.

The [October 19, 2026 Batch run](benchmark_history/2026-10-19T07-05-04_ffeb32a_train-39212097772-1.json)
at `ffeb32a` predates the RMSE selection defaults. Its `elite_top24` cohort
selects up to 24 players or defenses per position by their **prior season's mean points** on the
shared scoring components. Each row shows the number of regular-season
player-weeks (team-weeks for D/ST) and **RMSE in Full PPR points**.

| Position | Observations | Ridge | Neural net | Attention net | LightGBM |
|---|---:|---:|---:|---:|---:|
| QB | 280 | 7.66 | 7.50 | 7.65 | 7.57 |
| RB | 347 | 8.79 | 8.25 | 8.14 | 8.11 |
| WR | 325 | 8.20 | 8.05 | 8.07 | 8.04 |
| TE | 337 | 6.82 | 6.89 | 6.83 | 6.75 |
| K | 305 | 5.22 | 5.48 | 5.35 | 5.21 |
| D/ST | 408 | 5.47 | 5.47 | 5.40 | 5.50 |

In this run, the attention model's RMSE was 0.65 points lower than Ridge's
for running backs and 0.13 points higher for kickers. The JSON includes
MAE, signed bias, sample counts and scoring components under
`results[].cohorts.elite_top24`. The older
[July 4](benchmark_history/2026-07-04T22-33-39_6590a2a.json) and
[July 13](benchmark_history/2026-07-13T10-49-31_40b08a1.json) runs predate the
current comparison rules and use different evaluation populations.

**Comparing against experts.** The dashboard compares the same regular-season
player-weeks using only [components shared by the forecasts and actuals](src/shared/comparison_scoring.py).
For example, D/ST comparisons exclude points allowed because providers define
them differently. Missing inputs and all-zero provider placeholders count as
unavailable. The headline groups use pregame depth charts or prior-season
performance, so the forecasts being graded cannot select their own sample.

**Models vs experts** grades ESPN and RotoWire where eligible. NFL.com offense
duplicates RotoWire at inconsistent capture times, and its kicker projections
lack the necessary components. The verdict compares the model used to rank
players in [Upcoming projections](src/contracts/api.py) with the best expert. Both
player-clustered 95% intervals for the paired differences in RMSE and MAE
must exclude zero in the same direction. The best of the four models is
shown for context. Season leaders and the expert-selected reference have
no verdict. See [ADR-0024](docs/adr/0024-fair-comparison-and-evaluation-cohorts.md)
for coverage, fallbacks and uncertainty rules.

## Repo Layout

| Task | Start here |
|---|---|
| Load data and build features | [Data](src/data/), [feature engineering](src/features/engineer.py), [season and scoring settings](src/config.py) |
| Find a position's configuration | [QB](src/qb/config.py), [RB](src/rb/config.py), [WR](src/wr/config.py), [TE](src/te/config.py), [K](src/k/config.py), [D/ST](src/dst/config.py) |
| Trace training and predictions | [Pipeline](src/shared/pipeline.py), [training](src/training/), [prediction](src/prediction/), [evaluation](src/evaluation/) |
| Compare models or run an experiment | [Benchmark](src/benchmarking/benchmark.py), [tuning and ablations](src/tuning/), [analysis](src/analysis/) |
| Follow a release | [Build plans](src/orchestration/), [Batch jobs](src/batch/), [artifacts](src/artifacts/), [operator tools](src/scripts/) |
| Change the app | [Flask](src/serving/app.py), [React](src/serving/frontend/README.md), [API contracts](src/contracts/), [iOS](ios/README.md) |
| Check a change | [Tests](tests/), [coverage policy](codecov.yml), [contributor guidance](AGENTS.md) |

## Deeper Reading

- [Architecture and decision log](docs/ARCHITECTURE.md) and [decision history](docs/adr/CHANGELOG.md)
- [Data sources](data/README.md), [trained models](models/README.md) and [analysis scripts](notebooks/README.md)
- [Method contracts](docs/method_contracts.md) and [training build plans](docs/training-build-plans.md)
- [Expert comparison research](docs/expert_comparison.md) and [archived designs](docs/archive/README.md)
- [Open work](TODO.md) and [resolved incidents](todo/fixed-archive.md)

## Full-Stack Engineering

### AWS Infrastructure

The [training image](src/batch/Dockerfile.train) runs on
[AWS Batch](infra/batch/README.md) or the [EC2 rollback host](infra/ec2/README.md).
The release process validates candidate models before promotion. An offline job
builds a complete prediction snapshot. The [ECS service](infra/aws/README.md)
loads that snapshot as a unit, keeping model execution out of web requests.
[ADR-0027](docs/adr/0027-versioned-prediction-and-execution-contracts.md)
describes the version checks and recovery rules.

### GitHub CI/CD

- [Tests](.github/workflows/tests.yml) run lint, check the committed React
  bundle and select pytest shards based on changed paths.
- After a successful [training image build](.github/workflows/batch-image.yml),
  `BATCH_ACTIVE=true` selects [Batch](.github/workflows/train-batch.yml).
  Otherwise the automatic route uses [EC2](.github/workflows/train-ec2.yml).
  [Change detection](src/scripts/scope_positions.py) selects affected positions.
  `BATCH_SPLIT_ACTIVE=true` separates GPU and CPU training in Batch, then
  combines their outputs before publication.
- [Deployment](.github/workflows/deploy.yml) watches serving code and the
  Markdown files in the in-app wiki, including this README. The
  [upcoming-week refresh](.github/workflows/refresh-upcoming-week.yml) and
  [scheduled maintenance runbook](infra/maintenance/README.md) cover forecast
  updates independently of model training.
