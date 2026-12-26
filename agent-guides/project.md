# Project layout

## Project shape (six-position symmetry)

Each position has a package under `src/` and matching tests under `tests/`.
Use [QB](../src/qb) as a starting point for QB/RB/WR/TE. Check [K](../src/k)
and [DST](../src/dst) separately. Both prepare their own data and have distinct
attention inputs. All six train an attention NN.

| Position file | What to check |
|---|---|
| `config.py` | Production `POSITION_CONFIG`, including feature lists, heads, losses and hyperparameters. `CONFIG_TINY` supplies test overrides. |
| [position_data.py](../src/shared/position_data.py) | Offense filters and raw-stat targets, K/DST data bindings and fold preparation |
| `features.py` | Position-specific feature engineering and imputation |
| `data.py` and `targets.py` (K/DST only) | Native source reconstruction and position-specific targets |
| `run_pipeline.py` | Bind `run()` and `run_cv()` to the [shared runners](../src/shared/run_pipeline_factory.py) |

For a shared change, trace [configuration](../src/shared/position_config.py)
through [pipeline assembly](../src/shared/position_pipeline.py), the
[registry](../src/shared/registry.py) and every relevant training and prediction
path. Check the [model contracts](modeling.md) for per-position exceptions.

## Where to edit

[ADR-0027](../docs/adr/0027-versioned-prediction-and-execution-contracts.md)
describes the module boundaries. Import each implementation directly from
its owning package.

| Task | Start here |
|---|---|
| Season boundaries, positions, scoring dictionaries, `TOP_K_RANKING` | [src/config.py](../src/config.py) |
| Source adapters, loading, preprocessing, temporal splits and releases | [src/data/](../src/data), especially `loader.py`, `preprocessing.py`, `split.py` and `release.py` |
| General features and history arrays | [engineer.py](../src/features/engineer.py) and [feature_build.py](../src/shared/feature_build.py) |
| Training, holdout and cross-validation | [pipeline.py](../src/shared/pipeline.py), [NN trainer and losses](../src/shared/training.py), [resolved recipes, run contexts, outputs and reuse](../src/training) |
| Model implementations | [models.py](../src/shared/models.py) for linear, tree, baseline, two-stage and ordinal models, [neural_net.py](../src/shared/neural_net.py) for NN factories, attention and gates |
| Fantasy scoring, reports and comparisons | [aggregate_targets.py](../src/shared/aggregate_targets.py), [metrics and evaluation records](../src/evaluation), [position reports](../src/shared/evaluation.py), [backtests](../src/shared/backtest.py) and [comparison rules](validation.md#evaluation-cohorts) |
| Model bundles, frame preparation and inference | [src/prediction/](../src/prediction), including `bundle.py`, `frames.py`, `predictor.py`, `historical.py`, `build_snapshot.py` and `upcoming.py` |
| Build plans, artifact publication and scheduled updates | [src/orchestration/](../src/orchestration), [src/artifacts/](../src/artifacts) and [src/maintenance/](../src/maintenance) |
| API contracts and HTTP endpoints | [src/contracts/](../src/contracts), [Flask factory](../src/serving/app.py) and [HTTP adapter](../src/serving/state.py) for [snapshot state](../src/artifacts/snapshot_state.py) |
| Benchmarks, tuning, diagnostics and operator commands | [src/benchmarking/](../src/benchmarking), [src/tuning/](../src/tuning), [src/analysis/](../src/analysis) and [src/scripts/](../src/scripts) |

The root [models/](../models) directory documents artifacts.
`TabPFNMultiTarget` is an optional, disabled internal benchmark variant
(TabPFN-3, `tabpfn` 8.x default). Keep it out of production training,
serving and displays per [ADR-0003](../docs/adr/0003-three-way-model-comparison-no-ensemble.md).

Production serves [read-only snapshots](../src/artifacts/snapshot_runtime.py).
Build features and run inference upstream. Change dependency manifests through
[pyproject.toml](../pyproject.toml) and [the generator](../src/packaging/dependencies.py),
including the serving-only subset in `requirements-serving.txt`.

Edit dashboard sources under [src/serving/frontend/](../src/serving/frontend).
Run `npm ci` and `npm run build` there, then commit the generated
`src/serving/static/js/app.js` with the source change. Never edit the bundle
by hand. The `frontend-bundle` job checks freshness.

## Retraining scope

Put tuners and ablations in `src/tuning/`. A tuner change under
[src/batch/](../src/batch) once triggered unnecessary GPU work (#280).
Most Batch edits retrain all six positions. The current exceptions are paths
containing `tune` or `ablate` and the top-level Batch files `launch.py`,
`benchmark.py` and `build_and_push.sh`. If an excluded change alters training,
flag the need for an authorized manual run.

Check [scope_positions.py](../src/scripts/scope_positions.py) for the exact
rules. Training scope, local benchmark requirements and CI test shards differ.
For a committed branch, preview training scope from the repo root.

```sh
git diff --name-only origin/main...HEAD | python -m src.scripts.scope_positions
```

Use `--mode benchmark` or `--mode test` for the other two checks.

## Adding a position

1. Copy the closest position package. Adapt its loader, features, targets,
   scoring, configuration and both runner entrypoints. Add `tests/{pos}/`.
2. Extend [Position](../src/shared/position.py), `src/config.py` and the
   dependency-free list in `scope_positions.py`. Registry dispatch and
   [Batch training](../src/batch/train.py) use `Position.values()` via the registry.
3. [Shared detection](../.github/workflows/_detect-positions.yml) reads the
   default position list from `scope_positions.py`. Check dispatch validation,
   downstream matrices, prediction and API consumers for fixed position sets.
4. Run the [scope tests](../tests/scripts/test_scope_positions.py),
   [registry checks](../tests/shared/test_registry.py), affected
   position tests and [production-path validation](validation.md#production-path).
