# models/

This directory documents the model lifecycle. Keep trained weights out of Git.

## Where artifacts live

| Stage | Location and purpose |
| --- | --- |
| Local training | From the repository root, `python -m src.qb.run_pipeline` and the default single-split benchmark write to `qb/outputs/models/`. [RunContext](../src/training/context.py) resolves `<output_root>/<pos>/outputs/` and defaults to the working directory. |
| Local inference | The [inference registry](../src/shared/registry.py) reads `src/<pos>/outputs/models/`, also used by [model sync](../src/artifacts/model_sync.py). A benchmark in the repository root alone leaves this directory unchanged. See [local Flask setup](../SETUP.md#run-the-flask-app-locally). |
| Model publication | With the default S3 prefix, [publication](../src/artifacts/publication.py) uses `models/releases/v3/<POS>/manifest.json` and versioned archives below `history/`. The position is uppercase. |
| Production serving | The [snapshot builder](../src/prediction/build_snapshot.py) captures approved models and builds predictions off-container. The [serving runtime](../src/artifacts/snapshot_runtime.py) reads a verified generation selected via `models/predictions_cache/current.json` or a pinned generation. It runs without loading weights. |

The model manifest's `stable` entry passed smoke validation. The only approved
fallback for model sync is `previous_stable`. The `current` and `previous` slots
record upload history and cannot establish approval. A training-triggered
snapshot build must match the exact model keys it captured.

## Model class implementations

- [Tabular models](../src/shared/models.py) include Ridge, ElasticNet, LightGBM,
  two-stage regression and baselines.
- [Neural networks](../src/shared/neural_net.py) include the multi-head backbone,
  gated heads and attention over game history.

## Model configurations

Each position defines its production recipe in `POSITION_CONFIG` —
[QB](../src/qb/config.py), [RB](../src/rb/config.py), [WR](../src/wr/config.py),
[TE](../src/te/config.py), [K](../src/k/config.py) and [DST](../src/dst/config.py).

## Loading entry points

[Training outputs](../src/training/effects.py) include fitted models, scalers
and [bundle descriptors](../src/prediction/bundle.py). For example, the two
QB neural nets write `qb_multihead_nn.pt` and `qb_attention_nn.pt`. Keep the
full matching directory together. [Predictor](../src/prediction/predictor.py) verifies and
loads each family using its declared inputs and preprocessing. See
[ADR-0027](../docs/adr/0027-versioned-prediction-and-execution-contracts.md)
for compatibility, publication and rollback rules.
