# notebooks/

Keep new diagnostics in [src/analysis/](../src/analysis/). Run modules from the
repository root after [preparing the data](../SETUP.md#first-time-data-pull-and-split).
Check the script's inputs and outputs first. Some diagnostics train models.

## Where the analysis code lives

| Command | Inputs and effects |
| --- | --- |
| [`python -m src.analysis.analysis_dst_rare_dispersion`](../src/analysis/analysis_dst_rare_dispersion.py) | Builds DST data and prints rare-event dispersion on training seasons. No training. |
| [`python -m src.analysis.analysis_shap_lgbm QB`](../src/analysis/analysis_shap_lgbm.py) | Requires SHAP and a trained LightGBM model. Reads `qb/outputs/models/`, writes plots and a ranking under `qb/outputs/`. Use `--output-dir` to select a different outputs directory. |
| [`python -m src.qb.diagnose_outliers`](../src/qb/diagnose_outliers.py) | Trains Ridge and NN models and writes a timestamped Markdown and JSON report under `analysis_output/`. |
| [`python -m src.rb.analyze_errors`](../src/rb/analyze_errors.py) | Runs the full RB pipeline and prints errors by subgroup. `--no-plots` skips the diagnostic plots but still trains and can overwrite model files. |

## Why no notebooks

The project uses rerunnable scripts so inputs, model settings and outputs can
be reviewed alongside the code. Use the [benchmark](../src/benchmarking/benchmark.py)
for a fresh fit and the [parallel A/B harness](../src/tuning/ab_harness.py)
for comparisons with isolated outputs. For saved-checkpoint diagnostics, see
[synthetic histories](../docs/adr/0029-synthetic-player-history-diagnostics.md)
and [exact result reuse](../docs/adr/0030-exact-experiment-result-reuse.md).
