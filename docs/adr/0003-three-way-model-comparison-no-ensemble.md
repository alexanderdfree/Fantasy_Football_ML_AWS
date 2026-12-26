# ADR-0003: Three-way model comparison, no ensemble

**Status:** Accepted

**Decision.** Compare three model families independently for each position.
Ridge and LightGBM each have one column. The neural family has two, a base
network and a network with game-history attention. Each produces a separate
projection.

**Context.** The comparison asks which approach works best for a given
position and cohort. A single blended score would hide the contributions of
the individual models.

**Validation objective.** Production Ridge, NN, and LightGBM select raw-stat models on validation PPR fantasy-point RMSE (`ridge_selection_metric` / `nn_selection_metric` / `lgbm_selection_metric = "fantasy_rmse_ppr"`; NN details in ADR-0002). Ridge uses expanding-window CV and cached per-target candidate predictions, including fixed special heads; two coordinate sweeps over each coarse/refined grid select target-specific alphas against the mean fold PPR RMSE. LightGBM fits the configured tree budget with its unchanged raw-stat loss, then uses two coordinate sweeps over per-head tree prefixes to minimize aggregate validation PPR RMSE; its per-head raw RMSE initializes the search only. These are bounded coordinate searches, not exhaustive joint optima. Selected tree counts survive save/load, and unselected trees are trimmed from served artifacts. LightGBM Optuna/pruning averages PPR RMSE across folds and seeds in the `lgbm_ppr_rmse_v1*` study namespace (ADR-0015). Validation/test separation, stat diagnostics and other scoring formats are retained. The legacy `raw_mae` / `per_target` selectors remain available for explicit comparisons (`src/tuning/ab_classical_selection.py`).

**Options considered.**

| Option | What it answers | What it costs |
|---|---|---|
| Ensemble (weighted average) | Can a blend reduce error? | Requires choosing and validating weights |
| Stacking (meta-model) | Can a second model combine the forecasts? | Requires out-of-fold predictions and another fit |
| Independent comparison (chosen) | How does each model perform? | Leaves any benefit from combining forecasts untested |

**Chosen approach.** Ridge provides a linear baseline, with configured
exceptions such as [RB's gated ordinal TD models](../../src/rb/config.py).
LightGBM tests boosted trees on tabular inputs. The base NN uses tabular
features, while the [attention NN](0004-attention-over-game-history.md)
combines a separate static allowlist with game sequences. Compare them on
[common player-weeks and scoring components](0024-fair-comparison-and-evaluation-cohorts.md).
Performance by position depends on the split, metric and cohort.

The [Upcoming projections ranking chain](../../src/contracts/api.py) starts with LightGBM
for RB/WR, Ridge for K and attention for QB/TE/DST. It supplies the served
model used for [comparison verdicts](0024-fair-comparison-and-evaluation-cohorts.md#uncertainty-and-winner-rule).
Report a fallback when the preferred model has no graded forecasts.

**Rejected.** A weighted ensemble or learned stack would answer a different
question. Selecting one model for a ranking view preserves the independent
forecasts. Running multiple training seeds in parallel also preserves them.

**References.** [src/shared/models.py](../../src/shared/models.py) (`RidgeMultiTarget`, `LightGBMMultiTarget`), [src/shared/neural_net.py](../../src/shared/neural_net.py), [src/shared/pipeline.py](../../src/shared/pipeline.py). LightGBM added in commit `f343c20`.

## Addendum (2026-06-08): TabPFN as an opt-in, default-off comparison variant — upgraded v2 → TabPFN-3

`TabPFNMultiTarget` ([src/shared/models.py](../../src/shared/models.py)) adds [TabPFN](https://www.nature.com/articles/s41586-024-08328-6) — a *pretrained* transformer foundation model for tabular data — as a per-target regressor that mirrors the `LightGBMMultiTarget` interface and slots into the same holdout-path comparison (`train_tabpfn` flag). **This does not change the decision above:** TabPFN is one more *independent* column, not an ensemble/stack; the per-architecture comparison is preserved.

It ships **disabled for every position** (`PositionConfig.train_tabpfn=False`), and `tabpfn` is intentionally **not** in any requirements file — so production never trains, serves, or displays it, and the import is lazy (CI without the package is unaffected). It exists as ready-to-use infrastructure, not a live model.

**Pinned to the TabPFN-3 line (2026-06-08).** Originally added on the open-weights **v2** line (`tabpfn==2.2.1`); upgraded to **TabPFN-3** — the `tabpfn` 8.x package default (`model_path='auto'`) and the genuine latest in the line (v2 → 2.5 → 2.6 → 3). TabPFN-3 is *faster and stronger* than the intermediate 2.5 (~20× faster forward pass via KV-cached predict + row-chunking; pareto-dominant on the TabArena benchmark — [report](https://priorlabs.ai/technical-reports/tabpfn-3)). Crucially it runs every position **in-regime**: its envelope (≤~1M rows; up to ~2k features at lower row counts) covers the largest split (WR, 25,344 rows × 112 feats), so the v2-era `ignore_pretraining_limits` hack and the PCA-under-cap knob are no longer needed (kept only for unusually wide inputs). The 8.x `TabPFNRegressor` takes the same kwargs the wrapper passes except `n_jobs`, which 8.x renamed to `n_preprocessing_jobs` (CPU-preprocessing parallelism) — the wrapper was updated to the new name; otherwise the model code is unchanged.

**Pilot finding (TabPFN-3, WR, single seed, 2026-06-08).** With `train_tabpfn=True` on WR, TabPFN-3 posted the **best total FP MAE of any model — 3.912** (holdout), *beating* the Attention NN incumbent (3.989), LightGBM (4.105), the base NN (4.065), and Ridge (4.119) — a flip from the v2 pilot, where TabPFN was 2nd (4.004) and lost to the Attention NN. It was best per-target on **receiving TDs (0.241), yards (19.124), and receptions (1.257)** (2nd on fumbles), best on the weekly backtest (3.942 MAE), and 2nd on Top-12 hit rate (0.366 vs LightGBM's 0.370). In-regime it is also fast — **~90 s to fit vs ~355 s in the v2 pilot** (and faster than this run's Attention NN at ~145 s), running the 25,344-row set inside its envelope (no `ignore_pretraining_limits`). Ridge (4.119) and LightGBM (4.105) reproduced their v2-pilot numbers exactly. Verifying identical inputs would also require checking the underlying frames, splits and configuration. **Caveats:** single seed (the NN baselines wobble ~0.03 run-to-run, so treat the ~0.08 margin over the Attention NN as suggestive, not multi-seed-confirmed), and TabPFN is *transductive* (a deployed artifact carries the train set and runs a forward pass per inference).

**Why still off.** It now *wins* the pilot, so performance is no longer the reason — the **license** is: TabPFN-3 weights are non-commercial (below), so it **cannot be served** regardless of accuracy. It stays a benchmark-only comparison column. (Were it servable, this result would warrant a multi-seed, all-position evaluation before promoting it.)

**License — now non-commercial; never servable.** The v2 weights were under the *Prior Labs License* (Apache-2.0 + §10 attribution), which *permitted* serving with an attribution badge. **TabPFN-2.5/2.6/3 weights ship under a non-commercial license** (`tabpfn-3-license-v1.0`: research / limited internal evaluation only — **no commercial or production use**), and downloads require accepting the license + a Prior Labs account token (`TABPFN_TOKEN`; headless via [ux.priorlabs.ai](https://ux.priorlabs.ai)). So this variant is now **internal-benchmark-only and cannot be promoted to the served product** — the open-weights **v2** checkpoint remains the only TabPFN that could legally be served. Acceptable because the variant is dormant by design.

**To enable later (benchmark only):** set `train_tabpfn=True` on a position's `POSITION_CONFIG`, `pip install tabpfn` (8.x → TabPFN-3), accept the license and export `TABPFN_TOKEN`. Locally, run via a uv overlay without mutating the shared venv: `TABPFN_TOKEN=… uv run --no-sync --project <repo> --with tabpfn python -m src.wr.run_pipeline`. To pin the intermediate 2.5 instead, point `model_path` at the `Prior-Labs/tabpfn_2_5` checkpoint in `_new_regressor` — but 3 dominates 2.5 for 112-feature / 25k-row data.

**Tuning levers (per position, 2026-06-08).** Beyond `tabpfn_n_estimators` / `tabpfn_pca_components` / `tabpfn_ignore_pretraining_limits`, `PositionConfig` exposes `tabpfn_softmax_temperature` (predictive-distribution calibration), `tabpfn_auto_scale_n_estimators` (set `False` to honor `n_estimators` exactly), and `tabpfn_inference_config` (a dict passthrough to TabPFN's advanced `InferenceConfig` — e.g. `REGRESSION_Y_PREPROCESS_TRANSFORMS` for skewed targets). All default to TabPFN's own values, so they are inert until changed; they thread `PositionConfig → build_pipeline_config → _build_tabpfn → TabPFNMultiTarget → _new_regressor`.

## Changelog

- **2026-12-26** — PR #1568 makes PPR RMSE the primary selector for Ridge and LightGBM under the September 24 decision recorded in ADR-0002. Keep the legacy searches for matched comparisons. The historical cohort regressions below still require assessment on the candidate revision.
- **2026-09-18** — **Held production flip (PR #1568).** Ridge alpha selection and LightGBM tree-prefix selection move to validation PPR fantasy-point RMSE (`ridge_selection_metric` / `lgbm_selection_metric = "fantasy_rmse_ppr"` for all six positions), preserving raw-stat fitting, temporal CV and artifact replay; `raw_mae` / `per_target` stay as explicit comparison arms. The "Validation objective" paragraph above records the intended policy. Not merged until the dual-metric + protected-cohort gate passes (ADR-0002, 2026-09-18): every classical gain in the 36-cell evidence fails a protected cohort (e.g. QB/RB LightGBM `weekly_reference_top24` RMSE worse in 3/3 seeds).
- 2026-07-06 · The NextWeek board's default "rank" sort now uses **per-position best-ranker head selection**: LightGBM ranks RB/WR (it beats the attention head on lineup regret in 4/4 rolling-origin seasons vs RotoWire — [todo/expert-gap-investigation-2026-06.md](../../todo/expert-gap-investigation-2026-06.md) §3); other positions keep the attention-first chain. This *selects* one independent comparison column per position — no blending — so the decision is unchanged. (PR pending)
- **2026-06-30** — Doc-nit: the Decision's "LightGBM … falls apart on K/DST" reflects the decision-time read. Current benchmarks show LightGBM is **best/tied-best on DST R²** and 2nd-best on K (every model has ≈0 R² on K); the neural nets are the weak DST/K models. These rankings describe the benchmarks available on this date.
- 2026-06-08 · Added `TabPFNMultiTarget` as an opt-in, default-off 5th model variant (dormant infrastructure; not in prod). Decision unchanged — independent comparison, no ensemble. (PR for the TabPFN model variant)
- 2026-06-08 · v2 → TabPFN-3 upgrade (#1079; best on the WR pilot at 3.912 FP MAE) + per-position tuning levers exposed (`tabpfn_softmax_temperature` / `tabpfn_auto_scale_n_estimators` / `tabpfn_inference_config`, inert defaults). Still default-off, non-commercial / benchmark-only.

- 2026-12-26 · Retire the unused ElasticNet training and CV branches. Keep Ridge, both neural families, LightGBM and the separate opt-in TabPFN benchmark.
