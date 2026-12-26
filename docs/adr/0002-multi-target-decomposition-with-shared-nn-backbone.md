# ADR-0002: Multi-target decomposition with shared NN backbone

**Status:** Accepted

**Decision.** Predict the component statistics for each position. The base and
attention neural networks each share a backbone across their own target heads.
Every head learns its own label. The [scoring function](../../src/shared/aggregate_targets.py)
converts predictions to fantasy points for validation, reporting and display.
There is no fantasy-total training target or auxiliary total loss.

Target definitions must agree across data sources and seasons. DST
`yards_allowed` uses net offense, calculated as gross passing yards plus
rushing yards plus nflverse's signed-negative `sack_yards_lost`. K counts
blocks in `fg_misses` and `xp_misses`. The modern weekly feed reports blocks
separately, so the loader adds them to misses to match the pre-2025 play-by-play
path. These label corrections require a new benchmark baseline even though
the head shapes and scoring coefficients stayed the same.

| Pos | Targets |
|---|---|
| QB | `passing_yards`, `rushing_yards`, `passing_tds`, `rushing_tds`, `interceptions`, `fumbles_lost` |
| RB | `rushing_tds`, `receiving_tds`, `rushing_yards`, `receiving_yards`, `receptions`, `fumbles_lost` |
| WR | `receiving_tds`, `receiving_yards`, `receptions`, `fumbles_lost` |
| TE | `receiving_tds`, `receiving_yards`, `receptions`, `fumbles_lost` |
| K | `fg_yard_points`, `pat_points`, `fg_misses`, `xp_misses` |
| DST | `def_sacks`, `def_ints`, `def_fumble_rec`, `def_fumbles_forced`, `def_safeties`, `def_tds`, `def_blocked_kicks`, `special_teams_tds`, `points_allowed`, `yards_allowed` |

The four K heads are counts or sums. The aggregator applies the signs
`[+1, +1, -1, -1]` in the order above. DST changed from five mixed scoring
buckets (including `defensive_scoring` and `pts_allowed_bonus`) to ten raw
targets in `cc0c627`. The aggregator combines eight event counts with
[points- and yards-allowed tiers](../../src/dst/targets.py). Both K and DST use
the same scoring rules across formats.

**Context.** A passing yard and a receiving TD have very different scales and
frequencies. Raw-stat heads keep the errors interpretable in native units,
such as yards per game. The previous labels, including
`passing_floor = passing_yards × 0.04` and
`td_points = pass_TD × 4 + rush_TD × 6`, baked scoring into the labels.

**Options considered.**

| Option | Complexity | MAE interpretability | Scoring-format flexibility |
|---|---|---|---|
| Single-target NN predicting total fantasy points | Low | Low | None (retrain per format) |
| Fantasy-point-component heads (`passing_floor`, `td_points`, …) | Medium | Medium (points, ambiguous) | None (formats baked in) |
| Shared backbone + raw-stat heads + post-aggregation (chosen) | Medium | High (yards / TDs / receptions) | Full (aggregator takes `scoring_format` arg) |

**Chosen approach.** The backbone learns shared signals such as health, role
and opportunity. Individual heads specialize in events measured on different
scales. [ADR-0005](0005-output-constraint-stack.md) describes the per-head
losses and weights. The attention NN gates receptions and receiving TDs for
RB/WR/TE, plus rushing TDs for RB. The reception gate followed the Variant C
ablation (PR #96) because many WR/TE games have no receptions. QB, K and DST
use no such gates.

**Checkpoint selection.** The [production defaults](../../src/shared/position_config.py)
use validation PPR fantasy-point RMSE (`fantasy_rmse_ppr`) for NN checkpoints,
[Ridge alphas and LightGBM tree prefixes](0003-three-way-model-comparison-no-ensemble.md).
For each NN, score detached predictions and actual raw statistics with the
same aggregator, including K signs and DST tiers. Use the first minimizing
epoch for the restored checkpoint. Early stopping and the [tuning callback](0015-attention-nn-hyperparameter-tuning-via-optuna-batch-spot-fan-out.md)
use the selection score. Plateau scheduling continues to use the mixed
validation loss. Test results never choose a checkpoint.

Histories retain per-stat MAE and RMSE, both weighted scores and total errors
for PPR, Half-PPR and Standard. Local and Batch benchmark records preserve
the selection metric, scoring format, selected epoch, score and validation
curve in `checkpoint_selection`. The [checkpoint comparison](../../src/tuning/ab_checkpoint_metric.py)
can still select by `weighted_mae` or `weighted_rmse`.

**Backbone normalization.** The [shared backbone](../../src/shared/neural_net.py)
uses `BatchNorm1d` on tabular features. The sequence encoder and per-target
history representations use `LayerNorm` so that padding in one example does
not affect batch statistics for another. `AttentionPool` learns per-target
queries. No position enables the optional `SelfAttentionBlock`
(`attn_self_layers=0`).

The first RB prototype (`113f780`, consolidated in #93, `9ead4f9`) used
BatchNorm without a comparison. On 2026-05-30, switching the backbone to
LayerNorm across eight matched WR seeds changed fantasy-point MAE by
+0.007 ± 0.034 for the attention NN and −0.001 ± 0.031 for the base NN
(LayerNorm minus BatchNorm, baseline about 4.2). The apparent 0.02 advantage
in a three-seed subset disappeared. At the tested batch sizes there was no
clear benefit from removing running statistics. Keep BatchNorm unless a
tracked metric demonstrates a gap.

**Rejected.** A single total hides the source of an error. Even a TD bucket
with MAE of 4.25 points obscures how much came from passing versus rushing TDs.
Individual event heads make that distinction explicit.

**Consequence.** `predictions_to_fantasy_points` applies the
[scoring coefficients](../../src/config.py) to the predicted offensive stats,
including interceptions and lost fumbles. This replaces the old
`compute_qb_adjustment` and `compute_fumble_adjustment` corrections. The
dashboard can switch among PPR, Half-PPR and Standard without retraining
(PR #153, `a533990`). Selection prioritizes PPR, so measure performance in
the other formats separately. For cross-source evaluation use the
[shared projected components](0024-fair-comparison-and-evaluation-cohorts.md).
For example, DST comparisons exclude points allowed on both sides while
ordinary projections retain the points-allowed tier.

**References.** See [target units](../../src/contracts/target_units.py),
[network constructors](../../src/shared/neural_net.py),
[`MultiTargetLoss`](../../src/shared/training.py) and each position's
`src/{pos}/targets.py` and `src/{pos}/config.py`. The shared implementation
was consolidated in `99d7086`. The [backbone normalization ablation](https://github.com/owner/Fantasy_Football_ML_AWS/blob/e7be5987e097cc53171fa5aa22679435a88de813/src/tuning/ablate_backbone_norm.py)
wrote results to `benchmark_history/ablations/*_backbone_norm.json`.

## Changelog

- 2026-12-26 · Share the position callable loader, tiny configuration and model checks across the six positions. Remove unweighted raw-stat totals.

- **2026-12-26** — PR #1568 adopts the owner's September 24 decision to prioritize PPR RMSE across all six positions. A tradeoff in overall MAE alone no longer rules out a selector. Continue reporting both errors and require the matched multi-seed comparisons, data coverage and protected-cohort checks before release. The September 18 study below predates the current pipeline and remains adverse evidence for QB/WR. Preserve the selected epoch, full-precision score, validation curve and stop reason through holdout and CV reporting. Production training fails if no finite PPR checkpoint exists.

- **2026-09-18** — **Held production flip (PR #1568; do not merge until the dual-metric + protected-cohort gate passes).** All six `POSITION_CONFIG`s select on validation PPR fantasy-point RMSE: `nn_selection_metric="fantasy_rmse_ppr"` (checkpoint restore, early stop and the pruning callback), `ridge_selection_metric="fantasy_rmse_ppr"` (joint out-of-fold alpha search) and `lgbm_selection_metric="fantasy_rmse_ppr"` (joint tree-prefix search) — the machinery below with its defaults flipped; `weighted_mae`/`weighted_rmse`, `raw_mae` and `per_target` stay available as explicit comparison arms. The "Checkpoint selection" paragraph above records the intended policy. Evidence to date (36 cells, seeds 42/123/7, 2025 test season, L4/A10G) fails the gate: only K/DST attention improve every metric and both protected cohorts in 3/3 seeds; the shared `nn_selection_metric` also drives the base NN, whose DST elite MAE worsens 3/3; attention QB/WR worsen on both metrics and both cohorts 3/3; every classical gain fails a protected cohort; 2024 confirmation is additionally blocked for QB/RB/WR/TE by the partial NFL.com Week-18 reference. The pre-split PR head is preserved as tag `rmse-checkpoint-selection-pre-split`.

- **2026-09-18** — Add opt-in model-selection machinery (ported from PR #1568) with production defaults unchanged for all six positions: `ridge_selection_metric="raw_mae"` (independent per-target CV MAE), `nn_selection_metric="weighted_mae"` (the loss-weighted validation MAE early-stopping rule) and `lgbm_selection_metric="per_target"` (per-head early stopping). The `fantasy_rmse_ppr` selectors — validation PPR fantasy-point RMSE through the canonical aggregator for NN checkpoints, a bounded joint alpha search for Ridge and a joint tree-prefix search for LightGBM — plus the per-epoch `val_rmse_*`/`val_fantasy_*` history keys and the `checkpoint_selection`/`selection_info` provenance are exercised only by tests and the `src/tuning/ab_checkpoint_metric.py` / `src/tuning/ab_classical_selection.py` A/B specs. Plateau scheduling and the pruning callback keep consuming `avg_val_loss`. An RB production run (CPU eager, seed 42) is bit-identical to `origin/main`. Any production flip requires the dual-metric (MAE and RMSE) + protected-cohort gate on matched multi-seed runs; the 36-cell L4/A10G evidence at `s3://__S3_BUCKET__/ab_runs/rmse-readiness-20260911/full-rmse-e836b79/` did not clear it (attention-NN QB/WR worse on both metrics and both protected cohorts in 3/3 seeds). (PR pending)

- **2026-09-10** — Reconcile D/ST defensive/special-teams touchdowns and punt
  blocks from complete regular-season PBP; distinguish offensive own-fumble
  touchdowns and tries, require completed-game coverage, and retain the
  existing head shapes, coefficients, points-allowed contract and yardage
  tiers. The audited 6,814-game population had 441 corrected totals (+292 TDs,
  -1 spurious TD, +162 punt blocks). (PR pending)

- **2026-09-10** — Correct D/ST net-yard labels and normalize blocked K attempts into misses across the PBP/weekly source boundary. (PR pending)

- **2026-06-01** — Corrected references after the config consolidation: target builders are named per file, K target signs live on `POSITION_CONFIG`, and the stale `KickerConfig`/`compute_{pos}_targets` wording is gone. Documentation-only.
- **2026-06-01** — Removed the stale `POINT_EQUIVALENT_MULTIPLIER` reference after deleting that unused display-only constant; fantasy-point aggregation still lives in `aggregate_targets.py`. Documentation-only.
- **2026-05-30** — D2 documented the previously-undocumented backbone-normalization split and settled it empirically. The shared MLP backbone uses `BatchNorm1d`; the game-history **attention-pooling** path uses `LayerNorm` — a deliberate match to tensor semantics (heterogeneous tabular columns vs. variable-length mask-padded homogeneous sequences), not an oversight. An 8-seed WR ablation ([src/tuning/ablate_backbone_norm.py](https://github.com/owner/Fantasy_Football_ML_AWS/blob/e7be5987e097cc53171fa5aa22679435a88de813/src/tuning/ablate_backbone_norm.py); record under `benchmark_history/ablations/`) found LayerNorm statistically indistinguishable from BatchNorm in the backbone (attention-NN Δ(LN−BN) FP MAE = +0.007 ± 0.034; a 3-seed sub-sample's apparent ~0.02 LN edge was small-sample noise that 8 seeds dissolved). BatchNorm kept, no retrain. Tuning-only change (no production code touched). Also corrects prior loose "transformer" phrasing — the live attention path is learned-query pooling, not a self-attention encoder (`attn_self_layers` defaults `0`, enabled by no position).
- **2026-05-20** — D2/D6 consolidation follow-up (deliver the LOC reduction): removed the back-compat dual-write in `src/{pos}/config.py` (module-level `TARGETS` / `INCLUDE_FEATURES` / `NN_*` / `ATTN_*` / `LGBM_*` constants deleted; values inlined into `POSITION_CONFIG(...)` constructor calls), migrated ~90 importers to read from `POSITION_CONFIG.<field>`, deleted three deprecated analysis/tuning scripts (`analysis_rb_feature_signal.py`, `analysis_weather_vegas_correlation.py`, `tune_rb_gate.py` — flagged in `docs/rb_feature_history.md` as referencing pre-migration targets), genericized `tests/_pipeline_e2e_utils.py` (six near-identical position-specific tiny-config builders → one `build_tiny_config(pos)` reusing `build_pipeline_config` + `build_position_callables`), and unified `tests/wr/conftest.py` / `tests/te/conftest.py` under `register_standard_fixtures` (~270 test-site renames `wr_sim_df_factory` → `make_sim_df`, etc.). Net LOC delta -3,011 across 86 files (PRs #242–#247 introduced the abstractions; this PR delivers the deletions). Parity guard `tests/shared/test_position_config_parity.py` deleted — the two views it pinned no longer exist. `CONFIG_TINY` / `CONFIG_TINY_ATTN` (K) and `ATTN_STATIC_CATEGORIES` (QB/RB/WR/TE) remain at module level as test contracts; `src/k/data.py` keeps local `SEASONS` / `MIN_GAMES` aliases (read 5+ times within the file).
- **2026-05-20** — D2 consolidation: introduced `src/shared/position.py::Position` (StrEnum) as the canonical position-code source of truth and wired it into `src/shared/registry.py::ALL_POSITIONS`, the aggregator's `POSITION_TARGET_MAP` keys, and `PositionConfig.name` (now validated at construction time). K's `target_signs` live on its `POSITION_CONFIG` object, alongside the target list and loss config. Drift-guard test in [tests/scripts/test_scope_positions.py](../../tests/scripts/test_scope_positions.py) pins `Position` to `scope_positions.ALL_POSITIONS` (which stays string-only due to its CI-detect-job zero-dependency contract). Bulk of the codebase keeps using bare strings; `Position(str, Enum)` makes those interoperable (`Position.QB == "QB"`, `f"{Position.QB}" == "QB"`).
- **2026-05-20** — D2 consolidation: `src/shared/registry.py::get_inference_spec()` collapsed from six `if pos == "QB":` / `elif ...` branches (~330 LOC of dispatch) into a generic spec builder that reads from each position's `POSITION_CONFIG` and resolves the per-position callables via `importlib`. The legacy `_POSITION_META` dict went away with it — `accepts_dataframes` / `cpu_only` / `has_cv_runner` now live on `PositionConfig`. K's `target_signs` (sign vector used by the serving aggregator to combine the four raw-count heads into fantasy points) lives on its `POSITION_CONFIG`. Registry shrank 482 LOC → 229 LOC; pipeline runners (PR 2) and registry (this PR) now share `POSITION_CONFIG` as the single source-of-truth.
- **2026-05-20** — D2/D6 consolidation: per-position pipeline runners (`src/{pos}/run_pipeline.py`) collapsed via `src/shared/position_pipeline.py::build_pipeline_config(pos, POSITION_CONFIG)`. The six ~150-line CONFIG-dict bundlers shrank to ~30-75-line thin shims that call the factory; LOC delta -436 across the runners. K and DST keep their per-position `run()` orchestration (data loading happens at the runner level, not in the shared pipeline) but consume the factory for the base CONFIG.
- **2026-05-20** — D2/D6 foundation: introduced `src/shared/position_config.py::PositionConfig` dataclass and a `POSITION_CONFIG` instance per `src/{pos}/config.py` that bundles every per-position hyperparameter. Module-level constants (`TARGETS`, `NN_BACKBONE_LAYERS`, ...) stay unchanged for existing importers; the dataclass is the new structural source of truth so upcoming registry / runner / pipeline consolidation can read positions generically instead of branching by name. Parity guard at `tests/shared/test_position_config_parity.py` pins the two views to identical values (removed in PR #251 once the dual-write was deleted — see the 2026-05-20 follow-up entry above). Shared helpers (`alpha_grid`, `derive_attn_static_features`, `DEFAULT_OPP_DEF_HISTORY_STATS`, `DEFAULT_ENET_L1_RATIOS`) eliminate cross-position duplication of the alpha-grid construction, attention static-feature derivation, default opposing-defense stat list, and ElasticNet L1-ratio grid. No behaviour change — every existing test passes; loss/Huber-delta values and the `2.0/δ` coupling are untouched.
