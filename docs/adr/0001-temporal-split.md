# ADR-0001: Temporal split (2013–23 train / 2024 val / 2025 test)

**Status:** Accepted

**Decision.** Split by complete regular seasons. The single regression benchmark fits 2013–2023, validates on 2024 and scores 2025. K starts in the post-PAT-rule era in 2015. The 2012 observations provide history only. Model decisions use the staged walk-forward procedure below. Prior experiments have already exposed 2024 and 2025 outcomes to developers.

## Model selection and deployment

| Scored year T | Expanding fit ends | Select checkpoints and trees | Role |
|---|---|---|---|
| 2022 | 2020 | 2021 | Development |
| 2023 | 2021 | 2022 | Development |
| 2024 | 2022 | 2023 | Retrospective confirmation |
| 2025 | 2023 | 2024 | Retrospective confirmation and regression check |

For each origin, use the earlier years through T−2 for inner search. Assign
whole periods before applying eligibility rules and estimating transforms.
Keep all prior games for historical features, apply minimum game counts only
to fit rows, and score all observed games with available truth. A returning
player may appear in multiple seasons. Record cold starts separately. An
observed prior game can inform a later forecast without an artificial gap.
Require unique player-weeks before using previous-row operations.

Ordinary A/B screens and tuning use the development origins. A configuration
chosen after seeing later seasons can be replayed to study robustness. Such a
replay does not establish what an earlier search would have chosen. The
[season campaign](../../src/tuning/season_campaign.py) freezes one procedure
and its data, code, served models, scoring and seeds before two-year confirmation.
Apply it unchanged at both origins. Analyze paired errors by seed and season
and give the seasons equal weight. PPR RMSE is the primary comparison measure.
MAE, bias, lineup regret, forecast coverage and protected cohorts remain visible.
Existing repair and expert-verdict requirements continue to apply.

Treat final refitting as an experiment. Freeze Ridge alphas, LightGBM tree
counts and neural epoch budgets, initialize fresh models, then include T−1
in the fit. No validation or stopping decision may read T. The bounded arm
uses six complete fitting seasons at each step, with older history retained.
The optional forward build has no scoring partition. It saves separate model
bundles, with fit years and validation cutoff, outside historical model paths.
Only the offline upcoming builder can opt into that generation.

From 2026, use archived live forecasts made before each game's cutoff for
prospective evidence. Only the periods actually archived for a previously
fixed policy qualify. Reserve 2027 as the first full prospective season under
this plan. No historical reconstruction can fill missing publications.
See [the operating commands](../../SETUP.md#compare-training-policies) and
[the comparison rules](0024-fair-comparison-and-evaluation-cohorts.md).

## Original rationale

**Context.** Weekly fantasy data is a time series with heavy week-over-week autocorrelation within a player (rolling features by construction). A random train/test split would leak week W+1's rolling stats into week W's label.

**Observation population (2026-09-10).** A played QB/RB/WR/TE game remains an observation when the player records no statistical events. The loader supplements the weekly event table using positive offensive snaps, a resolved GSIS identity, a modeled roster position, and an already-covered regular-season team-week. It preserves existing statistics, fills only event totals on restored rows, and leaves undefined rates missing. Missing source games/seasons, inactive players, and byes are not synthesized. Restoration precedes feature engineering so game counts, rolling means, return flags, and attention sequences share the complete played-game population. The same loader serves historical and current-season inference history. Adding these zero-production observations changes the evaluation population; compare releases on explicit common cohorts as well as the expanded holdout.

**Options considered.**

**Identity and filtering.** Missing or placeholder IDs cannot participate in
roster joins. Conservative roster/name bridges recover missing participation
without fuzzy identity guesses; unresolved source gaps remain explicit in the
data release (ADR-0026). K uses its declared four-game training threshold in
both its split helper and shared preparation, avoiding an accidental second
six-game filter. Validation/test retain every observed game.

| Option | Complexity | Leakage risk | Data-efficiency |
|---|---|---|---|
| Random row split | Low | **High** (rolling features leak) | High |
| K-fold time-series CV | Medium | Low | Medium |
| Single season-based holdout (chosen) | Low | Low | Medium |

**Chosen: single season holdout.** Matches how the model will actually be used (next season is unknown; last season is the fairest holdout). Ridge hyperparameter tuning still uses expanding-window CV *inside* the 2013–2023 train window to avoid a single fold's noise — so we get some of the statistical benefit of K-fold without contaminating the test year.

**Rejected.** K-fold over seasons was considered but over-spent our limited post-2012 history and broke the "deployment mirror" intuition — at serve time we're always predicting a future we've never trained on, and a single holdout faithfully simulates that.

**Extension (2026-05-29) — rolling-origin reporting.** The single holdout makes every headline metric an `n=1`-season point estimate (a 0.02 MAE gap between two models is indistinguishable from season noise). `rolling_origin_folds` ([src/data/split.py](../../src/data/split.py)) + `benchmark.py --rolling-origin` optionally score N forward holdouts (`ROLLING_ORIGIN_TEST_SEASONS=[2023,2024,2025]`; per origin train `[..T-2]` / val `T-1` / test `T`) and report per-model MAE/R²/top-12 as **mean±std**. This is the walk-forward extension of the same expanding-window principle already used for Ridge tuning — **not** the K-fold rejected above: every origin still trains strictly on the past, and the final origin (test 2025) reproduces this split season-for-season. It is complemented by a *within-season* paired bootstrap ([src/analysis/significance.py](../../src/analysis/significance.py)) that answers the orthogonal question — sampling noise within one season vs. variance across seasons. Headline/operator-invoked only (~N× cost); the per-PR benchmark stays single-split. Use `--rolling-origin` for benchmark history. Each position still accepts `--cv` for direct cross-validation.

**References.** [src/data/split.py:6-37](../../src/data/split.py), season constants in [src/config.py](../../src/config.py). Knowledge cutoff to 2012 landed in commit `f400a5c`.

## Changelog

- **2026-12-26** — Make 2022–23 the development origins and 2024–25 retrospective confirmation. Separate training eligibility from evaluation, isolate inner preprocessing, and add fixed-budget refits and prospective evaluation. The earlier single-split and three-origin entries below describe their original scope.

- **2026-09-10** — Recover missing participation identities, exclude invalid
  identifiers before joins, expose absent source coverage, and align K's
  effective minimum-games threshold with its configuration. (PR pending)

- **2026-09-10** — Restore played offensive zero-stat games from participation before feature engineering and splitting; retain the season cuts and train-only minimum-games policy. (PR pending)

- **2026-06-01** — Benchmark reporting consolidation: [src/benchmarking/benchmark.py](../../src/benchmarking/benchmark.py) and [src/benchmarking/parallel_train.py](../../src/benchmarking/parallel_train.py) now treat `--cv` as a deprecated alias for `--rolling-origin`, so operator-facing multi-season history rows use the clean walk-forward test seasons (`train [..T-2]` / `val T-1` / `test T`) and carry `mode="rolling_origin"`. Lower-level expanding-window CV stays intact in [src/shared/pipeline.py](../../src/shared/pipeline.py), per-position `run_cv()`, and [src/data/split.py](../../src/data/split.py)::`expanding_window_folds` for ad-hoc/tuning use where validation-as-objective is intentional. Reporting/docs/tests only; no retrain.
- **2026-05-31** — **D1 extended:** the train-only games filter became a per-position `min_games_per_season` knob ([src/shared/position_config.py](../../src/shared/position_config.py) field → `build_pipeline_config` → [pipeline.py](../../src/shared/pipeline.py), keyed in [feature_cache.py](../../src/shared/feature_cache.py)), replacing the bare global `MIN_GAMES_PER_SEASON=6`. The filter was applied to TRAIN only (val/test kept every row), so the model trained on ≥6-game players but was scored on everyone — a self-inflicted train→test covariate shift on the cold-start subgroup, surfaced by the [src/tuning/ablate_min_games.py](../../src/tuning/ablate_min_games.py) harness (finding shipped retrain-free in PR #638). **RB/WR/TE relaxed to 1**, validated full-model 8-seed on each position's *served* model (cold-start `would_filter` MAE: RB LGBM −0.175±0.021, WR LGBM −0.209±0.027, TE attn −0.214±0.122; established `kept` flat; overall slightly better — adding low-volume player-seasons back to TRAIN is informative, not noise). **QB excluded** — its served Ridge benefits but the attention NN regresses established QBs (`kept` +0.404±0.158 MAE) and threshold 3 is unstable, so it's deferred to a per-target follow-up ([TODO.md](../../TODO.md) Open). K/DST inert (no team/kicker has <6 games; K already floors its own `min_games` in `k/data.py`), left at the global default. **Triggers a 6-position retrain.** Relates to **D1** (the temporal split) and the eval-methodology covariate-shift guard; distinct from the K-only `min_games` pre-filter. Tests: [tests/tuning/test_ablate_min_games.py](../../tests/tuning/test_ablate_min_games.py).
- **2026-05-30** — Documented the **2021 16→17 game schedule expansion** as a known, contained covariate shift (analysis only — no code change, no retrain). The NFL went from 16 games / 17 weeks (≤2020) to 17 games / 18 weeks (2021+); `TRAIN_SEASONS=2013–2023` ([src/config.py](../../src/config.py)) therefore pools both regimes while `VAL=2024`/`TEST=2025` are 17-game — so the 17-game era is **trained and tested, not extrapolated**. The design contains the break almost everywhere: targets are **per-game raw stats** (game-count-invariant — the primary protection); rolling/EWMA/trend/share features **reset per season** (`groupby(["player_id","season"])`, [src/features/engineer.py](../../src/features/engineer.py)) so they are not rescaled; the attention history sequence is indexed by **games** with `attn_max_seq_len=17`, which exactly fits a 17-game season (intentional — *not* a truncation bug; a team plays 17 games across 18 weeks, so "18 weeks" ≠ "18 games"); and `week` (now 1–18) is already represented in TRAIN via 2021–2023, so week-18 is not novel at inference. The lone real leak is the `prior_season_total_*` features (`prior_season_total_yards` / `_touchdowns` / `_redzone_touches`, full-season **sums** in [src/features/engineer.py](../../src/features/engineer.py)), which carry a ~6.25% (17/16) season-length inflation at equal per-game productivity — partially self-mitigated by the per-game-mean prior aggregates beside them and the `prior_season_games_played` active-games normaliser, and small next to the injury-driven games-played variance that already exists. No season-total *projection* exists in the targets/backtest, so there is no hidden hardcoded-16 bug. **Verdict:** minor and contained; the totals are **kept by design** (they carry availability/volume signal the per-game means don't) — revisit them with a measured counterfactual diagnostic (e.g. via [src/analysis/covariate_shift.py](../../src/analysis/covariate_shift.py)) only if a future benchmark regression points there, and revisit `attn_max_seq_len=17` only if the NFL moves to 18 games. Analysis only, no decision changed; relates to **D1** (the temporal split pools the two regimes) and the eval-methodology covariate-shift guard, and is topically adjacent to the late-season wk17/18 rest-effect analysis (#608). No [todo/fixed-archive.md](../../todo/fixed-archive.md) entry (no bug fixed).
- **2026-05-29** — Eval methodology hardened (the headline model comparison was an `n=1`-season point estimate). Three additions, none touching model code: (1) **rolling-origin (walk-forward) multi-season TEST eval** — `rolling_origin_folds` ([src/data/split.py](../../src/data/split.py)) + `benchmark.py --rolling-origin` score N forward holdouts (`ROLLING_ORIGIN_TEST_SEASONS=[2023,2024,2025]`, per origin train `[..T-2]`/val `T-1`/test `T`) and report per-model MAE/R²/top-12 as mean±std; the final origin reproduces the production single split and every origin trains strictly on the past (distinct from the K-fold D1 rejected). See **D1**'s extension. (2) **within-season paired bootstrap** ([src/analysis/significance.py](../../src/analysis/significance.py); opt-in `benchmark.py --significance`) putting a 95% CI + bootstrap p-value on each model-vs-model / model-vs-baseline MAE (and top-12) gap — week block bootstrap, captures sampling noise within one season (orthogonal to (1)'s season-to-season variance). (3) **train→test covariate-shift guard** ([src/analysis/covariate_shift.py](../../src/analysis/covariate_shift.py)) — per-feature post-scaler OOD-z (primary) + PSI (secondary), warn-first step in [refresh-splits.yml](../../.github/workflows/refresh-splits.yml) (`COVSHIFT_HARD_FAIL=1` gates the S3 upload), institutionalizing the depth_chart `-1`→≈−4σ regression class (2026-05-28 entry below). Also fixed a latent `benchmark --cv` `KeyError`: the per-target `best_cv_alpha`→`best_cv_alphas` rename never propagated to [src/shared/benchmark_utils.py](../../src/shared/benchmark_utils.py)'s summary/printer; see [todo/fixed-archive.md](../../todo/fixed-archive.md). Analysis modules live in `src/analysis/` (no retrain trigger, `shared` test shard); rolling-origin touches `src/config.py` + `src/data/split.py` (one global retrain) and the `best_cv_alphas` fix touches `src/shared/` (bundled into that retrain). Extends **D1**.

- 2026-12-26 · Use one benchmark command parser and rolling-origin option. Direct position CV stays available.
