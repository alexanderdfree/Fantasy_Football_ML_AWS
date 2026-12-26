# ADR-0006: Explicit per-position feature allowlist

**Status:** Accepted

**Decision.** Every position chooses training inputs explicitly in
`POSITION_CONFIG`. QB/RB/WR/TE use `include_features`. K and DST combine
`specific_features` and `contextual_features` in `all_features`. Adding a
column to a builder alone leaves it outside the training inputs.

**Context.** If the model accepts every new column by default, a feature
builder can accidentally leak an outcome from the week being predicted.
An explicit list makes the model inputs visible during review.

**Options considered.**

| Option | Leakage resilience | Convenience | Auditability |
|---|---|---|---|
| All features in → trust the builder | Low | High | Low |
| Opt-out blocklist | Medium | Medium | Medium |
| Opt-in allowlist (chosen) | **High** | Lower | High |

**Chosen approach.** Require a deliberate configuration edit to add a feature.
Review the field's availability at prediction time and update both training
and inference inputs and their fixtures.

**Attention inputs.** The [attention NN](0004-attention-over-game-history.md)
has separate static and sequence allowlists. Check both when changing a feature.

| Input | What belongs there |
|---|---|
| Tabular models and base NN | Explicit position features, including approved rolling, EWMA and trend summaries |
| `attn_static_features` | Context for the game being predicted, such as matchup, venue and prior-season information |
| `attn_history_stats` | Stats and context from individual earlier games, including usage and realized game conditions |

Keep rolling, EWMA and trend columns out of **both** attention inputs.
The sequence already supplies the temporal information. Repeating summaries
can double-count that history and reach beyond the visible window.

The static allowlist arrived in `2500ecc`. K initially retained a separate
`ATTN_L1_FEATURES` block that repeated information from the inner kick pool.
[PR #199](../../todo/fixed-archive/fixed-k-attn-l1-features-violated-the-per-position-attention-static-conventi-d1371a56.md)
removed it (`dff43fb`). K's static list now contains only contextual features.

**Context in prior games.** An RB's 12 carries as a road underdog and 12 as a
home favorite can reflect different roles. The original RB sequence lacked
that context. The [RB history list](../../src/rb/config.py) now includes
four game-script columns and eight team box-score columns. A historical
implied total describes that earlier game. The static value describes the
game being predicted. The target game's realized score never enters history.

QB, WR and TE also include game context and prior final scores. K includes
the team's own score, venue and weather alongside the kick sequence. DST
uses `opp_qb_epa` and a separate opponent-offense history. The
[schedule](../../src/shared/weather_features.py) and
[team box-score](../../src/shared/team_box_score.py) merges supply context
where applicable. [`build_game_history_arrays`](../../src/features/engineer.py)
reads the declared columns in order and masks padding.

**Rejected.** An exclusion list makes new columns active by default.
The feature-clipping and schedule-at-inference incidents exposed how easily
preprocessing can drift. The allowlist refactor landed in `18170a6` with
the gated TD change.

**References.** Compare the position configurations for [QB](../../src/qb/config.py),
[RB](../../src/rb/config.py), [WR](../../src/wr/config.py), [TE](../../src/te/config.py),
[K](../../src/k/config.py) and [DST](../../src/dst/config.py) with the
[pipeline configuration builder](../../src/shared/position_pipeline.py).
The [weather and odds design](../archive/design_weather_and_odds.md) records
the rationale for opting into those features by position.

## Changelog

- **2026-06-30** — The RB-first per-game game-script + final-score token pattern has since propagated: WR/QB/TE adopted it on 2026-06-05 (QB omits team passing volume as collinear), K took a partial subset (`team_points_scored`), and DST runs its own opponent-context scheme. The body's "other positions deliberately do not opt in" reflects the decision-time state — see ADR-0004's 2026-06-05 entry.
- **2026-06-01** — Replaced stale module-level allowlist names with the current `POSITION_CONFIG.include_features` / `attn_static_features` contract, while noting K/DST's direct `specific_features` / `all_features` shape. Documentation-only.
- **2026-05-30** — Legacy (≤2024) `depth_chart_rank` **week-alignment** fix (companion to the 2026-05-29 ESPN entry below). The depth merge keys are current-week and a `.shift()` grep is clean, but the *source* `week` was stale: the ≤2024 NFL Data Exchange chart labeled week W reflects week W-1's lineup. Audited by [src/analysis/audit_depth_alignment.py](../../src/analysis/audit_depth_alignment.py) (QB starter-consistency — the legacy schema has no timestamp, so a timestamp-vs-kickoff check is inapplicable): over 2012–2024 QB-change weeks the chart's rank-1 QB matched the *prior*-week starter 69–71% vs the *actual* week-W starter 23–25% (12/13 seasons consistent); overall rank-1-vs-actual match 0.873 at the raw label vs 0.913 at `week-=1` (argmax over shifts ±2, ~99% coverage). [src/data/loader.py](../../src/data/loader.py)'s `_fetch_depth` legacy branch now filters `game_type=="REG"` and applies `week -= 1`, so week-W depth is the chart *entering* week W's game — mirroring the ≥2025 ESPN `_normalize_espn_depth` as-of-kickoff path and removing a train(stale)/test(current) skew the ESPN integration had left. Staleness, not leakage (backward-looking). The residual QB-change-week gap is depth-chart *inertia* (official charts react to in-season changes ~2 weeks late) — a source limit no uniform relabel fixes. **Requires a splits rebuild + 6-position retrain** (changes `load_raw_data` output); `benchmark_history/` quantifies the model impact. Tests: [tests/analysis/test_depth_alignment.py](../../tests/analysis/test_depth_alignment.py) + updated `_fake_depth_charts`/`_two_row_depth_charts` fixtures in [tests/test_data_loader.py](../../tests/test_data_loader.py). Companion archive entry in [TODO.md](../../TODO.md). Refines depth-chart handling under **D6** and the 2026-05-29 ESPN entry.
- **2026-05-20** — D6 extended: RB attention history + static branches now carry red-zone & goal-line touch signal sourced from PBP — five per-game cols (`redzone_carries`, `redzone_targets`, `inside10_carries`, `inside5_carries`, `redzone_target_share`) added to `ATTN_HISTORY_STATS`, plus two prior-season aggregates (`prior_season_total_redzone_touches`, `prior_season_mean_redzone_touches_per_game`) added to `INCLUDE_FEATURES["prior_season"]`. Motivation: attn-NN was losing to Ridge by +0.080 MAE on `rushing_tds` and +0.035 on `receiving_tds`; the `hurdle_poisson` architectural fix was rejected for regressing aggregate FP MAE (`[TESTED, REJECTED]` archive entry), so the upstream-signal route was taken instead. New loader `src/data/redzone_pbp.py::reconstruct_redzone_from_pbp` follows the same schema-gated cache pattern as `src/k/data.py` to avoid re-creating the stale-PBP-cache bug class. Columns are merged for all positions in `src/data/loader.py` (one PBP pass, position-agnostic) so QB/WR/TE can wire the same per-game stats into their own `ATTN_HISTORY_STATS` as one-line follow-ups.
- **2026-05-19** — D6 extended: RB attention history tokens now carry per-historical-game *game-script context* (`implied_team_total`, `implied_opp_total`, `is_home`, `days_rest`) and a *team box score* (7 team_* columns + `opp_team_points_scored`) in addition to the player's own stats. Per-game raw context is what the history branch is designed to consume — distinct from the rolling/EWMA/trend signals D6 keeps out of the static channel. New helper `src/shared/team_box_score.py::merge_team_box_score_features` materialises the box-score columns once per split inside `build_position_features`, so both training and inference paths see them.
