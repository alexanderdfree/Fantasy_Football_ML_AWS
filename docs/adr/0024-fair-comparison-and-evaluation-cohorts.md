# ADR-0024 — Shared comparison truth and pregame evaluation cohorts

**Status:** Accepted (2026-09-10)

## Context

The Comparison tab combined live model metrics on full fantasy actuals with
static expert metrics on position-specific target sums. WR/TE rushing and QB
receiving therefore counted against only one side. The static season-leader
selector also included postseason results, and the columns covered different
player-weeks. Separately, Batch artifacts omitted the local benchmark's cohort
reporting, leaving the `elite_top24` follow-up gate (#1354/#1537) without evidence.

## Decision

All displayed comparison sources are evaluated from the same cached prediction
table, against regular-season actuals scored on the **same projected components**
as the forecasts, on a common player-week intersection. The owner clarified this
contract on 2026-09-10: compare only quantities both the models and experts
calculate. This replaces the initial full-fantasy actual basis without restoring
the old asymmetry between model and expert labels. Components are declared in
`src/shared/comparison_scoring.py`: QB passing/rushing/turnovers; RB
rushing/receiving/lost fumbles; WR/TE receiving/lost fumbles; K made-yardage, PATs
and misses; DST the common defensive stats and yards-allowed tiers. Points
allowed is excluded from every DST comparison forecast and actual: our model
target uses scoreboard points, while ESPN and RotoWire use different definitions
and disagree with one another in edge cases. Normal prediction totals and model
targets retain their existing points-allowed scoring. Missing actual
components make a row unavailable; they never fall back to full fantasy points.
Source metadata may come from the historical JSON; its accuracy
cells and stored player IDs are never a fallback for a missing live table.
The UI reports common sample sizes and missing data. Quartile bias uses the same
common sample. Ranking metrics evaluate each source's own selections on that
shared slate.

The [Models vs experts page](../../src/prediction/comparison.py) and
[offline reports](../../src/shared/evaluation_cohorts.py) share selection
rules. Their named views differ. The tab also includes `all`, the common
eligible regular-season sample.

| Name | Selection | Purpose |
|---|---|---|
| `weekly_depth_starters` | Rank 1 in the last pregame depth chart before game day (WR slots ranked separately); every K and D/ST | Dashboard headline for expected starters; selected by no outcome and no graded forecast |
| `elite_top24` | Top 24 distinct players by prior-season mean shared-component points | Forecast-free pre-season importance; also a dashboard view (offense) |
| `weekly_reference_top24` | Top 24 per position/week by a fixed archived expert reference | Secondary view; selecting on a graded source's own forecasts penalizes that source (winner's curse) |
| `seasonal_actual_top24` | Top 24 by current-season regular-season shared-component actual total | Retrospective season-leader accuracy |
| `weekly_actual_top24` | Actual weekly top 24 versus each source's predicted selection | Hit rate, points captured, and lineup regret |

The page also retains explicitly retrospective season-leader top-12
and top-30 tables. Cohorts are selected before forecast coverage is applied;
missing rows never promote the next-ranked player. Ties use player ID, and
seasons are ranked independently. Actual-week winners' negative bias is not a
calibration target: selection on realized outcomes creates that pattern.

### Source independence and capture time (2026-09-25 audit)

A graded source must be an independent forecast captured at a comparable
information time. The hvpkod NFL.com offense archive fails both tests. Its
components reproduce RotoWire's projection series: 94% of 2025 passing-yard
forecasts match within 0.01, and 27% of rows match on every component. Its 2025
week files were committed Tuesday–Thursday of game week for weeks 2–6 and 10–14.
In those weeks it still projects 85 players the final injury report ruled Out.
NFL.com's whole deficit against RotoWire (+0.052 MAE) comes from those weeks;
in the others the gap is −0.002. NFL.com offense is therefore excluded from
grading with an explicit reason (`EXCLUDED_SOURCES`), like NFL.com K. It stays in
the cache as a display column. RotoWire and ESPN are the graded experts.

### Uncertainty and winner rule

Use the first graded model in the [Upcoming projections ranking chain](../../src/contracts/api.py)
for the position. Disclose when this falls back from `SERVED_MODEL`. Without
a served-model result the snapshot carries no verdict. The minimum over all
four models is context only, even when recomputed on every draw, because the
model family gets four chances.

Default to RMSE for display and retain MAE alongside it. The
[paired bootstrap](../../src/shared/comparison_uncertainty.py) resamples
whole players with their weeks together. Each of 2,000 seeded replicates
recomputes all sources and selects the best expert for each metric. A row
names a winner and highlights one cell only when the 95% intervals for the
served model minus the best expert exclude zero in the same direction for
**both RMSE and MAE**. Otherwise the result is a statistical tie. MAE rewards
median forecasts and RMSE rewards mean forecasts. Those can differ for
right-skewed fantasy scores. Report signed bias without ranking it.

- `top12` and `top30` select on realized outcomes. `weekly_reference_top24`
  selects on a graded expert's own forecasts. All three report cells and
  bias without intervals or verdicts (`NOT_APPLICABLE_COHORTS`).
- The 2025 test season informed A/B decisions. Both surfaces label it a
  development-season backtest and disclose the information set
  (`INFORMATION_SET_NOTE`). It includes realized QB participation, closing
  lines, game-time weather, game-day roster status, the played-only
  population and experts' undocumented capture times.
- Selecting the best expert within each replicate favors the experts.
  A simulation observed a 5.4% false “Experts ahead” rate against 2.5%
  nominal. A pairwise expert rule remains an open follow-up.

**Replay evidence (2026-09-25).** On generation `a475355f`, the best-of-four
gap hid a WR loss on all rows. The served LightGBM trailed by +0.15 MAE
[+0.07, +0.23] and +0.10 RMSE [+0.02, +0.19]. The served models trailed on
RMSE alone at RB (all rows) and TE. Ridge led at K on MAE alone. These
one-metric differences did not establish a winner.

## Timeline records

**Accuracy → Weekly accuracy** uses the same components for its `all`
regular-season cohort. It shares `/api/timeline` with **Project → Release notes**.
It separates offense (QB/RB/WR/TE, RotoWire and ESPN), K (ESPN), and DST
(RotoWire and ESPN); NFL.com is excluded with the same reason as in Models vs experts. All four models and the group's required experts share one
finite player-week intersection. The source set is fixed, including when a whole
source or week is missing; an unavailable source never relaxes the comparison.
The selected season is explicit. Missing position-weeks remain unavailable entries
when that week exists elsewhere in the season's cached slate.

Every model retains its own weekly errors, edges and season record.
The [dashboard](../../src/serving/frontend/src/views/Timeline.jsx) explicitly
requests `/api/timeline?metric=rmse` by default. The [API](../../src/serving/routes.py)
returns both errors and applies the requested metric to edges, week counts
and intervals together. Requests with `metric=mae` or no `metric` use MAE
so older dashboards that always label these records MAE remain accurate.
Edge equals the lowest expert error minus the model's
error on the common rows. Count a win only for a strictly positive unrounded
edge. Exclude unevaluable weeks from the denominator. Compute season errors
over all matched player-weeks, taking the square root after pooling squared
errors for RMSE. Each model's season interval reselects the best expert on
each draw. It describes that metric alone. **Models vs experts** retains the
two-metric verdict rule above.

The API reports the actual basis, components, source set, position scope, common
sample size, pre-intersection coverage, and unavailable/excluded-source reasons.
The web UI renders all four fixed model series, leaves gaps for unavailable weeks,
and keys requests by metric, scoring, group and season. This is retrospective evaluation
of the current cached forecasts, separate from the dated release changelog.
Older schema v2 responses without a `metric` field describe MAE only.

Expert comparison totals must continue to use the declared component contract.
Preserving additional raw expert stats or full-fantasy forecast totals for another
view does not authorize grading those totals against restricted comparison truth.
The cache stores full offensive forecasts in `<source>_pred_<format>` and
shared-component totals in `<source>_comparison_pred_<format>`. DST comparisons
use their dedicated format-independent `<source>_pred_comparison` columns for
every model and expert. Missing comparison values never fall back to display
forecasts. Cache schema 12 requires these separate fields, the placeholder
rule, and the forecast-free cohort inputs (`depth_chart_rank` and
`prior_season_mean_shared_component_points`); schema 11 introduced the separate
totals.

## Reference artifact

`data/raw/weekly_evaluation_reference_v1.parquet` contains only player/week keys,
position, pregame reference score/rank, source recipe, and generation metadata.
The current recipe, `shared_components_v4`, ranks archived RotoWire forecasts for
QB/RB/WR/TE and DST, and ESPN for K. [All-zero provider placeholders](../../src/shared/comparison_scoring.py)
are unavailable. A forecast with published production outside the shared set
can still have a valid shared total of zero, such as a rushing-only WR.
The reference excludes NFL.com's offense archive because it duplicates
RotoWire at uncontrolled capture times (v3 averaged the two).
Old recipe rows are preserved in the versioned parquet. NFL.com K is excluded
because its native bucket total cannot represent our made-yardage and miss
targets. ESPN supplies those targets. This is a single-provider reference, not a
claim of industry consensus, and it is a secondary view.

Ranks are computed from the full published forecast pool, independently of
actual outcomes and model forecasts. RotoWire and ESPN before 2018 are excluded.
NFL.com offense before 2024 remains ineligible everywhere because the hvpkod
archive backfilled actuals.
Unavailable seasons/weeks are explicit and never replaced with model rankings.
The NFL.com cutoff is also enforced at projection and metric boundaries through
`src/shared/expert_eligibility.py`, including cached and injected forecast totals.
Raw archives remain readable for provenance diagnostics.

The [release producer](../../src/data/release.py) builds the reference for
every configured rolling origin (2022–2025) and seals it with the raw inputs.
Request one season at a time so the release also contains the exact single-season
RotoWire cache used for offline dashboard replay. Multi-year analyses can
combine complete matching seasonal caches in memory. Missing historical
caches in a pinned release cannot trigger a fresh pull. Before replacing the artifact,
require 24 distinct current-recipe ranks in every regular-season position-week.
Two ESPN limitations are allowed at build time and remain visible to grading.

- In 2022 none of the 544 weekly kicker forecasts with attempts published
  projected made field-goal yards (stat 214). Using the actual yards would leak
  outcomes. K has no reference that year.
- In 2023 Week 1 only 27 kickers had complete projections. Five other records
  contained only metadata. Keep the existing ESPN exclusion for the whole week.
  K coverage is partial for 2023.

The read-only preflight still fails for either gap. The
[snapshot builder](../../src/prediction/build_snapshot.py) reads that release's
reference without fetching a newer slate. Neither the metric helper nor the
models fetch provider data. The reference is used only for evaluation.

In an unpinned producer directory,
`python -m src.scripts.build_evaluation_reference` rebuilds all rolling origins.
An explicit `--seasons` supports partial local diagnostics. The
[standalone command](../../src/scripts/build_evaluation_reference.py) checks
the merged archive for all rolling origins before any upload to the legacy raw
prefix, which cannot update a sealed release.
Refreshes preserve other seasons and recipe versions and reject replacements
that lose archived player-week coverage.

## Serialization and validation

The actual basis is `shared_projected_components_v2`. The [serving cache](../../src/artifacts/serving_snapshot.py)
uses schema 12. Schema 10 first persisted dedicated DST comparison totals computed before
rounding raw heads for display, 11 separated display and comparison totals, and
12 added the placeholder rule and the forecast-free cohort inputs. Native totals
and old rounded heads are never a fallback. Missing dedicated totals make DST
comparison unavailable until the cache is rebuilt. Reference recipe v3 introduced
the nine-component DST sum that v4 keeps. The training data-release builder and
normal cache rebuild publish the migration.

Offline top-N and tier reports use the same raw component truth and one finite
player-week intersection across available sources. Seasonal cohorts and prior
tiers are selected before forecast coverage; missing forecasts do not promote
lower-ranked players. Source-specific predicted-rank buckets are not used for
cross-source MAE. Actual season-leader slices are named `seasonal_actual_top24`,
not the prior-season `elite_top24`. Weekly ranking evaluates each source's own selections
on the common slate. Reports expose source coverage, common counts and missing
component/forecast status. K/DST use their native frames for prior tier scores
and artifact reconstruction, rather than offensive split placeholders.
Local DST snapshots must include the nine shared raw components for rescoring;
unqualified native totals are unavailable. Empty shared slates expose unavailable
coverage without fabricated seasonal recall, regret or player misses.

`src/shared/evaluation_cohorts.py` computes compact JSON-safe summaries while
held-out rows still exist, including normal, split-branch, and CV pipeline
returns. Local/parallel/rolling-origin, Batch, and EC2 summaries preserve them.
Every origin retains its own cohort report. A missing row set or prior/reference/component
data produces an explicit unavailable entry with `n: null`, not an omitted key
or a zero score. Valid empty cohorts are distinct.

K/DST prior importance is computed from their position-native post-target
training/validation totals; the offensive-only generic split is not a valid
substitute. Reports include per-model sample counts, MAE, RMSE, signed bias,
cohort identity, reference identity, `actual_basis`, and the component list.
Prior-season importance is recomputed from raw components; a precomputed full-score
prior mean is not a substitute for missing component history. Split merges combine disjoint model
blocks and reject differing cohorts/truth/reference vintages.

Regression tests cover equal forecasts receiving equal scores, invariance to
unprojected actual stats, missing components, exclusion of NFL.com K, ESPN K
reference selection, cross-position scoring components, missing forecast weeks, postseason exclusion, reference
selection independent of actuals/model forecasts, no rank-25 promotion when an
actual is missing, serialized Batch/rolling-origin output, the all-zero placeholder
rule, forecast-free depth-chart and elite selection, the both-metrics winner rule,
served-model verdicts distinct from best-of-four, no verdict on hindsight cohorts,
and the information-set disclosure.

## Rejected alternatives

- Updating only static expert numbers: leaves coverage and future data drift.
- Combining full-fantasy model actuals with restricted expert actuals: different
  labels cannot be compared. Full-fantasy scoring remains a distinct benchmark;
  this comparison intentionally measures shared projected components.
- Each model's own top-24 pool for MAE comparison: changes the grading population.
- Actual weekly winners as the primary bias target: confuses hindsight selection
  with forecast miscalibration.
- Live expert API calls during training/reporting or web requests: adds latency
  and makes comparison membership vary with network availability.
- Rewriting historical benchmark rows using freshly trained predictions: does
  not describe those historical runs.

## Consequences

Comparison values intentionally change because truth, sample, and retrospective
cohorts are corrected. Existing model weights and predictions do not change.
Historical static tables remain dated research snapshots and are not comparable
to the corrected primary metric without rerunning their evaluation.

## Changelog

- 2026-12-26 · Build and validate reference slates for every rolling origin.
  Preserve the two documented ESPN gaps in preflight and grading.

- 2026-12-26 · Default [weekly comparisons](../../tests/test_app_timeline.py)
  to RMSE and retain MAE. Headline expert verdicts still require both paired
  intervals to exclude zero in the same direction on eligible cohorts.

- 2026-12-26 · [Comparison scoring](../../src/shared/comparison_scoring.py)
  governs the remaining diagnostic joins. Retire the standalone NFL.com
  grading and static comparison generator. Historical reports link to the
  code that produced them. Live comparison still requires matching rows,
  components and source eligibility.

- 2026-12-26 — Rank the full prior-season player pool before matching the
  scored slate. Retired and absent players keep their places. Carry observed
  depth starters through training and rolling reports before rank imputation.
  Unknown ranks make coverage partial. Report early, middle and closing weeks,
  rookie and fit-history availability, team changes, returning players and
  promotions with explicit missing data. Freeze the model and pregame cohorts
  for each archived live publication. Compare identical games at 48 hours,
  24 hours, 90 minutes and the last eligible instant before kickoff. Paired
  week-block intervals in the [training-policy campaign](0001-temporal-split.md)
  measure within-season variation across policies. Expert verdicts retain the
  player-clustered rule above.

- 2026-09-25 — Headline the served model: the row verdict grades `SERVED_MODEL`
  (ADR-0003 head selection) against the best expert, with the best-of-four gap
  as context; `top12`, `top30` and `weekly_reference_top24` carry no verdict;
  both surfaces disclose the backtest information set; stale cohort count and
  schema/recipe lines corrected (PR #1641).

- 2026-09-25 — Fairness re-audit (PR #1595):
  - Treat all-zero provider rows as missing forecasts.
  - Stop grading NFL.com offense. It is RotoWire's series with 10 of 18 2025
    captures before the final injury report.
  - Head the tab with the forecast-free `weekly_depth_starters` and serve
    `elite_top24`.
  - Use RotoWire (ESPN for K) as a secondary reference
    (`shared_components_v4`).
  - Add paired player-clustered bootstrap intervals and a both-metrics winner
    rule, bias cells, and Timeline edge intervals.
  - Grade the Timeline on RotoWire and ESPN like the tab, label 2025 a
    development-season backtest, and move to cache schema 12 (PR #1595).

- 2026-09-18: Score training-pipeline baseline, ranking, backtest and cohort
  reports on the certified shared-component truth (`actual_projected_total`)
  with season-aware weekly slates; DST comparison totals rescore without
  points allowed, raw predictions and fitted weights are unchanged
  (PR pending, extracted from #1565).

- 2026-09-11: Preserve certified pre-fill comparison truth, use finite paired
  populations in offline reports, and keep incomplete provider fetches from
  becoming reusable comparison caches (PR #1574 follow-up).

- 2026-09-11 — Consolidate complete expert display forecasts with separate shared
  comparison totals, DST Timeline scoring and current source eligibility; retain
  the shared-components reference and require cache schema 11 (PR #1574).

- 2026-09-10 — Apply matched component scoring and compatible position groups to
  Timeline; replace hindsight-selected winners with per-model records (PR #1573).

- 2026-09-10 — Establish matched full-score comparison and versioned pregame
  top-24 reporting across all benchmark paths (PR pending).

- 2026-09-10 — Owner clarification: score only common projected components on
  both sides; version reference as shared_components_v2 with ESPN K, retain
  paired coverage and explicit scoring metadata (PR pending).

- 2026-09-10 — Exclude non-shared DST points-allowed semantics, version comparison
  truth/reference/cache, enforce NFL.com historical eligibility at every scoring
  boundary, and pair offline top-N/tier reporting (PR pending).
