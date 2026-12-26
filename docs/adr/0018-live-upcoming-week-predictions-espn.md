# ADR-0018: Live upcoming-week predictions homepage (ESPN-sourced)

**Status:** Accepted

**Decision.** The dashboard opens on the next unplayed NFL week. A job outside
the serving container builds projections for QB, RB, WR, TE, K and DST. The
[HTTP endpoint](../../src/serving/routes.py) reads the published artifact at
`GET /api/upcoming_week`. The forecast has its own freshness and availability
rules, independent of the historical dashboard snapshot.

**Why use a separate build?** Historical nflverse data provides training
context, but schedules with closing lines and lagged roster or injury feeds
cannot supply every pregame update. Adding a separate odds feed alone would
still leave rosters and injuries stale. Reusing the training pipeline reduces
drift and preserves cross-player and season-wide features that require the
full frame.

1. **Resolve the slate.** The [ESPN client](../../src/data/espn_live.py)
   isolates unofficial endpoints behind tested parsers, bridges player IDs
   through the ESPN-to-GSIS crosswalk and normalizes spreads to the nflverse
   home-favored-positive convention. See the source-specific checks below.
2. **Prepare the forecast.** The [builder](../../src/prediction/upcoming.py)
   combines historical context with outcome-free player-week rows. Schedule
   updates and their cache invalidation stay in an isolated
   [live overlay](0026-coherent-training-data-releases.md). The skill positions
   reuse `load_raw_data`, `preprocess` and `build_features`. K and DST use
   [their own builders](../../src/prediction/upcoming_special_teams.py).
   Pregame context matters. In the original 2026 Week 1 diagnostic, restoring
   depth, contracts and health defaults moved the mean QB projection from
   30.7 to 9.6. Today's source requirements are documented below.
3. **Choose the publisher.** The [refresh workflow](../../.github/workflows/refresh-upcoming-week.yml)
   schedules the offline builder at minute 17 every hour and at minute 47
   Thursday through Monday (UTC) for [official inactives](../../src/data/official_inactives.py).
   Successful Batch training and manual dispatch can also trigger a refresh.
   With `AWS_MAINTENANCE_ACTIVE=true`,
   AWS owns the schedule and GitHub forwards eligible non-scheduled events to
   [the common inference workflow](0028-scheduled-data-maintenance.md).
4. **Download and serve.** [Gunicorn](../../gunicorn.conf.py) primes the local
   file and starts the [download poller](../../src/artifacts/upcoming.py).
   `FF_UPCOMING_SYNC_INTERVAL_S` defaults to 60 seconds. Zero disables polling.
   A usable previous forecast stays visible if a refresh fails. Without a
   valid current or recoverable artifact the endpoint returns HTTP 503.

**Deployment evidence.** Two early in-container builds rolled back after a
worker ran out of memory and a runtime play-by-play download failed. Increasing
the task from 2 vCPU / 4 GB to 4 vCPU / 8 GB did not solve the problem. The
original rollout returned to the smaller task at revision 454. Current
[deployment](../../.github/workflows/deploy.yml) checks snapshot compatibility,
readiness and recovery under [ADR-0027](0027-versioned-prediction-and-execution-contracts.md).
Changes to K/DST loaders still require their normal validation and retrain
scope checks.

See the [dashboard source](../../src/serving/frontend/src/App.jsx),
[ESPN parser tests](../../tests/test_espn_live.py) and
[endpoint tests](../../tests/test_app_upcoming_week.py). The original
[post-fork cache decision](0014-serving-prediction-cache-post-fork-pre-warm.md)
is historical. [D4](0004-attention-over-game-history.md),
[D6](0006-explicit-per-position-feature-allowlist.md) and
[D16](0016-external-opportunity-quality-value-signals.md) cover the shared inputs.

## K/DST source contract

Every K/DST build requires the same verified calendar as the skill positions. The six-position refresh passes `live_schedule` and its per-game weather coverage into the builder so venue, surface, odds and forecasts agree across positions.

The CI builder combines historical caches with freshly fetched current-season records. It admits only completed games before the forecast week, appends outcome-free target rows, and never changes `TRAIN_SEASONS`, `VAL_SEASONS`, or `TEST_SEASONS`. DST gets a placeholder QB row per target team so its existing shifted opponent aggregates are materialized for that week; these placeholders never enter the opposing-offense history input. Current kick and opponent histories are function arguments rather than mutations of the serving cache.

Weather uses the event's venue and UTC kickoff. [Live schedule enrichment](../../src/data/live_schedule.py) geocodes the event city and country and checks the state for US venues. Unknown locations can retain ESPN's temperature with explicit partial coverage. ESPN's outdoor flag overrides inherited venue defaults, as in the 2026 Melbourne game. An indoor flag alone does not establish a retractable roof's game-day state. [Open-Meteo](https://open-meteo.com/en/docs) forecasts use Fahrenheit and mph, enforce a bounded kickoff-hour match, and expose retrieval time and per-game availability. Historical replay supplies historical context explicitly.

Availability is separate from model improvement. This extension does not retune weights, change feature whitelists, or claim an accuracy gain. A new opponent-starter or opportunity feature remains a separate measured A/B decision.


## Freshness, availability and live metadata

Publication requires structurally valid scoreboards and one successful ESPN injury snapshot for the requested season, no more than four hours old, covering every scheduled team. A missing events list or incomplete game is a source failure, not a verified empty slate. Out exclusions, opportunity vacancies and numeric game status derive from that same injury response. Missing team rosters, malformed injury identities/statuses or an unavailable injury response stop publication; they do not imply healthy players. Every published position must contain usable model predictions. Verified offseason transitions are published to S3 too, replacing the previous active slate.

The read-only endpoint attaches a `freshness` object computed from the oldest of artifact generation, input retrieval and the injury source's own timestamp. Downloads never reset that age. Four hours is a warning threshold, not an availability cutoff or scheduler guarantee. Last-good predictions remain inspectable with a stale warning. The browser revalidates on mount, every minute while visible, focus/visibility and manual Refresh; warming/errors retry after thirty seconds, retain last-good rows with warnings, and preserve the original generation time. This remains an off-container build; the endpoint does no feature building or source fetching.

The availability policy favors keeping usable projections visible during delayed or failed refreshes. When GitHub owns the schedule, it keeps one active build and the latest pending eligible refresh. Failed/skipped training notifications use isolated concurrency groups so they cannot displace useful pending work. The compatible-data gate remains intact. ESPN requests retain their existing bounded retries; S3 transfers retry transient connection, throttle and server failures at most three times, with 2/4-second backoff and 5/15-second connection/read timeouts. Publication retries the same validated bytes without repeating feature building or inference; exhausted publication still fails CI.

Serving uses conditional S3 GETs with the installed artifact's ETag. A 304 leaves the file untouched. A complete JSON/serving-contract validation precedes atomic replacement; an OS file lock prevents overlapping syncs from installing snapshots out of order. The master poller starts before Gunicorn forks, so it explicitly unlocks the file before closing an otherwise inheritable descriptor. Downloads read through EOF within the size limit so the SDK detects a truncated response and applies the transfer retry budget. Invalid downloads and transport failures retain a valid local snapshot, regardless of age. With no valid local snapshot, serving examines at most six recent object-version entries and installs the first valid older version. S3 versioning and narrowly scoped `GetObjectVersion`/`ListBucketVersions` permissions are required for that cold-start recovery. Original generation/input times and season/week remain unchanged, and subsequent polls still target the latest object. This bounded recovery cannot supply data during a complete S3 outage or when all inspected versions are unusable.

Supplementary history sources report observed/expected completed player-game coverage and distinguish unavailable, partial, available and not-needed data. Missing snaps/opportunity statistics retain the existing trained encoding and are disclosed via `data_quality`, never represented as newly observed zeros. Live QBR can recover missing cells from the same upstream ESPN QBR API, using named Total QBR/points-added fields, completed game/season/week validation and player-team-game identity. Valid archived cells retain precedence. No proxy statistic, new feature, historical cache rewrite or training-recipe change is introduced.

Age/rookie metadata uses the fetched current-season weekly roster and actual game schedule. Season-matched ESPN roster DOB/debut/experience fields fill remaining display-only gaps; team-unit DST rows remain null. Historical metadata callers retain their cached source path. NFL.com community-archive projections are enabled by default only through the verified 2025 archive; operators may set `FF_UPCOMING_NFLCOM=1` after verifying current coverage. This is an availability policy, not a claim that the third-party archive is permanently discontinued. ESPN and RotoWire remain independently labeled live comparisons.

## Verified live-source reconciliation

The offline builder retries transient schedule and player ID download failures.
If the primary ID mapping is unavailable, the builder preserves the prior
publication because missing injury identities could affect the whole slate.
It checks primary ESPN identities and recovered aliases against
the requested weekly team, position and eligibility. A current weekly reference
with no matching identity or a conflicting affiliation leaves that player off the
slate. If the entire weekly reference is missing, the builder discloses the gap
and can still use the primary ESPN mapping. Unresolved identities remain visible
in the publication metadata.

Verified exclusions normally require an official NFL team listing and profile. The
weekly reference can confirm development squad, cut, reserve, inactive and
exempt listings. The limited date-of-birth exception requires an unambiguous
two-way weekly ESPN ID match and corroborating NFL sources. It applies only to
development squad, cut, reserve and inactive exclusions. A cut player already
missing from the weekly feed needs a dated crosswalk identity and independent
NFL and ESPN evidence. For a player absent from the weekly and NFL team
rosters, a prior-season retirement requires a unique ESPN and GSIS identity,
matching NFL name, team, position and birth date, retired status, and a unique
latest Reserve/Retired transaction matching both GSIS and ESB IDs. Check each
subsequent season for a return. Missing position peers or competing identities
leave eligibility unresolved. Exclusions never populate recovered active IDs.

A player in ESPN's injured-reserve-or-out group can rejoin the projected
population only with matching birth dates, an unambiguous weekly ESPN identity
and matching active status on the weekly and official rosters. The same injury
and gameday filters still apply. Official Out and inactive players remain in the
vacancy calculations. Multiple eligible kickers generate a role warning unless
the club chart and current-season ESPN PK1 agree on one eligible player. The
website identifies that first listing as guidance. Both forecasts remain
visible. An undated club chart requires the scheduled home and away teams and
UTC kickoff on the same page. Clients expire the guidance after four hours,
even if the next refresh fails.
Stale, ambiguous or absent evidence (including pinned rosters without role
evidence) retains the warning. Never fetch new charts during pinned replay.

The builder checks gameday inactive coverage for each scheduled team once
its kickoff is 90 minutes away. A club needs a listed player with a recognized
position. A heading or pending notice alone leaves its list unverified.
Live checks use the observation time at the source so a slow refresh can
include new scratches. Unavailable or partial reports, unresolved names and
missing lists flag degraded `data_quality` while preserving usable projections.

During multi-day NFL weeks, `build_upcoming_week_frame` requires completed
player and team box scores strictly for weeks before the target week
(`week < target_week`, matching `upcoming_special_teams.before_week`), because
upstream `schedules` publishes scores within minutes of early-window games while
`player_stats` and `team_stats` publish nightly. On gameday (within the
kickoff window), the offline builder also checks official NFL.com dated
`Week {week}` inactives articles (`https://www.nfl.com/inactives/`), excluding
uniquely matched inactive players from active projections and stamping
`status='INA'` in `_availability_rosters` for training-parity role-inheritance
vacancies. The extra refreshes give the builder another opportunity to pick
up inactives announced 90 minutes before kickoff. Check the actual forecast
timestamp to confirm publication.

Each response recomputes due lists from the current time and each game's
kickoff. It drops started matchups from every scoring format, including on
failed refreshes. Older snapshots use verified matchup IDs and kickoff weather
records. A missing start time leaves a warning, and a finished slate is distinct
from the offseason. The web and iOS clients refresh while active, show live
affiliations and label historical player statistics with their season.

The live builder uses ranks from the current team and season only. For a gap
in a current ESPN chart, the club's season-labelled table may supply a backup
rank for RB, WR or TE only with the same position and a unique current weekly
and active roster identity. Keep QB on the existing ESPN and prior-role path
so a lone backup rank cannot displace an unranked starter. Record the original
rank alongside the capped model value. Unresolved
ranks receive the existing unknown encoding. Malformed participation tables
cannot establish full practice. Contract coverage separates missing players
from verified first-year signings excluded by the pre-season cutoff. Every
OTC record for the exact GSIS ID must have the current draft and signing year,
with a complete active deal and no eligible derived row. The model never uses
that deal's terms in its signing year.
Red-zone coverage counts prior games with actual play-by-play aggregates
for both teams before model defaults. The builder reuses the verified special
teams play-by-play when complete, with a separate fetch available for recovery.

Expert coverage counts finite forecasts after matching to eligible rows, by
provider, position and format. Live ESPN kickers and team defenses and RotoWire
kickers use the project's scoring functions on verified weekly stats. Missing
inputs or uncertain identities leave blanks. One provider projection for a team
never fills every kicker. Historical comparison rules are unchanged.

An explicit club report of `(-) = Not listed` is distinct from an unavailable
participation feed. A supported club adapter must verify the requested week and
matchup, player/position/injury/game-status context, every required practice-day
cell and legend, and an official dated article with matching season/week/game
metadata, complete daily reports and publication no later than retrieval.
Verified published absence uses the existing
neutral `2.0` encoding, matching historical preprocessing. It is recorded as a
derived value with no observed participation, while the independent reported game
status remains unchanged. Blank or unrecognized evidence alone cannot establish
published absence; those cases retain the existing unknown/imputation policy.

Game-specific roof announcements from an official club or stadium override
static venue metadata only after matchup, venue and UTC kickoff agree; provider
season/week identifiers are checked where supplied. The current adapters discover
Atlanta and Dallas stadium event pages and Indianapolis's current gameday page.
Dallas requires the named opponent, local date and start time in the same event
article and an explicit, unconditional roof statement. Open roofs use the existing venue forecast;
closed roofs use the existing indoor encoding. A missing, conditional, conflicting
or mismatched announcement retains normal unknown-roof handling. If the
official event matches but has no decision, the API keeps the weather issue
and marks it pending. The website links the event and explains the default
inputs. Failed or ambiguous lookups retain the generic warning. Source URLs,
retrieval times, effective identities and content hashes accompany accepted
resolutions. A source captured after kickoff is retrospective evidence and cannot
establish that its bytes were available to an earlier forecast.

## Actual snap-count fallback

The CI history builder may fill missing current-season skill-player `snap_pct`
observations from Sleeper's public weekly **actual statistics** endpoint. Existing
nflverse values, including observed zero, remain authoritative. The fallback does
not append player-games, change the coverage denominator, query sealed evaluation
seasons, or alter the training feature definition.
Its player-ID lookup runs inside the disposable live-source cache context, so a
pinned historical release cannot substitute or block the live identity bridge.

Admission requires a unique bidirectional Sleeper-to-GSIS identity, the existing
modeled role, and matching regular-season week, historical team/opponent and date
against a completed NFL schedule game. A source game ID is opaque provenance and
must bind consistently to that matchup. Mutable player-profile team metadata
cannot override the historical row. Both offensive snap counts must be explicitly
present, finite whole numbers with a positive team denominator, a played-game
indicator and a player count within the team total. Missing fields, projected
statistics, conflicts and invalid observations remain unknown. Accepted player
counts divided by team counts use exact decimal half-even rounding to the native
two-decimal fraction, avoiding binary-float half-tie differences.
All valid source player records, including unmapped linemen, constrain the team
denominator and provider-game consistency before a skill-player value can fill.

Retrieval URLs, times, payload hashes, validated game identities, recovery counts
and rejected/error outcomes accompany the history metadata. The existing coverage
calculation and warnings run after recovery; any remaining missing observation
retains its NaN and normal model encoding. This is an optional out-of-serving
source boundary, so provider failure cannot make absent data appear complete.
Sleeper documents free noncommercial API use; this weekly statistics route is
undocumented and carries no assumed publication or availability guarantee. See
[Sleeper API terms](https://docs.sleeper.com/) and the
[recovery record](../../todo/fixed-archive/live-sleeper-snap-fallback-2026-10.md).

## Published forecast tracker

The [2026 season tracker](../../src/analysis/season_accuracy.py) measures
what the production feed published across model releases. The current
model never reconstructs old forecasts. This differs from both the 2025
development backtest and a prospective study of one frozen model.

- For each completed regular-season game, use the latest retained version of
  the exact production key strictly before its scheduled kickoff. Convert
  the NFL schedule's Eastern times to UTC. Require generation before kickoff
  too, and honor an earlier kickoff recorded on the slate. S3 publication
  proves availability to the poller. A particular browser may have refreshed
  later. Multiple writes in one second, a deletion, a missing kickoff or
  a missing matchup leave a gap. Never search older rosters for a dropped
  player. The game details show the UTC times and a forecast digest.
- Match season, week, team, opponent, home/away side, position and player
  identifier (team for D/ST). Use the values stored in each scoring format.
  All four model columns share one complete sample. An unmatched projection
  stays in the coverage denominator. A verified zero stays in both counts.
  Missing game stats stay pending. Season RMSE, MAE and signed bias pool
  individual errors, so a short week has proportionally less weight.
- [Actual scores](../../src/analysis/season_actuals.py) use the same raw
  targets as the model totals. D/ST includes scoreboard points allowed.
  The public board lacks the raw component forecasts needed to apply the
  [expert comparison contract](0024-fair-comparison-and-evaluation-cohorts.md)
  across all six positions. The tracker excludes provider comparisons and
  winner claims. It reports coverage for the published rows only.
- Grade ESPN and Sleeper separately on their own offensive player-weeks.
  Use only the archived totals in all three formats. Exclude all-zero
  placeholders. ESPN uses [observed weekly stock-league points](../../src/analysis/season_espn_results.py)
  with the same reception adjustments as its pregame projections. Sleeper
  (RotoWire) uses the nine offensive scoring components including total
  fumbles lost. Require complete observed components. The first two Week 1
  publications predate the verified full offensive scoring change in #1566.
  Exclude those Sleeper rows. Preserve game-level counts for each source
  when refreshing the report. The [2026 NFL Fantasy migration](https://espnpressroom.com/feature/nfl-fantasy-is-moving-to-espn-fantasy-your-questions-answered/)
  and absence of independent archived NFL.com forecasts leave that source
  unavailable. Never assign it ESPN's results.
- Flask serves one precomputed report at `/api/season_accuracy?scoring=ppr`.
  The [refresh workflow](../../.github/workflows/season-accuracy.yml) processes
  late stats independently of training, deployment and the live slate.

## Prospective forecast record

Every successful in-season publication preserves the exact dashboard forecast
and a separate record of the raw model and expert components available at that
time. The [offline builder](../../src/prediction/forecast_evidence.py) captures
game kickoffs, the pregame roster including known exclusions, live depth,
prior-season elite membership, weekly expert reference membership, source
observation times, input and release identities, and the bundle IDs and
training cutoffs. The policy ID also binds the executing inference source,
including feature construction, configuration and roster eligibility.
Source changes require a new evaluation policy even if weights stay fixed.
Only a current-season rank for the player's team and position can define a
starter. The model can still carry an older depth value forward. ESPN
component extraction reuses the response
that supplied the display total. Missing components stay unavailable.

The [archive writer](../../src/artifacts/forecast_archive.py) timestamps the
successful publication, then conditionally creates a content-addressed record
under `models/predictions_cache/forecast_archive/season=YYYY/week=WW/`.
The serving container has no archive duties. On the maintenance path the
worker stages the evidence alongside the forecast. Only active publication
can finalize that record. A failed archive write fails the job and leaves the
forecast usable. A later retry records its own publication time.

Use the [cutoff evaluator](../../src/analysis/forecast_cutoffs.py) with a
predeclared policy ID and verified final outcomes. Compare whole team slates
at 48 hours, 24 hours, 90 minutes and the last publication before kickoff.
The archive identifies availability at the origin store. End-user visibility
may lag during client and server refreshes. Local builds, historical replays
and bundles with unknown fitting years cannot certify prospective accuracy.
Grading also requires the recorded code revision, data release and every
source observation time.

## Changelog

- **2026-12-26** — Verify retired roster entries and missing depth ranks,
  identify deferred contract records and distinguish pending roof and
  kicker decisions from feed failures. (PR pending)

- **2026-12-26** — Reconcile active eligibility, recheck kickoff deadlines
  in the API and cached clients, verify publication independently and report
  matched source coverage. New publications record game times, canonical matchup
  IDs, the input signature, the selected data release and the model bundle IDs
  used for inference. (PR #1692)

- **2026-12-26** — Add native ESPN and Sleeper grades to the 2026 tracker,
  including separate denominators and publication checks. Default to RMSE.

- **2026-12-26** — Preserve immutable forecast observations and pregame cohort
  membership at successful publication for prospective evaluation. (PR pending.)

- **2026-12-26** — Each [forecast job](../../src/prediction/upcoming.py)
  reads the sealed history once and shares split loading, expert scoring and
  row serialization with the historical builder. It skips historical results
  and expert retrieval. Retire the in-process history cache and signature
  skip left from the former builder poller. Each job records its input
  signature and requires a successful configured upload. The serving poller
  still downloads published artifacts. See the [overlay tests](../../tests/test_live_data_overlay.py)
  and [publication checks](../../tests/test_app_live_publication.py).

- **2026-12-25** — Scope `build_upcoming_week_frame` history checks strictly to `week < target_week` so early-window same-week games do not block mid-week refreshes before nightly box scores publish; add official NFL.com 90-minute gameday inactives (`src/data/official_inactives.py`) with `INA` role-inheritance parity and `:47` gameday refresh ticks; repair Atlanta (`event-detail-info--container`) and Indianapolis (`nfl-c-custom-promo__body`) roof HTML parsers; add `espn_id`-bound crosswalk name aliases, explicit `rosters_weekly` `espn_id` corroboration for ESPN DOB typos, and `verify_report_identity` for unprojected practice-report identities; auto-close stale `[refresh-splits]` alert issues on green recovery. (PR pending.)
- **2026-12-26** — Retire the unused standalone K/DST weather lookup. All six
  positions share the verified schedule. A single validated ESPN injury report
  supplies both vacancies and game status.

- **2026-12-26** — Add the 2026 regular-season tracker using original production
  publications, scheduled kickoff cutoffs and matched observed results (#1684).

- **2026-12-25** — Require corroborated dates of birth for active fallback identities and verify both directions of a weekly ID link for inactive exceptions. Report missing gameday lists by kickoff window. Follow-up to #1670.

- **2026-10-19** — Add verified Sleeper actual-snap recovery for missing live-season history cells, preserving native observations, cohorts, archived inputs and residual source warnings. (PR #1655.)

- **2026-10-18** — Add verified official roster exclusions, dated club published-absence practice evidence, and game-specific official roof announcements. Preserve independent game status, inactive projection exclusions, source-failure disclosure and retrospective/prospective evidence boundaries. (PR #1653; follow-up to PR #1649.)

- **2026-09-18** — The shared `src/dst/data.py::build_data` now drops REG fixtures with NaN `home_score`/`away_score` by default (`include_unplayed=False`), so training/backtest frames can no longer fabricate team-week rows from the published fixture list (points_allowed=21 / yards_allowed=350 / zero counts). The live `build_defense_frame` opts back in with `include_unplayed=True` because it NaNs the target week's scores by design and needs that fixture context. (#1520; audit-1499 Tier B, PR #1602.)
- **2026-09-10** — Mitigate refresh downtime with hourly off-peak scheduling, eligibility-aware concurrency, bounded transfer retries, validated atomic downloads, previous-version cold-start recovery and one-minute conditional S3 / visible-browser polling. Preserve stale warnings and the off-container build/data compatibility boundary. (PR #1572.)
- **2026-09-10** — ADR-0028 adds an opt-in AWS Scheduler/Step Functions/Fargate execution path for the same offline builder. The web service remains a downloader; activation follows isolated-prefix rehearsals and draining the legacy GitHub writer.

- **2026-09-10** — Recover live roster crosswalk gaps only through a unique current-week team/position/name/date-of-birth match with active weekly status. Share recovered identities with injury/depth consumers; disclose unresolved identity/eligibility and injury exclusions in artifact metadata. Official practice aliases join through current-week GSIS identity, preserving ambiguity and overriding stale fallback reports. Request all game-level QBR observations, including short appearances excluded from qualified leaderboards, while retaining completed-game/identity validation. Historical correction publication is covered by the coherent raw/split release contract in ADR-0026. (PR pending.)

- **2026-09-10** — Enforce scoreboard/injury/roster publication boundaries and publish offseason transitions; add read-time source/artifact freshness, browser revalidation, partial-history coverage, faithful live QBR recovery, season-bound player metadata and explicit NFL.com archive policy. Training features and recipes unchanged. (PR #1555.)

- **2026-09-10** — Review hardening: carry intervening archived years into the fixed feature-consumer caches, verify neutral venue IDs and both physical flags, and report opportunity availability only when completed player-games are present. Preserve current-calendar odds when ESPN omits them, keep unknown roofs imputed, and avoid synthetic healthy statuses for unresolved player aliases. (PR #1545.)


- **2026-09-10** — ESPN load/scoring completeness is carried on the results frame; incomplete frames remain usable in memory but are not persisted/uploaded, preventing a transient source outage from becoming a permanent all-null schema-8 cache. Complete existing snapshots are preserved and later cold boots retry the feed. (PR #1539)

- **2026-09-10** — Extended ESPN into historical expert comparisons (2018+), using raw statistics rescored through the six-position aggregator. One cache per season; stable athlete-ID joins and normalized DST keys; incomplete 2023 Week 1 and missing forecasts excluded. Added ESPN to paired analysis, static Comparison accuracy tables and live quartile bias. Serving cache schema 8 refreshes existing rows. Auxiliary comparison feed only; no feature/model changes. Historical kickoff immutability remains unverified. This supersedes the earlier upcoming-week-only scope for comparisons; the live Next Week projection path is unchanged. (PR pending)

- **2026-09-10** — Added live K/DST frames, preserving the existing feature builders and fixed training years. Current-season weekly/team/PBP data is cutoff-filtered and coverage-checked; K receives fresh nested kick history and DST receives fresh opposing-offense history explicitly. Upcoming schedule rows join by matchup rather than provider-specific game IDs, exclude started games, and carry rest/division/venue fields. Kickoff weather comes from Open-Meteo in Fahrenheit/mph at the actual event venue; missing forecasts or uncertain roofs remain imputed with artifact/UI disclosure. Incomplete required history or unusable K/DST predictions prevents publication. The frontend enables K/DST when present and exposes Ridge for their comparisons. (PR pending.)

- **2026-09-10** — Season-opener source-lag policy: player/team observations must cover completed games before publishing. PFR snaps can lag those observations (the 2026 file returned 404); the live builder supplies an empty, disposable source frame for that build so the existing missing-snap policy applies, never caching it in the archive. Artifact source metadata reports late snaps/expected-opportunity data and the count of observed current-season QBR rows. Official practice-page validation uses the selected week option, not the season dropdown's reg1 link. (PR pending.)

- **2026-09-10** — Live-data corrections (PR pending): keep the held-out year in inference context for QB debut/rookie features and RB career carries, excluding years already supplied by train/validation. Keep evaluation seasons fixed while fetching the live season's completed player/team games into an isolated per-build cache; gate player/team coverage against completed schedules. Synthetic rows and serialized outputs contain scheduled games only. Combine live ESPN lines with the current nflverse calendar (rest/division/date/venue), verify neutral venues through ESPN, and fetch kickoff-hour Fahrenheit/mph forecasts from Open-Meteo (with attribution and explicit coverage). Correct nflverse's positive-home-favorite implied-total formula in both shared lookups and K; this changes training inputs and requires rebaselining. Official NFL practice tables now override the per-team nflverse fallback; missing reports remain unknown and use the filtered training mean, with source coverage in artifact metadata. The unused Sleeper practice fallback was removed after a live probe returned no usable statuses.

- **2026-08-24** — **ESPN expert projections column (PR #pending):** third expert column ("ESPN") on the Next Week tab, alongside NFL.com + RotoWire. Source: ESPN's fantasy API (`lm-api-reads.fantasy.espn.com`, public stock-PPR league `leaguedefaults/3`, `kona_player_info` view) via the same `_get_json` no-custom-UA treatment (now accepts extra headers for `X-Fantasy-Filter`); espn_id → gsis through the existing roster crosswalk; fixture-tested pure parser (`_parse_fantasy_projections`) selects the `(season, week, statSourceId=1, statSplitTypeId=1)` entry and drops 0.00 deep-bench placeholders (the roster-placeholder lesson — null = "no genuine projection", matching the other experts). Scoring: `appliedTotal` is PPR; standard/half-PPR derive exactly by removing the reception weight (ESPN stat id 53 — verified empirically against `leaguedefaults/1`: PPR−standard == receptions for every sampled pass-catcher, equal for QBs; identical structure to `src/config.py`'s `SCORING_*` dicts, whose non-reception terms match ESPN's stock scoring). Wired through `_fetch_upcoming_expert_frames`/`_expert_digest` (an ESPN projection move re-triggers the change-gated rebuild)/`_apply_upcoming_experts` (no per-position pass — the frame is already points)/`_results_to_upcoming_rows` (`espn_pred`), and the NextWeek frontend column registry (per-source data gating auto-applies). Upcoming-week surface only — the backward-looking 2025 views keep NFL.com/RotoWire (no ESPN historical archive). Serving-only, no retrain.
- **2026-08-24** — **ESPN WAF 403 outage + fail-loud builder (PR #1495):** ESPN's WAF began 403-ing the scoreboard (and every other) endpoint for the CI builder some time after 2026-08-04 14:45 UTC. `fetch_games` degraded each probe to `[]`, `next_unplayed_week` read all-empty as `None`, the builder wrote `offseason` locally, **never uploaded, and exited 0** — ~160 consecutive green runs over 20 days while serving's poller kept re-downloading the frozen Aug-4 artifact (the "ESPN endpoints are unofficial" risk above, realized silently). Two fixes: **(1) unblock** — `_get_json` now sends **no custom User-Agent** (urllib's honest `Python-urllib/3.x` default); probes showed the WAF 403s the old custom `ff-predictor/1.0` *and* spoofed-browser UAs from non-browser clients, while honest tool UAs (`Python-urllib`, `curl`, `python-requests`) pass on all four endpoints (scoreboard/rosters/injuries/core depthcharts). **(2) fail loud** — `next_unplayed_week` now raises `EspnUnreachableError` when probes errored and no scheduled week was found (early-abort after 3 consecutive failures; `None` = *verified* offseason only, every probe answered), `main()` exits non-zero on a `no_slate`/`no_roster`/missing artifact, and `_publish_artifact` raises when a configured S3 upload fails — so the failure mode is a red `refresh-upcoming-week` run, never a silently stale site. Serving-only (the container only downloads), no retrain.
- **2026-07-02** — **Mid-season cold-start fix (#1411):** design point (2)'s "Week-1 cold-starts exactly as every trained Week-1 row does" reasoning only ever held for Week 1. The featurized frame was sliced to the upcoming week *before* inference, and `core._apply_position_models` rebuilds every within-season lookback from the frame it receives (attention game-history arrays, `shift(1)`-rolling L3s, QB `season_starts_to_date` — all keyed `(player_id, season)` within-frame), so every **mid-season** week served all-padding attention history + train-mean rollups. `build_upcoming_week_frame` now returns the current season's completed REG weeks alongside the context-filled week-W rows, and `run_upcoming_inference` slices **predictions** (not inputs) back to week W. No stateful season-to-date artifact: the CI builder rebuilds from raw every 3h and the rows already existed in the frame — persisted state would only add drift/backfill risk (Rejected (d) still stands for `build_features` itself). Also guarded the away-side `spread_line` negation against odds-less games (`None` → `TypeError` killed the whole refresh, #1400). Serving-only, no retrain; validated by an offline mid-season parity check (week-only ≠ season-to-date; season-to-date == full-split predictions on the same rows).
- **2026-06-30** — The Consequence's "2 vCPU / 4 GB (live revision 454)" is a point-in-time snapshot: serving task memory was later raised to **8 GB** (#1160) for headroom on the off-container upcoming-week build; cpu stayed 2 vCPU.
- **2026-06-08** — Added the live upcoming-week predictions homepage (new default tab) — QB/RB/WR/TE projections for the next unplayed week. ESPN free API for the live slate (schedule/odds/rosters/injuries) via [src/data/espn_live.py](../../src/data/espn_live.py); synthetic rows spliced onto nflverse history + run through `build_features` for byte-identical featurization; serve-off-disk artifact (`/api/upcoming_week`). Found+fixed a QB cold-start inflation (missing current-week `depth_chart_rank`/contracts → carry-forward + health defaults). Serving-only, no retrain. See new **D18**.
- **2026-06-08** — Moved the artifact build OUT of serving after two in-serving deploys rolled back (worker OOM + a runtime 2025-PBP download failure, even at 4 vCPU / 8GB): the heavy `load_raw_data`/`build_features`/inference now runs in a scheduled CI job ([.github/workflows/refresh-upcoming-week.yml](../../.github/workflows/refresh-upcoming-week.yml) — cron 3h + on `train-batch` completion + manual) that uploads the artifact to S3; serving only downloads + serves it (`sync_artifact_from_s3` + a 10-min download poller) and reverts to 2 vCPU / 4GB. `deploy.yml` drops the 20-min in-workflow stability wait.
- **2026-06-08** — Replaced the stale `depth_chart_rank` carry-forward (design point (4) above) with the player's **live ESPN depth chart**, and added live injury `game_status`. The carry-forward reached up to 2 seasons back, so a player with no latest-season games inherited a stale rank — Skylar Thompson carried `depth_chart_rank=1.0` from a 2024 spot start, so the attention NN ranked the Ravens' **backup** QB *above* Lamar Jackson (attn 17.6 vs 19.5). New precedence in `_fill_current_week_context` is **live ESPN signal → carry-forward → default**, via `espn_live.fetch_depth_chart_ranks` (ESPN core `/depthcharts`, re-ranked by order + clamped to nflverse's [1,3] scale, prior-season fallback) and `espn_live.fetch_injury_status_map` (ESPN status → the training `game_status` encoding {Questionable 0.5 / Doubtful 0.1 / Out 0.0}). Same-frame A/B: Skylar's attn collapses 17.6 → 4.3 and he leaves the top board; Lamar unchanged. `practice_status` stays defaulted (ESPN exposes no practice participation); weather + contract freshness deferred. Serving-only, no retrain.
- **2026-06-08** — Wired the remaining live current-week signals the prior entry deferred: **`practice_status`** and **`contract_*`**. `practice_status` ← nflverse `load_injuries` (the exact training feed + encoding, Full/Limited/DNP → 2/1/0), with a free **Sleeper** players-dump fallback when nflverse is empty in-season (month-gated so the offseason skips the 14MB fetch); `contract_*` ← nflverse `load_contracts`/OTC via the training `derive_active_contracts` for the current season (advances `contract_age`/`years_remaining` vs the stale carry-forward — e.g. Lamar's 2026 `contract_age` 2 → 3). New `src/data/live_sources.py` (nflverse + Sleeper, defensive); `_fill_current_week_context` precedence is now **live → carry-forward → default** (depth + contracts) and **live → default** (game + practice health), threaded through `build_upcoming_week_frame` + `_input_signature`. **Holistic source split (researched):** ESPN = the real-time slate (schedule/lines/rosters/depth/game-status); nflverse = the official slower feeds that match training exactly (practice/contracts); Sleeper = practice fallback only (its depth/roster fields are sparser than ESPN offseason → doesn't displace ESPN); no paid feeds. Same-frame A/B: contracts land (Lamar attn 19.46 → 19.32, board sane); practice is a correct offseason no-op (nflverse rejects season 2026, Sleeper month-gated). Weather (Open-Meteo) + opponent-defense remain deferred/structural. Serving-only, no retrain.
