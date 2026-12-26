### [FIXED] Mid-week completed games froze upcoming refreshes and Week 16 live source gaps degraded coverage

**File(s):** `src/prediction/upcoming.py`, `src/data/official_inactives.py`,
`src/data/roof_reports.py`, `src/data/espn_live.py`,
`src/data/roster_identity.py`, `src/data/official_rosters.py`,
`src/data/practice_reports.py`, `.github/workflows/refresh-upcoming-week.yml`,
`.github/workflows/refresh-splits.yml`, and their unit tests (2026-12-25).

**What:** On December 25, 2026 (Week 16), six consecutive scheduled
`refresh-upcoming-week` runs crashed with
`RuntimeError: Completed-game player stats are not available yet: [(2026, 16, 'BUF'), (2026, 16, 'CHI'), (2026, 16, 'DEN'), (2026, 16, 'GB')]`
because `build_upcoming_week_frame` passed `week` instead of `week - 1` into
`_load_history` — demanding nightly `nflverse` box scores for same-week
early-window games as soon as the 5-minute `schedules` feed recorded scores.
Additionally, the last-good Week 16 artifact showed three live source gaps and
one pre-kickoff blind spot: (1) healthy/game-time scratches ruled inactive 90
minutes before kickoff had no live feed; (2) Mercedes-Benz Stadium renamed its
roof wrapper class to `event-detail-info--container` and the Colts' Forge D3
markup places `<h4><p>Roof &amp; Window</p></h4>` as a sibling of
`nfl-c-custom-promo__description` inside `nfl-c-custom-promo__body`, leaving
both `TB@ATL` and `CIN@IND` as `unknown_roof`; (3) `Greg Desrosiers Jr.` failed
name matching despite an `espn_id`-linked `Gregory Desrosiers` entry in
`ff_playerids`, `KhaDarel Hodge` failed `DEV` exclusion verification due to a
1-year ESPN DOB typo despite bidirectional `espn_id` agreement in
`rosters_weekly` and matching NFL profile DOB, and IR-activated `Jeremiyah Love`
was unmatched on the practice report because ESPN still listed him in
`injuredReserveOrOut` while NFL.com confirmed `ACT` (withholding practice status
from all 3 active ARI RBs); (4) `refresh-splits.yml` left failure alert issue
`#1594` open indefinitely after later runs recovered.

**Fix:** Scope `build_upcoming_week_frame` to strictly prior completed weeks
(`_load_history(season, week - 1, schedules)` and `week < target_week`, matching
`upcoming_special_teams.before_week`). Add `src/data/official_inactives.py` to
fetch dated NFL.com `Week {week}` inactives articles inside the gameday kickoff
window, exclude matched players from active projections, stamp `status='INA'` in
`_availability_rosters`, and add `:47` Thu/Fri/Sat/Sun/Mon cron ticks. Update
`roof_reports.py` for the live Atlanta and Indianapolis HTML containers. Bridge
`espn_id`-bound canonical crosswalk aliases and explicit `rosters_weekly`
`espn_id` DOB corroboration in `espn_live.py` / `roster_identity.py` /
`official_rosters.py`, add `verify_report_identity` for practice-report identity
corroboration without admitting active players, and add an `if: success()`
auto-close step to `.github/workflows/refresh-splits.yml`.

**Review of #1670 (`de83f8f4`).** The DOB exception also allowed a weekly ESPN
ID to override a conflicting birth date for active projections. Keep that
exception exclusive to independently verified inactive identities and require
a dated alias for active-name recovery. Count official lists only for the
scheduled slate, including teams with only defensive scratches. Report missing
lists after each team's 90-minute deadline through
`src/contracts/upcoming_status.py`. Only a successful refresh on main can
close the stale-splits alert.

**Follow-up review (#1674)** At `73d762fe` a birthday filter could hide a
weekly ESPN ID belonging to a namesake. Preserve those bindings when checking
for conflicts. A slow refresh could also use an observation time from before
publication of a scratch. Use the retrieval time for live articles and the
completion time for team coverage, retaining an explicit cutoff for replay.
Require a recognized position before counting an entry so a pending-list
message cannot establish coverage.

**Lesson:** Multi-day NFL weeks expose the cadence mismatch between 5-minute
`schedules` score updates and nightly `player_stats`/`team_stats` releases:
pre-week history gates must enforce `week < target_week`. Fixture tests for HTML
parsers should be checked against live club DOM wrappers whenever a source
silently returns `None`.

#### Week 16 follow-up, December 26

The published board included three reserve receivers, a cut tight end and
an unverified running back. It also missed an activated player. The primary
crosswalk identified players without establishing eligibility. A team could
also reach its inactive deadline or kickoff between refreshes.

The [builder](../../src/prediction/upcoming.py) now reconciles weekly and
official status before the injury and inactive filters. The API evaluates
deadlines on every response. The [independent check](../../src/maintenance/check_public.py)
detects stale input times, started games and missing lists. The refresh job
also checks that the public response has the uploaded publication identity.

Replay coverage lives in [roster identity](../../tests/test_live_roster_identity.py),
[read-time status](../../tests/test_app_upcoming_status.py),
[public checks](../../tests/maintenance/test_public_forecast.py) and
[expert scoring](../../tests/test_live_expert_coverage.py). The tests use
recorded scenarios. Current roster decisions still require current evidence.
