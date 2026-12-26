# ADR-0031 — Versioned NFL rosters

Accepted 2026-12-26. The publisher and readers are opt-in.

## Decision

Use a single verified S3 release for current NFL player identities, team
assignments and roster observations. The [collector](../../src/prediction/roster_sources.py)
reads all 32 teams, including players on bye, reserves and practice squads.
Refresh profiles, availability and depth together so a trade cannot leave a
forecast joining a new team assignment to an older identity map. Each source
retains its own observation time. A verified offseason leaves the last directory
in place. User fantasy lineups are outside this dataset.

The [publisher](../../src/prediction/publish_rosters.py) writes to the existing
versioned artifact bucket. The [release reader](../../src/artifacts/roster_release.py)
checks a content-addressed manifest and verifies the size and SHA-256 of each
object it reads. The publisher reads back the complete inventory before moving
`football/current.json` with a conditional write against its predecessor.
A stale or superseded candidate cannot replace the current release.

- `football/raw/espn/<release_id>.json.gz` stores the ESPN team, roster, depth
  and injury responses. Other providers contribute normalized tables and
  verification records.
- `football/releases/<release_id>/` contains the manifest, source metadata,
  a compact `directory.json` and one `<table>/data.parquet` per table.
- `players` and `rosters` retain provider IDs even when no unique GSIS
  `player_id` can be verified. Directory-only matches never grant a projection.
  `modeled_roster_member` describes the modeled pool before injury and inactive
  exclusions. A null inactive flag means the list did not establish a result.
  Only current-season observations supply directory depth.
- `transactions` records additions, departures and team or status changes by
  ESPN ID since the previous publication. The first release has no changes.
  `observed_at` reflects collection time. Moves between polls can be missed.
- `active_rosters`, `player_ids`, `injuries`, `inactives` and `depth_charts`
  supply the forecast. `seasonal_rosters`, `weekly_rosters`, `crosswalk` and
  `player_metadata` preserve the identity inputs for appearance joins.

## Consumers and replay

Active [forecasts](../../src/prediction/upcoming.py) pin one release and check
the slate, freshness, scheduled teams and inactive deadlines. A failed check
stops the build. The forecast and its evidence retain the pregame release ID.
The [season tracker](../../src/analysis/season_accuracy.py) grades the original
pregame publication, using season and weekly records from a matching season
release for postgame identity joins. Its `--audit` output distinguishes
`forecast_roster_release` and `actuals_roster_release`. Set `FF_ROSTER_RELEASE`
to pin the latter. Historical training stays on [sealed training releases](0026-coherent-training-data-releases.md).

The web and iOS directories read `/api/rosters`. Serving workers check the
pointer every minute and fetch only changed directories. A failed refresh
preserves the previous response with `refresh_failed`. An observation older
than four hours is `stale`. A roster-only update can precede the next forecast.

For a historical inspection, pass the saved ID to
`load_frames(s3, bucket, release_id, names={"rosters", "transactions"})`.
The optional [Glue catalog](../../infra/aws/roster-catalog.yaml) takes
`ArtifactBucket` and defines four Athena tables. Grant analysts separate
query, result-bucket and table read permissions. Supply the exact release ID
as an injected partition in each query.

```sql
SELECT team, count(*) AS players, count(player_id) AS verified_ids
FROM football_rosters.rosters
WHERE release_id = '<release ID from the manifest>'
GROUP BY team ORDER BY team
```

## Rollout and rollback

1. Verify [bucket versioning](../../infra/aws/enable_bucket_versioning.sh).
   Give the GitHub publisher bucket list access for missing-object detection,
   read access to `football/current.json`, `football/releases/*/manifest.json`
   and `football/releases/*/directory.json` for comparison with the last
   published roster, and read/write access to `maintenance/shadow/football/*`
   for rehearsal. Active publication needs
   read/write access under `football/*`. Use the [serving policy](../../infra/aws/task-role-policy.json)
   for the directory and grant the tracker read access to its pinned inputs.
2. Set the GitHub variable `FF_ROSTER_MODE=shadow` to stage candidates in the
   existing [refresh workflow](../../.github/workflows/refresh-upcoming-week.yml).
   Inspect the roster step even if the workflow succeeds. Check 32 teams,
   missing and ambiguous IDs, source ages, and scheduled player parity.
   The equivalent standalone rehearsal uses the same bucket and credentials.

   ```sh
   FF_MODEL_S3_BUCKET="$S3_BUCKET" FF_ROSTER_MODE=shadow NFLREADPY_CACHE=off \
     python -m src.prediction.publish_rosters
   ```

3. Keep one production writer. With GitHub publishing, set `FF_ROSTER_MODE=active`
   and run a refresh. For Fargate, follow the [maintenance cutover](../../infra/maintenance/README.md#roster-releases)
   and set the stack's `RosterMode` independently. Verify the current pointer and
   forecast receipt. The tracker and serving deployment use the GitHub variable.
   Redeploy serving and check the directory release ID, age and coverage.
4. To roll back, drain active publishers, disable any roster-only schedule,
   return the stack and repository modes to `off` and redeploy serving. Refresh
   forecasts through the existing provider path. Retain prior releases and
   restore publication with a fresh verified collection.
