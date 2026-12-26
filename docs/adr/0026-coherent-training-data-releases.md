# ADR-0026: Coherent training-data releases

**Status:** Accepted

## Context

Refreshing only the three split files left Batch and serving with independently
aged raw dependencies. In the September 2026 audit, a current-code rebuild and
production preparation differed on thousands of rows because red-zone caches,
team statistics, identity bridges, and splits came from different generations.
Column presence did not detect changed source values or changed aggregation
semantics. Kickers also fetched historical 2025 PBP on every load.

## Decision

Publish raw dependencies and train/validation/test splits as one immutable,
content-addressed data release. The producer completes the full data build,
prewarms derived K/DST inputs and the shared evaluation reference, and seals its
file hashes, source-code hashes, runtime versions, and source-season coverage.
Uploading is a separate step and rejects missing or changed seals. Every file is
uploaded and verified before the single current-release pointer advances.
The producer verifies that historical loader dependencies can be replayed;
an optional-source fetch failure cannot silently create an incomplete release.

Consumers resolve a release once, verify its manifest and files, finish local
hydration, and only then prepare models. Batch split branches, EC2, tuning, and
A/B fleets receive one pinned release ID. Model and branch metrics retain it;
combining branches from different releases fails. Local hydration installs files
after all downloads pass validation; it is not an atomic transaction across two
mounted directories, so consumers must bootstrap before opening data files.

An aggregate training-history run also binds its data release, alongside the
source revision and seed. Results with another or unknown release cannot enter a
pinned run. Workflow retry attempts use separate split staging identifiers so a
late branch from an older attempt cannot overwrite the current attempt's input.

Historical source caches in a pinned release are read-only inputs. Missing or
incompatible caches raise `DataReleaseError`; network fallback must not convert
them to a mixed generation or zero-filled optional feature. Semantic cache
versions invalidate old weekly, depth-rank, red-zone, and opportunity data.
Historical kicker backfill PBP and player identity/name metadata are cached with
the release. `FF_DATA_RELEASE=legacy` is an explicit migration/rollback mode,
not an automatic fallback when a manifest is missing.

The live builder needs current-season data in addition to the frozen training
history. Its CLI starts a fresh child with a copied mutable raw-data overlay and
an explicit original-history directory. This initializes existing cache-path
imports without process-global patching and retains the normal model/split and
artifact paths. Historical subsets are filtered from the full sealed archive;
only uncovered seasons can fetch into a separate, explicitly allowed live
cache. Schedule/team rollups modify the overlay, never the original release.

Deployment and training gates verify that a published release matches the
data-producing source files in the image revision. Initial migration therefore
waits for the first successful publication before replacing the running service
or submitting new training jobs. A failed rebuild or timeout fails the gate;
absence of a pending marker is not evidence that data is ready. Documentation or
unrelated changes can reuse a matching release.

The execution and serving integration in [ADR-0027](0027-versioned-prediction-and-execution-contracts.md)
uses this release ID as the only new dataset authority. Build plans, standalone
run receipts, model metadata and cache-schema-10 snapshots preserve it. Serving
data advancement requires a fully verified matching snapshot and the readiness
transaction; it cannot independently replace raw data beneath a running model.
Captured provider response files are included in the sealed inventory. Retained
releases without captures can only replay their existing historical derived
caches with network fallback forbidden.

Within one build, the [producer](../../src/data/build.py) shares a season's
play-by-play download across red-zone, D/ST and kicker requests. The adapter
retains only the columns these consumers use and discards them on exit.
[Capture and replay](../../tests/data/test_refresh_sources.py) still identify
each request by its full projection. Concurrent source loaders inherit the
caller's capture or replay context and combine results in request order.

## Completeness and identity

An absent upstream season is recorded in coverage metadata. The legacy 2012
snap-count releases are empty. A fresh build missing that year can supplement
it from the [verified 2012 release](https://github.com/nflverse/nflverse-data/releases/download/snap_counts/snap_counts_new_2012.parquet).
The producer checks the file digest before admission, captures the response
with its native identities and uses the legacy columns for the combined frame.
Later years retain their existing source. An unavailable or changed supplement
leaves 2012 coverage unknown. Sealed inputs replay exactly as captured.
The [reconciliation record](../../todo/fixed-archive/snap-history-2026-12.md)
documents the checks required before accepting another version.

Invalid player IDs are excluded before roster merges and feature engineering.
Participation first uses unambiguous fantasy ID crosswalk pairs, then unique
roster PFR/ESPN identities and exact normalized team-season names. A conflicting
PFR mapping cannot serve as its own corroboration through the ESPN column.
When several teams claim a player-week with no statistical row, only a
unique weekly roster match can identify the club for a restored game.
The weekly join uses normalized team when supplied. Missing duplicates do
not erase a measured rate. Repeated identical rates count once and conflicting
observed rates remain unknown. Confirmed participation survives a disputed
rate when every observation has a positive offensive snap count. NFL-documented name
variants provide a final conservative bridge; ambiguous names stay unresolved.
The one additional Nathan/Nate Carter alias is tied to his GSIS identity and
roster context, with the official Falcons source recorded in the helper.
Identity sources are part of the release rather than a per-run network lookup.

## Consequences

- Changing data definitions requires rebuilding a release and rebaselining
  affected positions; equal schemas do not establish equal inputs.
- A model result can be traced to exact data files and producer code.
- A failed publication leaves the previous current release available.
- The old unversioned objects remain available for explicit rollback, but new
  default readers require a compatible release.
- Publication and model deployment remain separate authorized operations.

## References

- [Data release producer/consumer](../../src/data/release.py)
- [Rollout gate](../../src/scripts/wait_data_release.py)
- [Source identities](../../src/data/identity.py)
- [Live builder overlay](../../src/data/live_build.py)
- [Training-data audit incident](../../todo/fixed-archive/training-data-audit-remediation-2026-09.md)

## Changelog

- 2026-12-26 · New releases include [annual nflverse transactions](../../src/data/transactions.py)
  alongside the weekly inputs. The producer requires every configured league year.
  [Replay tests](../../tests/data/test_transactions.py) cover independent season
  reads and the exclusive calendar cutoff. Existing models can still read
  older releases without requesting transactions.

- 2026-12-26 · Reuse seasonal play-by-play downloads within one release while preserving individual provider records.

- **2026-12-26** — Recover verified 2012 participation for new releases and prevent conflicting snap identities from multiplying player-weeks. (PR #1681.)

- 2026-12-26 · [Expert sources](../../src/data/expert_sources.py) share
  cache, identity matching and retry rules. The reference builder reads its
  providers directly. The release waiter reads literal producer membership
  from the image revision without executing that revision’s code.

- 2026-12-26 · Bound the [refresh](../../src/data/build.py) cache with
  temporary projected Parquet files and serialize concurrent downloads of
  the same season. Other seasons can load in parallel. Check all changed files before installing
  them by atomic rename, using a destination-side temporary copy on EXDEV.
  Publish the seal after installation.

- **2026-09-10** — Add a staged-publication option for scheduled maintenance: seal and verify immutable candidates before a separate compatible cache/data activation (ADR-0028). Default CI publication behavior is retained.

- **2026-09-10** — Seal, verify, publish, pin, and gate coherent raw/split releases;
  isolate live-data overlays and record source coverage. (PR #1564)

- **2026-09-10** — Bind typed execution plans, standalone receipts and serving
  snapshot rollback to this canonical release authority. (PR #1566)
