"""Grade the actual weekly board, offline, without loading or rerunning a model.

S3 LastModified attests publication to the production feed, not visibility in
an individual browser. Select one version per kickoff before examining players.
Keep raw forecasts, version IDs and player identities out of the public report.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import tempfile
from bisect import bisect_left
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path

import boto3
import numpy as np
import pandas as pd
from botocore.exceptions import ClientError

from src.analysis.season_actuals import load_actuals, load_schedule
from src.analysis.season_espn_results import load_espn_results
from src.artifacts import snapshot_runtime, upcoming
from src.artifacts.upcoming_transfer import decode_artifact
from src.contracts.api import MODEL_SOURCES, POSITIONS, PREDICTION_FIELDS, SCORING_FORMATS
from src.serving.season_accuracy import EXPERTS, FILENAME, decode_report, s3_key

SEASON = 2026
_KEYS = ["week", "team", "position", "player_id"]
_EXPERT_FIELDS = {"espn": "espn_pred", "sleeper": "rotowire_pred"}
# #1566 switched Sleeper from position-specific heads to all offensive stats.
# The first two Week 1 slates predate that deployment (one lacks a revision).
_SLEEPER_FULL_SCORING = datetime(2026, 9, 12, tzinfo=UTC)


@dataclass(frozen=True)
class Publication:
    published_at: datetime
    version_id: str
    sha256: str
    data: dict


def _as_utc(value) -> datetime:
    timestamp = datetime.fromisoformat(value) if isinstance(value, str) else value
    if not isinstance(timestamp, datetime) or timestamp.tzinfo is None:
        raise ValueError("Publication and game timestamps must include a time zone")
    return timestamp.astimezone(UTC)


def load_publications(s3, bucket, key, kickoffs):
    """Fetch just the versions current at the required cutoffs, once per version.

    A tombstone, ambiguous same-second writes, or a slate that has withdrawn
    a player must never cause a search backwards for a better-looking roster.
    """
    versions = defaultdict(list)
    for page in s3.get_paginator("list_object_versions").paginate(Bucket=bucket, Prefix=key):
        for kind in ("Versions", "DeleteMarkers"):
            for item in page.get(kind, []):
                if item["Key"] == key:
                    version = item["VersionId"] if kind == "Versions" else None
                    versions[_as_utc(item["LastModified"])].append(version)
    times = sorted(versions)
    selected = {}
    for kickoff in kickoffs:
        i = bisect_left(times, _as_utc(kickoff)) - 1
        if i >= 0:
            candidates = versions[times[i]]
            if len(candidates) == 1 and candidates[0] not in (None, "null"):
                selected[kickoff] = times[i]

    def fetch(when):
        version = versions[when][0]
        response = s3.get_object(Bucket=bucket, Key=key, VersionId=version)
        with response["Body"] as stream:
            body = stream.read()
        if response["VersionId"] != version or _as_utc(response["LastModified"]) != when:
            raise ValueError("Publication identity changed during retrieval")
        data = decode_artifact(body)
        return Publication(when, version, hashlib.sha256(body).hexdigest(), data)

    unique = sorted(set(selected.values()))
    with ThreadPoolExecutor(max_workers=6) as pool:
        loaded = dict(zip(unique, pool.map(fetch, unique), strict=True))
    return {kickoff: loaded[when] for kickoff, when in selected.items()}


def _pregame_rows(game, publication):
    """Require a published, outcome-free version for this exact matchup."""
    if publication is None:
        return []
    data = publication.data
    if (
        not data["available"]
        or data.get("no_actuals") is not True
        or data["season"] != SEASON
        or data["week"] != game.week
    ):
        return []
    generated = _as_utc(data["generated_at"])
    # The object store records whole seconds. A locally generated timestamp
    # within that second is valid, but neither clock may reach kickoff.
    if (
        publication.published_at >= game.kickoff
        or generated >= game.kickoff
        or generated >= publication.published_at + timedelta(seconds=1)
    ):
        return []
    if data.get("inputs_fetched_at") and _as_utc(data["inputs_fetched_at"]) > generated:
        return []
    # Also respect any earlier start recorded in the archived slate.
    if "games" in data:
        matches = [entry for entry in data["games"] if entry.get("game_id") == game.game_id]
        if len(matches) != 1:
            return []
        recorded = matches[0]
        if (
            recorded.get("home_team") != game.home_team
            or recorded.get("away_team") != game.away_team
            or not recorded.get("kickoff")
            or max(generated, publication.published_at) >= _as_utc(recorded["kickoff"])
        ):
            return []
    for entry in data.get("source_status", {}).get("weather", []):
        if (
            entry.get("game_id") == game.game_id
            and entry.get("kickoff")
            and max(generated, publication.published_at) >= _as_utc(entry["kickoff"])
        ):
            return []

    matchup = {(game.home_team, game.away_team, 1), (game.away_team, game.home_team, 0)}
    forecasts = {}
    for fmt in SCORING_FORMATS:
        for row in data["scoring"][fmt]:
            if (row["team"], row.get("opponent"), row.get("is_home")) not in matchup:
                continue
            if row.get("actual") is not None:
                raise ValueError("A pregame forecast contains an observed score")
            identity = (row["team"], row["position"], row["player_id"])
            record = forecasts.setdefault(
                identity, dict(zip(_KEYS, (game.week, *identity), strict=True))
            )
            for key in PREDICTION_FIELDS:
                record[f"{fmt}_{key}"] = row.get(key)
            if row["position"] in ("QB", "RB", "WR", "TE"):
                for source, key in _EXPERT_FIELDS.items():
                    if source == "sleeper" and generated < _SLEEPER_FULL_SCORING:
                        continue
                    score = row.get(key)
                    if type(score) in (float, int) and np.isfinite(score):
                        record[f"{fmt}_{source}_pred"] = score
    return list(forecasts.values())


def _expert_masks(rows):
    """Grade only published native totals with matching provider-specific outcomes.

    The archive has no raw expert components. Never use model points as a
    substitute, infer a missing format or treat an all-zero placeholder as a
    projection. NFL.com has no independent verified forecast in this season.
    """
    for source in EXPERTS:
        if source not in _EXPERT_FIELDS:
            rows[f"{source}_projected"] = rows[f"{source}_matched"] = False
            continue
        preds = rows.reindex(columns=[f"{fmt}_{source}_pred" for fmt in SCORING_FORMATS]).astype(
            float
        )
        actuals = rows.reindex(
            columns=[f"{source}_actual_{fmt}" for fmt in SCORING_FORMATS]
        ).astype(float)
        projected = np.isfinite(preds).all(axis=1) & preds.ne(0).any(axis=1)
        rows[f"{source}_projected"] = projected
        rows[f"{source}_matched"] = projected & np.isfinite(actuals).all(axis=1)


def _expert_counts(rows):
    return {
        source: {
            "n": int(rows[f"{source}_matched"].sum()),
            "projected": int(rows[f"{source}_projected"].sum()),
        }
        for source in EXPERTS
    }


def _errors(errors):
    if errors is None or not len(errors):
        return dict.fromkeys(("rmse", "mae", "bias"))
    return {
        "rmse": round(float(np.sqrt((errors**2).mean())), 4),
        "mae": round(float(errors.abs().mean()), 4),
        "bias": round(float(errors.mean()), 4),
    }


def _metrics(rows, fmt):
    """Pool individual errors on each source's scoring basis."""
    matched = rows.loc[rows.matched]
    models = {
        source: _errors(matched[f"{fmt}_{source}_pred"] - matched[fmt]) for source in MODEL_SOURCES
    }
    experts = _expert_counts(rows)
    for source, stats in experts.items():
        errors = None
        if stats["n"]:
            sample = rows.loc[rows[f"{source}_matched"]]
            errors = sample[f"{fmt}_{source}_pred"] - sample[f"{source}_actual_{fmt}"]
        stats.update(_errors(errors))
    return {"n": len(matched), "projected": len(rows), "models": models, "experts": experts}


def _by_position(rows, fmt):
    return {
        "ALL": _metrics(rows, fmt),
        **{pos: _metrics(rows.loc[rows.position == pos], fmt) for pos in POSITIONS},
    }


def build_report(schedule, actuals, publications, as_of, *, espn_results=None):
    """Return the aggregate artifact and a separate local audit of player-week joins."""
    as_of = _as_utc(as_of)
    games = defaultdict(list)
    forecasts = []
    for game in schedule.itertuples():
        if game.season != SEASON or game.game_type != "REG":
            continue
        kickoff = None if pd.isna(game.kickoff) else _as_utc(game.kickoff)
        completed = bool(game.completed) and (kickoff is None or kickoff < as_of)
        status = "unknown_kickoff" if kickoff is None else "scheduled"
        entry = {
            "game_id": game.game_id,
            "away_team": game.away_team,
            "home_team": game.home_team,
            "kickoff": kickoff.isoformat() if kickoff else None,
            "completed": completed,
            "published_at": None,
            "generated_at": None,
            "revision": None,
            "sha256": None,
            "status": status,
            "n": 0,
            "projected": 0,
            "experts": {source: {"n": 0, "projected": 0} for source in EXPERTS},
        }
        games[game.week].append(entry)
        if not completed or kickoff is None:
            continue
        publication = publications.get(kickoff)
        rows = _pregame_rows(game, publication)
        if not rows:
            entry["status"] = "no_publication"
            continue
        entry.update(
            published_at=publication.published_at.isoformat(),
            generated_at=_as_utc(publication.data["generated_at"]).isoformat(),
            revision=publication.data.get("code_revision"),
            sha256=publication.sha256,
            projected=len(rows),
            positions=sorted({row["position"] for row in rows}),
        )
        forecasts.extend(
            dict(
                row,
                game_id=game.game_id,
                version_id=publication.version_id,
                forecast_roster_release=publication.data.get("roster_release_id"),
            )
            for row in rows
        )

    columns = [f"{fmt}_{key}" for fmt in SCORING_FORMATS for key in PREDICTION_FIELDS]
    expert_columns = [
        f"{fmt}_{source}_pred" for fmt in SCORING_FORMATS for source in _EXPERT_FIELDS
    ]
    rows = pd.DataFrame(
        forecasts,
        columns=[
            *_KEYS,
            "game_id",
            "version_id",
            "forecast_roster_release",
            *columns,
            *expert_columns,
        ],
    )
    rows = rows.merge(actuals, how="left", on=_KEYS, validate="one_to_one")
    if espn_results is not None:
        # ESPN can report a completed game before the weekly NFL box scores
        # arrive. Never require a model grade, but do require evidence the
        # player participated before accepting a metadata-only stat line.
        rows = rows.merge(
            espn_results, on=["week", "team", "player_id"], how="left", validate="many_to_one"
        )
        supported = rows.espn_has_event.eq(True) | rows.ppr.notna()
        rows.loc[~supported, [f"espn_actual_{fmt}" for fmt in SCORING_FORMATS]] = np.nan
    # All model columns use the same sample. A zero on either side is real.
    rows["matched"] = np.isfinite(rows[[*columns, *SCORING_FORMATS]].astype(float)).all(axis=1)
    _expert_masks(rows)
    provider_counts = {
        game_id: _expert_counts(sample) for game_id, sample in rows.groupby("game_id")
    }
    counts = rows.groupby("game_id").matched.sum().to_dict()
    results = set(zip(actuals.week, actuals.team, strict=True))
    for week, entries in games.items():
        for entry in entries:
            if not entry["projected"]:
                continue
            n = int(counts[entry["game_id"]])
            entry["n"] = n
            entry["experts"] = provider_counts[entry["game_id"]]
            if n:
                entry["status"] = "graded"
            elif any((week, entry[side]) in results for side in ("away_team", "home_team")):
                entry["status"] = "no_matches"
            else:
                entry["status"] = "pending_results"

    reports = {}
    for fmt in SCORING_FORMATS:
        reports[fmt] = {
            "schema_version": 1,
            "season": SEASON,
            "as_of": as_of.isoformat(),
            "scoring": fmt,
            "summary": _by_position(rows, fmt),
            "weeks": [
                {
                    "week": week,
                    "games": entries,
                    "by_position": _by_position(rows[rows.week == week], fmt),
                }
                for week, entries in sorted(games.items())
            ],
        }
    return reports, rows


def _recorded_games(report):
    """Pin the same pregame file even while a game's actuals are pending."""
    return {
        game["game_id"]: game
        for week in report["weeks"]
        for game in week["games"]
        if game["projected"]
    }


def _fixtures(report):
    return Counter(
        (game["away_team"], game["home_team"]) for week in report["weeks"] for game in week["games"]
    )


def publish(s3, bucket, key, body):
    """One conditional write. Never silently replace or lose a graded forecast."""
    report = decode_report(body)["ppr"]
    recorded = _recorded_games(report)
    fixtures = _fixtures(report)
    appearances = Counter(team for pair in fixtures.elements() for team in pair)
    if (
        not report["summary"]["ALL"]["n"]
        or len(report["weeks"]) != 18
        or len(appearances) != 32
        or set(appearances.values()) != {17}
    ):
        raise ValueError("No graded games or incomplete NFL schedule")
    try:
        previous = s3.get_object(Bucket=bucket, Key=key)
    except ClientError as exc:
        if exc.response["Error"]["Code"] != "NoSuchKey":
            raise
        condition = {"IfNoneMatch": "*"}
    else:
        with previous["Body"] as stream:
            old = decode_report(stream.read())["ppr"]
        if _as_utc(old["as_of"]) >= _as_utc(report["as_of"]):
            raise ValueError("Refusing to publish an older tracker")
        if _fixtures(old) != fixtures:
            raise ValueError("Season matchups changed, verify the schedule before replacing it")
        for game_id, prior in _recorded_games(old).items():
            current = recorded.get(game_id)
            if (
                current is None
                or prior["sha256"] != current["sha256"]
                or prior["published_at"] != current["published_at"]
                or current["n"] < prior["n"]
                or any(
                    current.get("experts", {}).get(source, {}).get("n", -1) < counts["n"]
                    or current["experts"][source]["projected"] != counts["projected"]
                    for source, counts in prior.get("experts", {}).items()
                )
            ):
                raise ValueError(f"{game_id} lost results or changed its publication")
        condition = {"IfMatch": previous["ETag"]}
    s3.put_object(Bucket=bucket, Key=key, Body=body, ContentType="application/json", **condition)


def _roster_inputs(s3, bucket):
    from src.artifacts.roster_release import load_frames

    if os.getenv("FF_ROSTER_MODE") != "active":
        return None, None
    frames, metadata = load_frames(
        s3,
        bucket,
        os.getenv("FF_ROSTER_RELEASE") or None,
        names={"weekly_rosters", "seasonal_rosters", "crosswalk"},
    )
    if metadata["season"] != SEASON:
        raise ValueError("Select a roster release matching the evaluation season")
    return frames, metadata["release_id"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bucket", default=os.getenv("FF_MODEL_S3_BUCKET"))
    parser.add_argument(
        "--output", type=Path, default=Path(snapshot_runtime._PREDICTIONS_CACHE_DIR) / FILENAME
    )
    parser.add_argument(
        "--audit", type=Path, help="Optional local player-level join and version IDs (Parquet)"
    )
    parser.add_argument(
        "--publish", action="store_true", help="Also replace the production tracker report"
    )
    args = parser.parse_args()
    if not args.bucket:
        parser.error(
            "Set FF_MODEL_S3_BUCKET or pass --bucket for the production publication archive"
        )
    s3 = boto3.client("s3")
    schedule = load_schedule(SEASON)
    roster_frames, roster_release = _roster_inputs(s3, args.bucket)
    actuals = load_actuals(SEASON, schedule, roster_frames=roster_frames, include_experts=True)
    as_of = datetime.now(UTC)
    played = schedule.loc[schedule.completed & schedule.kickoff.lt(as_of)]
    espn = load_espn_results(
        SEASON,
        played.week.unique(),
        crosswalk=roster_frames["crosswalk"] if roster_frames is not None else None,
    )
    publications = load_publications(
        s3, args.bucket, upcoming._s3_artifact_key(), played.kickoff.unique()
    )
    reports, rows = build_report(schedule, actuals, publications, as_of, espn_results=espn)
    body = json.dumps(reports, allow_nan=False, separators=(",", ":")).encode()
    decode_report(body)
    if args.audit:
        rows["actuals_roster_release"] = roster_release
        rows.to_parquet(args.audit, index=False)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=args.output.parent, delete=False) as handle:
        handle.write(body)
    os.replace(handle.name, args.output)
    summary = reports["ppr"]["summary"]["ALL"]
    graded_count = sum(g["n"] > 0 for g in _recorded_games(reports["ppr"]).values())
    print(
        f"{graded_count}/{len(played)} games graded, "
        f"{summary['n']}/{summary['projected']} player-weeks matched. Wrote {args.output}"
    )
    for source, stats in summary["experts"].items():
        print(f"{source}: {stats['n']}/{stats['projected']} offensive player-weeks graded")
    if args.publish:
        publish(s3, args.bucket, s3_key(os.getenv("FF_MODEL_S3_PREFIX", "models")), body)


if __name__ == "__main__":
    main()
