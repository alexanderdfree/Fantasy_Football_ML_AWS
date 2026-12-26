"""Read the offline 2026 tracker without loading players, models or archived forecasts."""

import json
import logging
import math
import os
import threading
from contextlib import closing
from datetime import datetime, timedelta
from pathlib import Path
from time import monotonic

from src.artifacts import snapshot_runtime, upcoming_transfer
from src.contracts.api import MODEL_SOURCES, POSITIONS, SCORING_FORMATS

FILENAME = "season_accuracy_2026.json"
EXPERTS = ("espn", "sleeper", "nflcom")
_MAX_BYTES = 4 * 1024 * 1024
_REFRESH_SECONDS = 60
_STATUSES = {
    "graded",
    "scheduled",
    "pending_results",
    "no_publication",
    "no_matches",
    "unknown_kickoff",
}


def s3_key(prefix: str = "models") -> str:
    return "/".join(filter(None, (prefix.strip("/"), "predictions_cache", FILENAME)))


def _validate_counts(row):
    n, projected = row["n"], row["projected"]
    if type(n) is not int or type(projected) is not int or not 0 <= n <= projected:
        raise ValueError("Invalid tracker coverage")


def _validate_errors(values, n):
    for key in ("rmse", "mae", "bias"):
        value = values[key]
        if n == 0 and value is None:
            continue
        if (
            n == 0
            or type(value) not in (float, int)
            or not math.isfinite(value)
            or (key != "bias" and value < 0)
        ):
            raise ValueError("Invalid tracker metric")


def _validate_experts(row, experts, position=None):
    if ("experts" in row) != bool(experts):
        raise ValueError("Partial tracker expert data")
    for source in experts:
        stats = row["experts"][source]
        _validate_counts(stats)
        if stats["projected"] > row["projected"] or (
            stats["projected"] and (source == "nflcom" or position in ("K", "DST"))
        ):
            raise ValueError("Invalid tracker expert coverage")
        if position:
            _validate_errors(stats, stats["n"])


def _validate_stats(groups, experts):
    for position in ("ALL", *POSITIONS):
        row = groups[position]
        _validate_counts(row)
        for model in MODEL_SOURCES:
            _validate_errors(row["models"][model], row["n"])
        _validate_experts(row, experts, position)
    _check_totals(groups["ALL"], [groups[p] for p in POSITIONS])


def _check_totals(total, parts):
    for key in ("n", "projected"):
        if total[key] != sum(part[key] for part in parts):
            raise ValueError("Inconsistent tracker totals")
    if "experts" in total:
        for source in EXPERTS:
            _check_totals(total["experts"][source], [part["experts"][source] for part in parts])


def _utc(value):
    timestamp = datetime.fromisoformat(value)
    if timestamp.utcoffset() != timedelta(0):
        raise ValueError("Tracker timestamp must be UTC")
    return timestamp


def _validate_game(game):
    _validate_counts(game)
    if (
        game["status"] not in _STATUSES
        or (game["status"] == "graded") != bool(game["n"])
        or type(game["completed"]) is not bool
        or any(
            not isinstance(game[k], str) or not game[k]
            for k in ("game_id", "home_team", "away_team")
        )
    ):
        raise ValueError("Invalid tracker game")
    kickoff, published, generated = (
        _utc(game[k]) if game.get(k) is not None else None
        for k in ("kickoff", "published_at", "generated_at")
    )
    if game["projected"] and not (
        game["completed"]
        and kickoff
        and published
        and generated
        and isinstance(game.get("sha256"), str)
        and len(game["sha256"]) == 64
        and published < kickoff
        and generated < kickoff
    ):
        raise ValueError("No pregame forecast evidence")


def decode_report(body: bytes) -> dict:
    """Admit one complete generation, never a mixture of scoring formats."""
    if len(body) > _MAX_BYTES:
        raise ValueError("Oversized season tracker")
    try:
        data = json.loads(body)
        timestamp = data["ppr"]["as_of"]
        _utc(timestamp)
        # Rolling deployment can still serve an entirely model-only v1 report.
        experts = EXPERTS if "experts" in data["ppr"]["summary"]["ALL"] else ()
        coverage = None
        for scoring in SCORING_FORMATS:
            report = data[scoring]
            if (
                report["schema_version"] != 1
                or report["season"] != 2026
                or report["scoring"] != scoring
                or report["as_of"] != timestamp
                or not report["weeks"]
            ):
                raise ValueError("Incompatible season tracker")
            _validate_stats(report["summary"], experts)
            counts = {}
            games = {}
            for week in report["weeks"]:
                number = week["week"]
                if type(number) is not int or not 1 <= number <= 18 or number in counts:
                    raise ValueError("Invalid tracker week")
                if not isinstance(week["games"], list):
                    raise ValueError("Invalid tracker games")
                for game in week["games"]:
                    _validate_game(game)
                    _validate_experts(game, experts)
                    if game["game_id"] in games:
                        raise ValueError("Duplicate tracker game")
                    games[game["game_id"]] = (number, game)
                _validate_stats(week["by_position"], experts)
                _check_totals(week["by_position"]["ALL"], week["games"])
                counts[number] = tuple(
                    (row["n"], row["projected"])
                    for p in POSITIONS
                    for row in (
                        week["by_position"][p],
                        *(week["by_position"][p]["experts"][source] for source in experts),
                    )
                )
            for pos in POSITIONS:
                _check_totals(
                    report["summary"][pos], [w["by_position"][pos] for w in report["weeks"]]
                )
            if coverage is not None and (games, counts) != coverage:
                raise ValueError("Scoring formats cover different games or position groups")
            coverage = games, counts
        return data
    except (KeyError, TypeError, OverflowError, RecursionError) as exc:
        raise ValueError("Malformed season tracker") from exc


def _read(bucket, path):
    if not bucket:
        with Path(path).open("rb") as stream:
            return stream.read(_MAX_BYTES + 1)
    # Use the live artifact client's bounded timeouts and single attempt.
    response = upcoming_transfer._client().get_object(Bucket=bucket, Key=path)
    with closing(response["Body"]) as stream:
        body = stream.read(_MAX_BYTES + 1)
    if len(body) != response["ContentLength"]:
        raise ValueError("Incomplete season tracker")
    return body


class ReportCache:
    """One app-local last-good copy. Even cold failures get a short retry interval."""

    def __init__(self):
        self._lock = threading.Lock()
        self._source = None
        self._report = None
        self._refresh_at = 0
        self._failed = False

    def get(self, scoring: str) -> dict | None:
        bucket = os.getenv("FF_MODEL_S3_BUCKET", "").strip()
        path = (
            s3_key(os.getenv("FF_MODEL_S3_PREFIX", "models"))
            if bucket
            else Path(snapshot_runtime._PREDICTIONS_CACHE_DIR) / FILENAME
        )
        source = (bucket, path)
        with self._lock:
            if source != self._source:
                self._source = source
                self._report = None
                self._refresh_at = 0
            if monotonic() >= self._refresh_at:
                try:
                    self._report = decode_report(_read(*source))
                    self._failed = False
                except Exception as exc:  # Keep the last valid report on storage/decoding failures.
                    logging.getLogger(__name__).warning(
                        "Season tracker refresh failed (%s)", type(exc).__name__
                    )
                    self._failed = True
                self._refresh_at = monotonic() + _REFRESH_SECONDS
            if self._report is None:
                return None
            report = self._report[scoring]
            return {**report, "refresh_failed": True} if self._failed else report
