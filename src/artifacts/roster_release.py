"""Verified, immutable roster releases, independent of model and historical releases.

The Lambda control package uses only the manifest and publication functions.
The API downloads only the compact, allowlisted directory. Parquet belongs to
offline jobs and is imported lazily.
"""

from __future__ import annotations

import hashlib
import io
import json
import re
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime, timedelta

from botocore.exceptions import ClientError

from src.artifacts.storage import (
    WRITE_CONFLICTS,
    canonical_bytes,
    content_id,
    optional_object,
    put_json,
)

PREFIX = "football"
SHADOW = "maintenance/shadow/football"
CURRENT = f"{PREFIX}/current.json"
TABLES = frozenset(
    {
        "players",
        "player_ids",
        "rosters",
        "transactions",
        "injuries",
        "inactives",
        "depth_charts",
        "weekly_rosters",
        "seasonal_rosters",
        "crosswalk",
        "player_metadata",
        "active_rosters",
    }
)
_FILES = TABLES | {"directory.json", "metadata.json", "espn.json.gz"}
_MAX_BYTES = 64 * 1024 * 1024
_HASH = re.compile(r"[0-9a-f]{64}")


def _read(response, limit=_MAX_BYTES):
    with response["Body"] as stream:
        data = stream.read(limit + 1)
    if len(data) > limit:
        raise ValueError("Oversized roster object")
    return data


def _key(prefix, release_id, name):
    if not _HASH.fullmatch(release_id):
        raise ValueError("Invalid roster release ID")
    if name == "espn.json.gz":
        return f"{prefix}/raw/espn/{release_id}.json.gz"
    # One directory per table so Athena never scans mixed Parquet schemas.
    path = f"{name}/data.parquet" if name in TABLES else name
    return f"{prefix}/releases/{release_id}/{path}"


def _record(body):
    return {"bytes": len(body), "sha256": hashlib.sha256(body).hexdigest()}


def _manifest(body, expected=None):
    data = json.loads(body)
    release_id = data.pop("release_id")
    if (
        data.get("schema") != 1
        or content_id(data) != release_id
        or (expected is not None and release_id != expected)
        or set(data["files"]) != _FILES
        or not 1 <= data["week"] <= 18
        or datetime.fromisoformat(data["as_of"]).tzinfo is None
    ):
        raise ValueError("Invalid roster manifest")
    return dict(data, release_id=release_id)


def _current(s3, bucket):
    response = optional_object(s3, bucket, CURRENT)
    if response is None:
        return None, None
    return _manifest(_read(response, 65536)), response["ETag"]


def current_manifest(s3, bucket):
    return _current(s3, bucket)[0]


def _resolve(s3, bucket, release_id):
    if release_id is None:
        current = current_manifest(s3, bucket)
        if current is None:
            raise FileNotFoundError("No published roster")
        return current
    key = _key(PREFIX, release_id, "manifest.json")
    return _manifest(_read(s3.get_object(Bucket=bucket, Key=key), 65536), release_id)


def _verified(s3, bucket, manifest, name, prefix=PREFIX):
    record = manifest["files"][name]
    key = _key(prefix, manifest["release_id"], name)
    body = _read(s3.get_object(Bucket=bucket, Key=key), min(record["bytes"], _MAX_BYTES))
    if _record(body) != record:
        raise ValueError(f"Roster checksum mismatch for {name}")
    return body


def _immutable(s3, bucket, key, body):
    try:
        s3.put_object(Bucket=bucket, Key=key, Body=body, IfNoneMatch="*")
    except ClientError as exc:
        if exc.response["Error"]["Code"] not in WRITE_CONFLICTS:
            raise
        if _read(s3.get_object(Bucket=bucket, Key=key)) != body:
            raise ValueError(f"Conflicting immutable roster object {key}") from exc


def stage(s3, bucket, files, *, season, week, as_of, previous, shadow=False):
    """Upload all inputs and views first. Only the control role advances current."""
    if set(files) != _FILES or any(not 0 < len(body) <= _MAX_BYTES for body in files.values()):
        raise ValueError("Invalid roster inventory")
    prefix = SHADOW if shadow else PREFIX
    data = {
        "schema": 1,
        "season": season,
        "week": week,
        "as_of": as_of,
        "previous_release_id": previous,
        "files": {name: _record(body) for name, body in files.items()},
    }
    release_id = content_id(data)
    body = canonical_bytes(dict(data, release_id=release_id))
    manifest = _manifest(body)

    def upload(name):
        _immutable(s3, bucket, _key(prefix, release_id, name), files[name])
        _verified(s3, bucket, manifest, name, prefix)

    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(upload, sorted(files)))
    _immutable(s3, bucket, _key(prefix, release_id, "manifest.json"), body)
    return release_id


def promote(s3, bucket, release_id):
    """Publish exactly the staged generation, preventing stale or concurrent regressions."""
    prior, etag = _current(s3, bucket)
    if prior and prior["release_id"] == release_id:
        return prior
    manifest = _resolve(s3, bucket, release_id)
    timestamp = datetime.fromisoformat(manifest["as_of"])
    if not -timedelta(minutes=5) <= datetime.now(UTC) - timestamp <= timedelta(hours=4):
        raise ValueError("Roster inputs are not fresh")
    if manifest["previous_release_id"] != (prior and prior["release_id"]) or (
        prior
        and (
            timestamp <= datetime.fromisoformat(prior["as_of"])
            or (manifest["season"], manifest["week"]) < (prior["season"], prior["week"])
        )
    ):
        raise ValueError("Roster candidate was superseded")
    for name in sorted(_FILES):
        _verified(s3, bucket, manifest, name)
    conditions = {"IfMatch": etag} if prior else {"IfNoneMatch": "*"}
    put_json(s3, bucket, CURRENT, manifest, **conditions)
    return manifest


def _identity(manifest):
    return {name: manifest[name] for name in ("release_id", "season", "week", "as_of")}


def load_directory(s3, bucket, *, known_release=None, release_id=None):
    manifest = _resolve(s3, bucket, release_id)
    if known_release == manifest["release_id"]:
        return None
    players = json.loads(_verified(s3, bucket, manifest, "directory.json"))
    return dict(_identity(manifest), players=players)


def _metadata(s3, bucket, manifest):
    details = json.loads(_verified(s3, bucket, manifest, "metadata.json"))
    return {**details, **_identity(manifest)}


def load_metadata(s3, bucket, release_id=None):
    return _metadata(s3, bucket, _resolve(s3, bucket, release_id))


def load_frames(s3, bucket, release_id=None, *, names=None):
    """Resolve current once, or replay a specific snapshot even after a trade."""
    import pandas as pd

    manifest = _resolve(s3, bucket, release_id)
    names = TABLES if names is None else set(names)
    if not names <= TABLES:
        raise ValueError("Unknown roster table")
    metadata = _metadata(s3, bucket, manifest)
    frames = {
        name: pd.read_parquet(io.BytesIO(_verified(s3, bucket, manifest, name)))
        for name in sorted(names)
    }
    return frames, metadata
