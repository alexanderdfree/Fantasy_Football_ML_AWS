"""Immutable evidence for a particular live forecast, outside serving snapshots.

The maintenance control Lambda imports this module without the model stack.
Only the publisher can turn staged evidence into an observed live snapshot.
"""

from __future__ import annotations

import hashlib
import os
import tempfile
from datetime import UTC, datetime
from pathlib import Path

from src.artifacts.storage import canonical_bytes, content_id

SCHEMA_VERSION = 1
ARCHIVE_DIRECTORY = "forecast_archive"
STAGE_FILE = "forecast_evidence.json"
SOURCE_CLOCKS = (
    "slate",
    "weather",
    "roster",
    "injuries",
    "inactives",
    "depth",
    "practice",
    "contracts",
    "experts",
    "history",
)


def policy_id(models: dict) -> str:
    """Bind served choices, fit cutoffs, immutable bundles and live inference code."""
    return content_id(models)


def verify_pair(evidence: dict, forecast: dict) -> None:
    """Check the complete forecast, including all scoring formats, before publication."""
    if (
        evidence.get("schema_version") != SCHEMA_VERSION
        or evidence.get("evidence_kind") != "staged"
        or not forecast.get("available")
        or not forecast.get("input_signature")
        or evidence.get("policy_id") != policy_id(evidence["models"])
        or (evidence["season"], evidence["week"]) != (forecast["season"], forecast["week"])
        or canonical_bytes(evidence["forecast"]) != canonical_bytes(forecast)
    ):
        raise ValueError("Forecast and staged archive evidence disagree")


def _put_once(s3, bucket, key, body):
    try:
        s3.put_object(
            Bucket=bucket, Key=key, Body=body, ContentType="application/json", IfNoneMatch="*"
        )
    except Exception as error:
        if getattr(error, "response", {}).get("Error", {}).get("Code") not in {
            "PreconditionFailed",
            "412",
        }:
            raise
        stream = s3.get_object(Bucket=bucket, Key=key)["Body"]
        try:
            if stream.read(len(body) + 1) != body:
                raise RuntimeError(f"Conflicting forecast archive object {key}") from error
        finally:
            stream.close()


def _write_once(path: Path, body: bytes):
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temp = tempfile.mkstemp(dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as stream:
            stream.write(body)
        try:
            os.link(temp, path)
        except FileExistsError:
            if path.read_bytes() != body:
                raise RuntimeError(f"Conflicting forecast archive file {path}") from None
    finally:
        os.unlink(temp)


def archive_publication(
    evidence: dict, *, bucket: str = "", prefix: str = "models", directory=None, s3=None
) -> str:
    """Publish the evidence *after* the live write succeeds, with a conservative clock.

    Local-only builds are visibly distinct and cannot enter prospective grading.
    Model selection must never depend on the local clock of a later download.
    """
    stamp = datetime.now(UTC).isoformat()
    kind = "observed_live_snapshot" if bucket else "local_snapshot"
    document = {
        **evidence,
        "evidence_kind": "historical_replay" if evidence.get("historical_replay") else kind,
        "forecast_available_at": stamp,
    }
    body = canonical_bytes(document)
    digest = hashlib.sha256(body).hexdigest()
    relative = (
        Path(ARCHIVE_DIRECTORY)
        / f"season={document['season']}"
        / f"week={document['week']:02d}"
        / f"{digest}.json"
    )
    if bucket:
        if s3 is None:
            import boto3

            s3 = boto3.client("s3")
        key = f"{prefix.strip('/')}/predictions_cache/{relative.as_posix()}"
        _put_once(s3, bucket, key, body)
        print(f"[forecast_archive] policy_id={document['policy_id']} key={key}")
        return key
    path = Path(directory) / relative
    _write_once(path, body)
    return str(path)
