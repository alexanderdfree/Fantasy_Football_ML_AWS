"""Small shared contracts for workers and the import-light control Lambda."""

from __future__ import annotations

import json
import re
from datetime import UTC, datetime

from src.artifacts.model_sync import POSITIONS, history_prefix, load_manifest_snapshot, manifest_key
from src.artifacts.storage import MISSING_KEYS


def timestamp(value: str) -> datetime:
    result = datetime.fromisoformat(value.replace("Z", "+00:00"))
    if result.tzinfo is None:
        raise ValueError("Timestamp must include its timezone")
    return result.astimezone(UTC)


def now_iso() -> str:
    return datetime.now(UTC).isoformat()


def run_key(run_id: str, filename: str) -> str:
    if not re.fullmatch(r"[a-f0-9]{64}", run_id):
        raise ValueError("Invalid maintenance run ID")
    if not re.fullmatch(r"[a-z][a-z0-9_.-]*", filename):
        raise ValueError("Invalid receipt filename")
    return f"maintenance/runs/{run_id}/{filename}"


def get_json(s3, bucket: str, key: str, *, optional=False):
    try:
        response = s3.get_object(Bucket=bucket, Key=key)
    except Exception as error:
        if optional and getattr(error, "response", {}).get("Error", {}).get("Code") in MISSING_KEYS:
            return None, None
        raise
    body = response["Body"]
    try:
        payload = body.read(8 * 1024 * 1024 + 1)
    finally:
        body.close()
    if len(payload) > 8 * 1024 * 1024:
        raise ValueError(f"Oversized JSON object: {key}")
    return json.loads(payload), response.get("ETag")


def model_pins(s3, bucket: str) -> dict:
    """Resolve every stable artifact once, including its consumed manifest ETag."""
    pins = {}
    for pos in POSITIONS:
        key = manifest_key("models", pos)
        manifest, etag = load_manifest_snapshot(s3, bucket, "models", pos)
        entry = (manifest or {}).get("stable") or {}
        if not str(entry.get("key", "")).startswith(history_prefix("models", pos)) or not etag:
            raise ValueError(f"No verified stable manifest for {pos}")
        pins[pos] = {"artifact": entry, "manifest_key": key, "etag": etag}
    return pins


def assert_models_current(s3, bucket: str, pins: dict) -> None:
    for pos, pin in pins.items():
        manifest, etag = load_manifest_snapshot(s3, bucket, "models", pos)
        if (
            pin["manifest_key"] != manifest_key("models", pos)
            or etag != pin["etag"]
            or (manifest or {}).get("stable") != pin["artifact"]
        ):
            raise RuntimeError(f"Model {pos} changed during maintenance; start a fresh run")
