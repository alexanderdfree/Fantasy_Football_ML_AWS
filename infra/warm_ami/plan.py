"""Offline plans and cost/expiry ceilings for warm GPU AMI builds (stdlib-only).

Computes conservative worst-case USD spend bounds, enforces explicit timezone-aware
UTC expiration timestamps, and writes self-hashed write-once JSON plans/receipts.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import tempfile
import time
from collections.abc import Mapping
from contextlib import suppress
from datetime import UTC, datetime
from glob import escape
from pathlib import Path
from typing import Any

PLAN_KIND = "ff_gpu_warm_ami_plan"
BUILDER_HOURLY_USD_CAPS: dict[str, float] = {
    "m7a.large": 0.15,
    "c7i.4xlarge": 0.75,
    "c7i.8xlarge": 1.50,
    "g5.xlarge": 1.10,
    "g6.xlarge": 0.90,
    "g6.2xlarge": 1.10,
    "g6e.2xlarge": 2.40,
}
# Attached 100 GiB gp3 root volume + public IPv4 hourly reserve, rounded conservatively.
BUILDER_ATTACHED_USD_PER_HOUR = 0.05
_IMAGE_URI_RE = re.compile(
    r"^[0-9]{12}\.dkr\.ecr\.[a-z0-9-]+\.amazonaws\.com/[a-z0-9._/-]+(?:[:@][A-Za-z0-9._:-]+)$"
)


def canonical_json(value: object) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def json_sha256(value: object) -> str:
    return hashlib.sha256(canonical_json(value).encode("utf-8")).hexdigest()


def with_self_hash(value: Mapping[str, Any], field: str = "plan_sha256") -> dict[str, Any]:
    return {**value, field: json_sha256(value)}


def require_self_hash(value: object, field: str = "plan_sha256") -> None:
    if not isinstance(value, dict):
        raise ValueError("plan payload must be a JSON object")
    expected = json_sha256({k: v for k, v in value.items() if k != field})
    if value.get(field) != expected:
        raise ValueError(f"{field} differs from reviewed plan content")


def require_unused_receipt(path: Path) -> None:
    """Refuse overwriting an existing write-once plan or receipt path."""
    if path.exists(follow_symlinks=False) or any(path.parent.glob(escape(path.stem) + ".*.json")):
        raise ValueError(f"write-once path already exists: {path}")


def publish_json_once(payload: Mapping[str, Any], path: Path) -> None:
    """Atomically write canonical JSON once without overwriting existing receipts."""
    require_unused_receipt(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    data = (json.dumps(payload, sort_keys=True, indent=2, allow_nan=False) + "\n").encode("utf-8")
    tmp: str | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb", dir=str(path.parent), prefix=f".{path.name}.", delete=False
        ) as handle:
            tmp = handle.name
            handle.write(data)
        os.link(tmp, path)
    finally:
        if tmp is not None:
            with suppress(OSError):
                os.unlink(tmp)


def parse_utc_deadline(raw: str, *, now_epoch: float | None = None) -> float:
    """Parse an explicit timezone-aware ISO-8601 deadline and require it to be in the future."""
    if not isinstance(raw, str) or not raw.strip():
        raise ValueError("expires_utc requires an ISO-8601 timestamp with timezone offset")
    parsed = datetime.fromisoformat(raw.strip().replace("Z", "+00:00"))
    if parsed.tzinfo is None or parsed.utcoffset() is None:
        raise ValueError("expires_utc requires an explicit UTC/timezone offset")
    epoch = parsed.timestamp()
    now = time.time() if now_epoch is None else now_epoch
    if epoch <= now:
        raise ValueError("expires_utc must be strictly in the future")
    return epoch


def per_build_ceiling_usd(instance_type: str = "g6.xlarge", lease_s: int = 3600) -> float:
    """Conservative worst-case USD bound for a single warm-AMI builder lease."""
    if instance_type not in BUILDER_HOURLY_USD_CAPS:
        raise ValueError(f"unsupported warm-AMI builder instance type: {instance_type!r}")
    if lease_s <= 0 or lease_s > 4 * 3600:
        raise ValueError(f"lease_s must be within (0, 14400], got {lease_s}")
    hours = lease_s / 3600.0
    hourly = BUILDER_HOURLY_USD_CAPS[instance_type] + BUILDER_ATTACHED_USD_PER_HOUR
    return round(math.ceil(hourly * hours * 100.0) / 100.0, 2)


def build_plan(
    *,
    image_uri: str,
    region: str,
    instance_type: str,
    max_usd: float,
    expires_utc: str,
    now_epoch: float | None = None,
) -> dict[str, Any]:
    """Validate spend ceiling and UTC expiry and return a self-hashed build plan."""
    if not _IMAGE_URI_RE.fullmatch(image_uri):
        raise ValueError(f"image_uri must be a full ECR URI with tag or digest: {image_uri!r}")
    if not math.isfinite(max_usd) or max_usd <= 0:
        raise ValueError(f"max_usd must be positive and finite, got {max_usd!r}")
    now = time.time() if now_epoch is None else now_epoch
    deadline_epoch = parse_utc_deadline(expires_utc, now_epoch=now)
    lease_s = int(math.ceil(deadline_epoch - now))
    estimated_ceiling = per_build_ceiling_usd(instance_type, lease_s)
    if estimated_ceiling > max_usd:
        raise ValueError(
            f"worst-case lease cost ${estimated_ceiling:.2f} exceeds --max-usd ${max_usd:.2f} "
            f"for {instance_type} over {lease_s}s"
        )
    deadline_iso = datetime.fromtimestamp(deadline_epoch, tz=UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
    payload = {
        "kind": PLAN_KIND,
        "image_uri": image_uri,
        "region": region,
        "instance_type": instance_type,
        "lease_seconds": lease_s,
        "expires_utc": deadline_iso,
        "max_usd": round(float(max_usd), 2),
        "estimated_ceiling_usd": estimated_ceiling,
        "required_tags": {
            "Project": "fantasy-football",
            "ff-purpose": "warm-ami-build",
        },
    }
    return with_self_hash(payload, "plan_sha256")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image-uri", required=True)
    parser.add_argument("--region", default="us-east-1")
    parser.add_argument("--instance-type", default="g6.xlarge")
    parser.add_argument("--max-usd", type=float, required=True)
    parser.add_argument("--expires-utc", required=True)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    plan = build_plan(
        image_uri=args.image_uri,
        region=args.region,
        instance_type=args.instance_type,
        max_usd=args.max_usd,
        expires_utc=args.expires_utc,
    )
    if args.output is not None:
        publish_json_once(plan, args.output)
    print(json.dumps(plan, sort_keys=True, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
