"""Build a league directory before forecasting. A failed forecast can't undo a roster."""

from __future__ import annotations

import gzip
import json
import os
from datetime import UTC, datetime

import pandas as pd

from src.artifacts import roster_release
from src.artifacts.storage import canonical_bytes
from src.config import SEASONS
from src.data import espn_live

PUBLIC_COLUMNS = [
    "player_id",
    "espn_id",
    "name",
    "team",
    "position",
    "status",
    "injury_status",
    "inactive",
    "depth_rank",
]


def _transactions(previous, current, as_of):
    """Observed changes between complete releases. Observation time is not trade time."""
    rows = []
    if previous:
        old = {p["espn_id"]: p for p in previous["players"]}
        new = {p["espn_id"]: p for p in current}
        for espn_id in sorted(old.keys() | new.keys()):
            before, after = old.get(espn_id, {}), new.get(espn_id, {})
            if any(before.get(field) != after.get(field) for field in ("team", "status")):
                rows.append(
                    (
                        as_of,
                        espn_id,
                        after.get("player_id") or before.get("player_id"),
                        before.get("team"),
                        after.get("team"),
                        before.get("status"),
                        after.get("status"),
                    )
                )
    return pd.DataFrame(
        rows,
        columns=[
            "observed_at",
            "espn_id",
            "player_id",
            "previous_team",
            "team",
            "previous_status",
            "status",
        ],
        dtype="string",
    )


def _parquet(frame):
    # DataFrame.attrs can contain non-JSON provenance. Keep it in metadata.json.
    clean = frame.copy(deep=False)
    clean.attrs.clear()
    return clean.to_parquet(index=False, compression="zstd")


def stage_frames(s3, bucket, tables, metadata, *, shadow=False):
    directory = tables["rosters"][PUBLIC_COLUMNS].copy()
    required = directory[["espn_id", "name", "team", "position", "status"]]
    if (
        required.isna().any().any()
        or required.astype("string").apply(lambda s: s.str.strip().eq("")).any().any()
        or directory.team.nunique() != 32
        or directory.espn_id.duplicated().any()
        or directory.player_id.dropna().duplicated().any()
    ):
        raise ValueError("Roster directory is incomplete or has conflicting identities")
    # Keep IDs stable in Parquet, JSON, and the changes table even when the
    # provider supplies numeric values or there are no injuries this week.
    for col in ("espn_id", "player_id", "injury_status"):
        directory[col] = directory[col].astype("string")
    directory["depth_rank"] = directory.depth_rank.astype("Float64")
    directory["inactive"] = directory.inactive.astype("boolean")
    players = json.loads(directory.sort_values(["team", "espn_id"]).to_json(orient="records"))
    prior = roster_release.current_manifest(s3, bucket)
    if prior is not None:
        prior = roster_release.load_directory(s3, bucket, release_id=prior["release_id"])
    tables = {
        **tables,
        "rosters": tables["rosters"].assign(**{key: directory[key] for key in PUBLIC_COLUMNS}),
        "transactions": _transactions(prior, players, metadata["as_of"]),
    }
    details = dict(
        metadata,
        source_revision=os.getenv("GITHUB_SHA"),
        missing_player_ids=int(directory.player_id.isna().sum()),
    )
    raw = details.pop("raw")
    files = {name: _parquet(frame) for name, frame in tables.items()}
    files["directory.json"] = canonical_bytes(players)
    files["metadata.json"] = canonical_bytes(details)
    files["espn.json.gz"] = gzip.compress(canonical_bytes(raw), mtime=0)
    return roster_release.stage(
        s3,
        bucket,
        files,
        season=details["season"],
        week=details["week"],
        as_of=details["as_of"],
        previous=prior and prior["release_id"],
        shadow=shadow,
    )


def stage_current(s3, bucket, *, shadow=False):
    from src.prediction.roster_sources import collect

    now = datetime.now(UTC)
    target = espn_live.next_unplayed_week(max(SEASONS[-1], now.year - (now.month < 3)))
    if target is None:
        return None
    tables, metadata = collect(*target)
    return stage_frames(s3, bucket, tables, metadata, shadow=shadow)


def main():
    import boto3

    mode = os.environ.get("FF_ROSTER_MODE", "off")
    if mode == "off":
        return
    if mode not in {"active", "shadow"}:
        raise ValueError("Invalid FF_ROSTER_MODE")
    bucket = os.environ["FF_MODEL_S3_BUCKET"]
    s3 = boto3.client("s3")
    release_id = stage_current(s3, bucket, shadow=mode == "shadow")
    if release_id is None:
        print("Verified offseason, retaining the most recent directory")
        return
    if mode == "active":
        roster_release.promote(s3, bucket, release_id)
        # Pin the exact version for the rest of this workflow.
        if "GITHUB_ENV" in os.environ:
            with open(os.environ["GITHUB_ENV"], "a") as output:
                print(f"FF_ROSTER_RELEASE={release_id}", file=output)
    print(f"Verified {mode} roster {release_id}")


if __name__ == "__main__":
    main()
