"""Publish a pregame-only reference slate for offline and serving evaluation.

Uses the complete archived forecast pool, not players selected by realized stats.
No actuals, model predictions, or training features enter this artifact.
"""

from __future__ import annotations

import argparse
import json
import os
from datetime import UTC, datetime

import pandas as pd

from src.config import POSITIONS, ROLLING_ORIGIN_TEST_SEASONS, TEST_SEASONS
from src.data.espn_projections import load_espn_with_gsis_id
from src.data.expert_sources import load_sleeper_with_gsis_id, project_expert_comparison
from src.shared.evaluation_cohorts import (
    KEYS,
    REFERENCE_FILENAME,
    REFERENCE_VERSION,
    reference_coverage,
    reference_path,
    regular_season_rows,
)


def build_reference(seasons, *, rotowire_loader=None, espn_loader=None) -> pd.DataFrame:
    """Rank one shared-component forecast per position. Only K uses ESPN."""
    seasons = sorted({int(season) for season in seasons if int(season) >= 2018})
    loaders = {
        "rotowire": rotowire_loader or load_sleeper_with_gsis_id,
        "espn": espn_loader or load_espn_with_gsis_id,
    }
    raw = {name: load(seasons) for name, load in loaders.items()} if seasons else {}
    parts = []
    for pos in POSITIONS:
        source = "espn" if pos == "K" else "rotowire"
        forecasts = raw.get(source)
        # A partial fetch cannot silently narrow the slate.
        if forecasts is None or any(
            value is False
            for key, value in forecasts.attrs.items()
            if key.endswith("fetch_complete_v1")
        ):
            continue
        frame = project_expert_comparison(forecasts, pos, "ppr", source=source)
        if frame.empty:
            continue
        frame = regular_season_rows(frame[frame["season"].isin(seasons)]).dropna(
            subset=["expert_pred_total"]
        )
        frame["player_id"] = frame["player_id"].astype(str)
        if frame.duplicated(KEYS).any():
            raise ValueError(f"Duplicate {source} forecast player-weeks for {pos}")
        frame = frame.rename(columns={"expert_pred_total": "reference_pred"}).sort_values(
            ["season", "week", "reference_pred", "player_id"], ascending=[True, True, False, True]
        )
        frame["reference_rank"] = frame.groupby(["season", "week"]).cumcount() + 1
        frame["position"] = pos
        frame["reference_source"] = source
        parts.append(frame)
    columns = [*KEYS, "position", "reference_pred", "reference_rank", "reference_source"]
    result = (
        pd.concat(parts, ignore_index=True)[columns] if parts else pd.DataFrame(columns=columns)
    )
    result["reference_version"] = REFERENCE_VERSION
    result["generated_at"] = datetime.now(UTC).isoformat()
    return result


def write_reference(seasons, *, upload=False, rotowire_loader=None, espn_loader=None):
    """Replace requested seasons atomically and preserve other historical slates."""
    from src.data.cache_io import atomic_write_parquet
    from src.data.release import assert_source_fetch_allowed

    assert_source_fetch_allowed(reference_path())
    frame = build_reference(
        seasons,
        rotowire_loader=rotowire_loader,
        espn_loader=espn_loader,
    )
    if frame.empty:
        raise ValueError(
            "No valid archived pregame reference forecasts; existing artifact retained"
        )
    path = reference_path()
    if path.exists():
        old = pd.read_parquet(path)
        replaced = old["season"].isin(seasons) & old["reference_version"].eq(REFERENCE_VERSION)
        slate_keys = ["position", *KEYS]
        archived = pd.MultiIndex.from_frame(old.loc[replaced, slate_keys])
        refreshed = pd.MultiIndex.from_frame(frame[slate_keys])
        if len(archived.difference(refreshed)):
            raise ValueError(
                "Reference refresh loses archived forecast coverage; existing artifact retained"
            )
        old = old[~replaced]
        frame = pd.concat([old, frame], ignore_index=True)
    path.parent.mkdir(parents=True, exist_ok=True)
    atomic_write_parquet(frame, str(path))
    if upload:
        import boto3

        bucket = os.environ.get("FF_MODEL_S3_BUCKET", "").strip()
        if not bucket:
            raise ValueError("FF_MODEL_S3_BUCKET is required to publish the evaluation reference")
        boto3.client("s3").upload_file(str(path), bucket, f"data/raw/{REFERENCE_FILENAME}")
    return frame


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seasons", nargs="+", type=int)
    parser.add_argument("--positions", nargs="+", choices=POSITIONS, help="Subset for preflight")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--upload", action="store_true")
    mode.add_argument(
        "--preflight",
        action="store_true",
        help="Check local reference coverage without fetching or writing. Defaults to all rolling origins.",
    )
    args = parser.parse_args()
    if args.preflight:
        checks = [
            reference_coverage(position, season)
            for season in args.seasons or ROLLING_ORIGIN_TEST_SEASONS
            for position in args.positions or POSITIONS
        ]
        print(json.dumps(checks, indent=2))
        if any(check["status"] != "available" for check in checks):
            raise SystemExit(1)
        return
    if args.positions:
        parser.error("--positions requires --preflight")
    frame = write_reference(args.seasons or TEST_SEASONS, upload=args.upload)
    print(f"Wrote {len(frame)} pregame reference rows to {reference_path()}")


if __name__ == "__main__":
    main()
