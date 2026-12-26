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

from src.config import POSITIONS, ROLLING_ORIGIN_TEST_SEASONS
from src.data.espn_projections import ESPN_EXCLUDED_WEEKS, load_espn_with_gsis_id
from src.data.expert_sources import (
    NoProjectionRows,
    load_sleeper_with_gsis_id,
    project_expert_comparison,
)
from src.shared.evaluation_cohorts import (
    KEYS,
    REFERENCE_FILENAME,
    REFERENCE_VERSION,
    reference_coverage,
    reference_path,
    regular_season_rows,
)


def _rank_season(season, loaders, *, require_coverage):
    from src.data.release import DataReleaseError

    # The RotoWire cache key contains the exact season list. Fetching the
    # whole range in one call would omit the single-season cache required
    # to replay the historical dashboard from a sealed release.
    raw = {}
    for source, load in loaders.items():
        try:
            forecasts = load([season])
        except NoProjectionRows as exc:
            if require_coverage:
                raise DataReleaseError(f"Incomplete {source} fetch for {season}") from exc
            print(f"Skipping {source} {season}: {exc}")
            continue
        # A partial fetch cannot silently narrow the slate.
        if (
            forecasts is None
            or forecasts.empty
            or any(
                value is False
                for key, value in forecasts.attrs.items()
                if key.endswith("fetch_complete_v1")
            )
        ):
            if require_coverage:
                raise DataReleaseError(f"Incomplete {source} fetch for {season}")
            continue
        forecasts = forecasts[forecasts["season"].eq(season)]
        if source == "espn":
            # Distinguish the known missing yardage field from a failed fetch.
            if (
                require_coverage
                and season == 2022
                and not set(range(1, 19)).issubset(forecasts["week"])
            ):
                raise DataReleaseError("Incomplete espn fetch for 2022")
            excluded = [week for year, week in ESPN_EXCLUDED_WEEKS if year == season]
            forecasts = forecasts[~forecasts["week"].isin(excluded)]
        raw[source] = forecasts
    for pos in POSITIONS:
        source = "espn" if pos == "K" else "rotowire"
        forecasts = raw.get(source)
        if forecasts is None or forecasts.empty:
            continue
        frame = project_expert_comparison(forecasts, pos, "ppr", source=source)
        if frame.empty:
            continue
        frame = regular_season_rows(frame).dropna(subset=["expert_pred_total"])
        frame["player_id"] = frame["player_id"].astype(str)
        if frame.duplicated(KEYS).any():
            raise ValueError(f"Duplicate {source} forecast player-weeks for {pos}")
        frame = frame.rename(columns={"expert_pred_total": "reference_pred"}).sort_values(
            ["season", "week", "reference_pred", "player_id"], ascending=[True, True, False, True]
        )
        frame["reference_rank"] = frame.groupby(["season", "week"]).cumcount() + 1
        frame["position"] = pos
        frame["reference_source"] = source
        if not frame.empty:
            yield frame


def build_reference(
    seasons, *, rotowire_loader=None, espn_loader=None, require_coverage=False
) -> pd.DataFrame:
    """Rank one shared-component forecast per position. Only K uses ESPN."""
    seasons = sorted({int(season) for season in seasons if int(season) >= 2018})
    loaders = {
        "rotowire": rotowire_loader or load_sleeper_with_gsis_id,
        "espn": espn_loader or load_espn_with_gsis_id,
    }
    parts = [
        frame
        for season in seasons
        for frame in _rank_season(season, loaders, require_coverage=require_coverage)
    ]
    columns = [*KEYS, "position", "reference_pred", "reference_rank", "reference_source"]
    result = (
        pd.concat(parts, ignore_index=True)[columns] if parts else pd.DataFrame(columns=columns)
    )
    result["reference_version"] = REFERENCE_VERSION
    result["generated_at"] = datetime.now(UTC).isoformat()
    return result


def _validate_coverage(frame, seasons):
    """Refuse unexpected holes before replacing any part of the reference."""
    from src.data.release import DataReleaseError

    # Selective uploads retain other seasons without re-running their loaders.
    # A contaminated archive can have 24 ranks even in an excluded week.
    kickers = frame[frame["position"].eq("K") & frame["reference_version"].eq(REFERENCE_VERSION)]
    for year, week in ESPN_EXCLUDED_WEEKS:
        if (kickers["season"].eq(year) & kickers["week"].eq(week)).any():
            raise DataReleaseError(f"Evaluation reference contains excluded ESPN K {year} W{week}")

    failures = []
    for year in seasons:
        for pos in POSITIONS:
            check = reference_coverage(pos, year, reference=frame)
            if check["status"] == "available":
                continue
            # The release can preserve the rest of the archive while the
            # actual grading checks still report these two source limitations.
            if pos == "K":
                if year == 2022 and check.get("reason") == "no_reference_for_evaluation_seasons":
                    print(
                        "K 2022 unavailable: ESPN omitted projected made field-goal yardage (214)"
                    )
                    continue
                missing = {tuple(key) for key in check.get("missing_weeks", [])}
                if missing and missing <= ESPN_EXCLUDED_WEEKS and not check["short_slates"]:
                    print(f"K {year} partial: incomplete ESPN projections for {sorted(missing)}")
                    continue
            failures.append(check)
    if failures:
        raise DataReleaseError(f"Evaluation reference unavailable or incomplete: {failures}")


def write_reference(
    seasons, *, upload=False, rotowire_loader=None, espn_loader=None, require_coverage=False
):
    """Replace requested seasons atomically and preserve other historical slates."""
    from src.data.cache_io import atomic_write_parquet
    from src.data.release import assert_source_fetch_allowed

    assert_source_fetch_allowed(reference_path())
    seasons = sorted({int(year) for year in seasons})
    frame = build_reference(
        seasons,
        rotowire_loader=rotowire_loader,
        espn_loader=espn_loader,
        require_coverage=require_coverage or upload,
    )
    if require_coverage and not upload:
        _validate_coverage(frame, seasons)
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
    if upload:
        # Even a selective refresh replaces the entire shared object.
        current = frame[frame["reference_version"].eq(REFERENCE_VERSION)]
        _validate_coverage(current, sorted(set(ROLLING_ORIGIN_TEST_SEASONS).union(seasons)))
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
    parser.add_argument(
        "--seasons",
        nargs="+",
        type=int,
        help="Select seasons for local diagnostics. Uploads still require all rolling origins.",
    )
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
    frame = write_reference(
        args.seasons or ROLLING_ORIGIN_TEST_SEASONS,
        upload=args.upload,
        require_coverage=args.seasons is None or args.upload,
    )
    print(f"Wrote {len(frame)} pregame reference rows to {reference_path()}")


if __name__ == "__main__":
    main()
