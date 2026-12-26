"""Bound both Optuna searches to strictly pre-checkpoint development data.

Only pure standard-library dependencies at import time. Submitters and
collectors use the same study identity without requiring a training runtime.
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

from src.config import CACHE_DIR, DEVELOPMENT_SEASONS, K_FIRST_SEASON, SPLITS_DIR, TRAIN_SEASONS

DEFAULT_ORIGIN = DEVELOPMENT_SEASONS[-1]


def validate_origin(origin: int) -> int:
    if origin not in DEVELOPMENT_SEASONS:
        raise ValueError(f"Select a development origin in {DEVELOPMENT_SEASONS}, got {origin}")
    return origin


def add_origin_argument(parser):
    parser.add_argument(
        "--origin",
        type=int,
        choices=DEVELOPMENT_SEASONS,
        default=os.environ.get("FF_TUNE_ORIGIN", str(DEFAULT_ORIGIN)),
        help="Score year T. Search ends at T-2, reserving T-1 for finalist checkpoint selection.",
    )


def validation_years(origin: int, folds: int) -> list[int]:
    """Keep both the outer checkpoint year and scored year out of the search."""
    validate_origin(origin)
    return list(range(origin - 1 - folds, origin - 1))


def dataset_identity() -> str:
    """Use the verified release pin or fingerprint unpinned local search inputs."""
    from src.data.release import _MANAGED_RAW_PREFIXES, SEAL_NAME, _json_bytes, _record

    release = os.environ.get("FF_DATA_RELEASE")
    raw = Path(CACHE_DIR)
    train = Path(SPLITS_DIR) / "train.parquet"
    marker = raw / ".release.json"
    if marker.is_file():
        recorded = json.loads(marker.read_text())["release_id"]
        if release and release != recorded:
            raise ValueError("Selected tuning data does not match the local release")
        release = recorded
    # A read-only --print-best lookup may use a supplied pin without local data.
    if release and release != "legacy" and not train.exists() and not marker.exists():
        from src.orchestration.datasets import require_id

        return require_id(release, "tuning release")
    # Verify the bytes a trial can consume. Never open the outer val/test
    # files. A marker by itself cannot certify a different split directory.
    records = {"splits/train.parquet": _record(train)}
    records.update({f"raw/{p.name}": _record(p) for p in sorted(raw.glob("*.parquet"))})
    seal = train.parent / SEAL_NAME
    if seal.exists():
        manifest = json.loads(seal.read_text())
        digest = hashlib.sha256(_json_bytes(manifest)).hexdigest()
        expected = {
            name: record
            for name, record in manifest["files"].items()
            if name == "splits/train.parquet"
            or (Path(name).parent == Path("raw") and name.endswith(".parquet"))
        }
        # Hydration leaves unrelated operator caches (e.g. FFToday) alone.
        # Check every listed input and reject any extra managed cache.
        records = {
            name: value
            for name, value in records.items()
            if name == "splits/train.parquet"
            or name in expected
            or Path(name).name.startswith(_MANAGED_RAW_PREFIXES)
        }
        if records != expected or (release and release != "legacy" and digest != release):
            raise ValueError("Tuning data differs from the selected release")
        return digest
    if release and release != "legacy":
        raise ValueError("Tuning data release is missing its split manifest")
    return hashlib.sha256(_json_bytes(records)).hexdigest()


def study_protocol(origin, release, *, folds, seeds):
    return {
        "recipe": "development_v1",
        "origin": validate_origin(origin),
        "validation_seasons": validation_years(origin, folds),
        "checkpoint_season": origin - 1,
        "fit_start": TRAIN_SEASONS[0],
        "k_fit_start": K_FIRST_SEASON,
        "eligibility": "minimum_games_in_fit_only",
        "imputation": "fold_train_only",
        "objective": "fantasy_rmse_ppr",
        "dataset_id": release,
        "seeds": list(seeds),
    }


def study_version(profile, protocol):
    digest = hashlib.sha256(json.dumps(protocol, sort_keys=True).encode()).hexdigest()
    return f"{profile}_dev{protocol['origin']}_{digest[:24]}"


def search_frame(position, cfg, through):
    """Read the shared training partition or a native, unfiltered frame."""
    import pandas as pd

    if through > DEVELOPMENT_SEASONS[-1] or through not in TRAIN_SEASONS:
        raise ValueError(f"Invalid development data boundary {through}")
    if position in {"K", "DST"}:
        from src.shared.position_data import native_frame_and_config

        frame, cfg = native_frame_and_config(position, cfg, through=through)
    else:
        frame = pd.read_parquet(
            Path(SPLITS_DIR) / "train.parquet", filters=[("season", "<=", through)]
        )
    start = K_FIRST_SEASON if position == "K" else TRAIN_SEASONS[0]
    frame = frame.loc[frame.season.between(start, through) & frame.season_type.eq("REG")].copy()
    return frame, cfg


def search_folds(position, cfg, origin, *, count):
    """Build each fold before minimum-games eligibility and learned fills."""
    from src.data.split import expanding_window_folds

    years = validation_years(origin, count)
    frame, cfg = search_frame(position, cfg, years[-1])
    folds = expanding_window_folds(
        frame,
        val_seasons=years,
        min_train_season=K_FIRST_SEASON if position == "K" else TRAIN_SEASONS[0],
    )
    for year, (_, train, val) in zip(years, folds, strict=True):
        if train.empty or val.empty or train.season.max() >= year or not val.season.eq(year).all():
            raise ValueError(f"{position} invalid or unavailable search fold for {year}")
    return folds, cfg
