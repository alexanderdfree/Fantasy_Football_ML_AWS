"""Export the prepared, unscaled per-game frames that synthetic-history recipes consume.

Skill positions (QB/RB/WR/TE) start from the split parquets and run the shared
production preparation once, without training: the exported frame is the
train split after target computation, schedule and team box-score merges and
feature engineering (``PreparedDataset.train``). DST is built the way its
runner builds it, from the raw caches (team-level rows, no split parquets),
and additionally exports the opponent-offense per-game frame its second
attention stream reads plus the regular-season weekly player slice that frame
was aggregated from (the replay's identity control rebuilds the stream from
it). Nothing is fetched here; the raw caches must already be hydrated from a
verified data release (ADR-0026). Outputs are published into a new directory
with their hashes so a cohort manifest can tie back to the exact export. The
production preparation logs to stdout, so the CLI's JSON summary is the final
stdout line.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from src.analysis.synthetic_history import (
    KEYS,
    OPPONENT_WEEKLY_COLUMNS,
    _frame_hash,
    code_hashes,
    duplicate_game_keys,
    publish_artifact_dir,
    runtime_versions,
    validate_opponent_per_game,
    validate_opponent_weekly,
)
from src.analysis.synthetic_history_schema import POSITION_HISTORY_SCHEMAS
from src.config import CACHE_DIR, SEASONS, SPLITS_DIR, TRAIN_SEASONS, VAL_SEASONS
from src.data.cache_io import cache_signature
from src.data.release import require_cached_sources
from src.data.split import read_split
from src.features.engineer import build_opp_offense_per_game_df
from src.prediction.bundle import file_digest
from src.shared.pipeline import _prepare_position_data
from src.shared.registry import get_config
from src.shared.weather_features import TEAM_CODE_NORMALIZATION
from src.training.context import raw_data_dir

SKILL_POSITIONS = ("QB", "RB", "WR", "TE")
EXPORT_POSITIONS = tuple(POSITION_HISTORY_SCHEMAS)
# Shared preparation code whose edits change exported values; per-position
# modules are added per export.
SOURCE_LOADER_PATHS = (
    "shared/pipeline.py",
    "shared/feature_build.py",
    "shared/position_data.py",
    "shared/team_box_score.py",
    "features/engineer.py",
    "data/preprocessing.py",
)
DUPLICATE_KEY_SCOPE = (
    "whole prepared frame; a cohort manifest reports only the recipe's position, "
    "regular-season and donor-season pool"
)
DST_WEEKLY_COLUMNS = OPPONENT_WEEKLY_COLUMNS
DST_RAW_CACHES = ("weekly", "schedules", "team_stats", "dst_scoring_pbp_v1")


def _check_prepared(prepared, position: str):
    """The prepared dataset must match the registry and carry every consumed column."""
    schema = POSITION_HISTORY_SCHEMAS[position]
    if tuple(prepared.feature_columns) != schema.feature_columns:
        raise ValueError(
            f"prepared {position} feature columns differ from the registry; "
            "the preparation and the position whitelist disagree"
        )
    frame = prepared.train
    required = {*KEYS, *schema.source_columns, *schema.feature_columns}
    missing = sorted(required - set(frame.columns))
    if missing:
        raise ValueError(f"prepared {position} frame lacks columns: {missing}")
    if frame[KEYS].isna().any().any():
        raise ValueError(f"prepared {position} frame has missing player/season/week keys")
    return prepared


def export_skill_source(position: str, *, splits_dir: Path = Path(SPLITS_DIR)):
    """The prepared dataset of a skill position, built as production builds it.

    Returns the production ``PreparedDataset``; ``.train`` is the enriched,
    unscaled frame recipes consume, ``.feature_columns`` must match the registry
    and ``.data_id`` identifies the splits, configuration and side inputs.
    """
    if position not in SKILL_POSITIONS:
        raise ValueError(f"{position} is not a skill position; DST exports from its raw caches")
    train = read_split(Path(splits_dir) / "train.parquet")
    val = read_split(Path(splits_dir) / "val.parquet")
    prepared = _prepare_position_data(position, get_config(position), train, val)
    return _check_prepared(prepared, position)


def dst_raw_cache_files() -> dict[str, Path]:
    """The raw caches the DST build and the opponent stream read, named as the loaders name them."""
    root = Path(raw_data_dir(CACHE_DIR))
    signature = cache_signature(list(SEASONS))
    return {name: root / f"{name}_{signature}.parquet" for name in DST_RAW_CACHES}


def _require_opponent_schedule_scores(weekly: pd.DataFrame, schedules: pd.DataFrame) -> None:
    """Check observations before the production opponent builder zero-fills them."""
    keys = ["opponent_team", "season", "week"]
    needed = weekly.rename(columns={"recent_team": "opponent_team"})[keys].copy()
    needed["opponent_team"] = needed["opponent_team"].replace(TEAM_CODE_NORMALIZATION)
    # Match the production groupby: missing grouping keys do not form a game.
    needed = needed.dropna().drop_duplicates()
    schedules = schedules.loc[schedules["game_type"].eq("REG")]
    scores = pd.concat(
        [
            schedules[[f"{side}_team", "season", "week", f"{side}_score"]].rename(
                columns={f"{side}_team": "opponent_team", f"{side}_score": "score"}
            )
            for side in ("home", "away")
        ],
        ignore_index=True,
    )
    scores["opponent_team"] = scores["opponent_team"].replace(TEAM_CODE_NORMALIZATION)
    # The native builder keeps the first schedule row for each normalized key.
    observed = needed.merge(
        scores.drop_duplicates(keys), on=keys, how="left", validate="one_to_one"
    )
    missing = observed.loc[~np.isfinite(pd.to_numeric(observed["score"], errors="coerce")), keys]
    if not missing.empty:
        raise ValueError(
            "opponent weekly games lack observed schedule scores: "
            f"{missing.head(8).to_dict('records')}; hydrate complete schedules before exporting"
        )


def export_dst_source():
    """DST: the runner's team-level build, prepared, plus the opponent stream inputs.

    Returns ``(prepared, per_game, weekly, cache_digests)``: the production
    ``PreparedDataset``
    (train seasons), the opponent-offense per-game frame built by the
    production aggregation from the regular-season weekly player slice, and
    that slice itself (the columns the aggregation reads).
    """
    from src.dst.data import build_data
    from src.dst.features import compute_features
    from src.dst.targets import compute_targets

    caches = dst_raw_cache_files()
    missing_caches = sorted(name for name, path in caches.items() if not path.is_file())
    if missing_caches:
        # build_data would fetch a missing team-stats cache; an export never fetches.
        raise ValueError(
            f"DST raw caches missing under {raw_data_dir(CACHE_DIR)}: {missing_caches}; "
            "hydrate the data release first"
        )
    team_cache = caches["team_stats"]
    if "_team_stats_schema_v2" not in pq.read_schema(team_cache).names:
        raise ValueError(
            "DST team_stats cache is incompatible with the native loader; "
            "hydrate a current data release before exporting"
        )
    digests = {name: file_digest(path) for name, path in caches.items()}
    # An unsealed cache directory must obey the same source-fetch boundary as
    # a release. A later digest check cannot prevent a refresh, and a partial
    # fetch may return new inputs without changing the old cache at all.
    with require_cached_sources(team_cache.parent):
        frame = compute_targets(build_data(allow_scoring_fetch=False))
        # The team-logo column feeds nothing here and would make the exported
        # values depend on connectivity.
        frame = frame.drop(columns=[c for c in ("headshot_url",) if c in frame.columns])
        compute_features(frame)
        train = frame[frame["season"].isin(TRAIN_SEASONS)].copy()
        val = frame[frame["season"].isin(VAL_SEASONS)].copy()
        prepared = _check_prepared(
            _prepare_position_data("DST", get_config("DST"), train, val), "DST"
        )
        weekly_path = caches["weekly"]
        missing = sorted(set(DST_WEEKLY_COLUMNS) - set(pq.read_schema(weekly_path).names))
        if missing:
            raise ValueError(f"weekly cache lacks the opponent-offense columns: {missing}")
        weekly = validate_opponent_weekly(
            pd.read_parquet(weekly_path, columns=list(DST_WEEKLY_COLUMNS))
        )
        _require_opponent_schedule_scores(weekly, pd.read_parquet(caches["schedules"]))
        per_game = validate_opponent_per_game(
            build_opp_offense_per_game_df(weekly), POSITION_HISTORY_SCHEMAS["DST"]
        )
    rewritten = sorted(name for name, path in caches.items() if file_digest(path) != digests[name])
    if rewritten:
        raise ValueError(
            f"raw caches changed during the export: {rewritten}; "
            "hydrate a current data release and rerun without concurrent cache writers"
        )
    return prepared, per_game, weekly, digests


def canonical_values_hash(frame: pd.DataFrame) -> str:
    """Row-order-independent fingerprint, so duplicate game rows cannot reorder it."""
    row_hashes = pd.util.hash_pandas_object(frame, index=False).to_numpy()
    return _frame_hash(frame.iloc[np.argsort(row_hashes, kind="stable")])


def _manifest(
    position: str, prepared, *, splits: dict, extra_code_paths: tuple[str, ...] = ()
) -> dict:
    frame = prepared.train
    lower = position.lower()
    return {
        "position": position,
        "source": f"{lower}.parquet",
        "rows": int(len(frame)),
        "columns": int(len(frame.columns)),
        "seasons": sorted(int(s) for s in frame["season"].unique()),
        "duplicate_game_keys": duplicate_game_keys(frame),
        "duplicate_game_keys_scope": DUPLICATE_KEY_SCOPE,
        "train_seasons": list(TRAIN_SEASONS),
        "val_seasons": list(VAL_SEASONS),
        "values_sha256": canonical_values_hash(frame),
        "prepared_data_id": str(prepared.data_id),
        "splits": splits,
        "versions": runtime_versions(),
        "code_sha256": code_hashes(
            (
                "analysis/synthetic_history_sources.py",
                f"{lower}/config.py",
                f"{lower}/features.py",
                "shared/position_pipeline.py",
                *(("dst/data.py", "dst/targets.py") if position == "DST" else ()),
                *extra_code_paths,
                *SOURCE_LOADER_PATHS,
            )
        ),
    }


def _export(position: str, splits_dir: Path) -> tuple[dict[str, pd.DataFrame], dict]:
    """The parquets to publish and the complete manifest for a position."""
    lower = position.lower()
    if position != "DST":
        prepared = export_skill_source(position, splits_dir=splits_dir)
        splits = {
            split: file_digest(Path(splits_dir) / f"{split}.parquet") for split in ("train", "val")
        }
        return {f"{lower}.parquet": prepared.train}, _manifest(position, prepared, splits=splits)
    prepared, per_game, weekly, cache_digests = export_dst_source()
    manifest = _manifest(
        position,
        prepared,
        splits={},
        extra_code_paths=(
            "shared/aggregate_targets.py",
            "shared/weather_features.py",
            "data/dst_scoring.py",
            "data/loader.py",
            "data/release.py",
        ),
    )
    manifest.update(
        {
            "opponent_per_game": "dst_opponent_per_game.parquet",
            "opponent_per_game_rows": int(len(per_game)),
            "opponent_per_game_values_sha256": _frame_hash(per_game),
            "opponent_weekly": "dst_opponent_weekly.parquet",
            "opponent_weekly_rows": int(len(weekly)),
            "opponent_weekly_values_sha256": canonical_values_hash(weekly),
            "opponent_weekly_columns": list(DST_WEEKLY_COLUMNS),
            "raw_caches": cache_digests,
            "raw_cache_dir": str(raw_data_dir(CACHE_DIR)),
            "excluded_columns": ["headshot_url"],
        }
    )
    files = {
        "dst.parquet": prepared.train,
        "dst_opponent_per_game.parquet": per_game,
        "dst_opponent_weekly.parquet": weekly,
    }
    return files, manifest


def write_sources(position: str, output: Path, *, splits_dir: Path = Path(SPLITS_DIR)) -> Path:
    output = Path(output)
    if output.exists():
        raise FileExistsError(f"output already exists: {output}")
    files, manifest = _export(position, Path(splits_dir))

    def _write(directory: Path) -> None:
        for name, frame in files.items():
            frame.to_parquet(directory / name, index=False)

    return publish_artifact_dir(output, _write, manifest, manifest_name="sources.json")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--position", required=True, type=str.upper, choices=EXPORT_POSITIONS)
    parser.add_argument(
        "--splits-dir",
        type=Path,
        default=Path(SPLITS_DIR),
        help="Split parquets for skill positions (DST reads the raw caches instead)",
    )
    parser.add_argument(
        "--output", type=Path, required=True, help="New source directory (never overwritten)"
    )
    args = parser.parse_args(argv)
    try:
        output = write_sources(args.position, args.output, splits_dir=args.splits_dir)
    except (ValueError, TypeError, OSError, KeyError, RuntimeError) as exc:
        parser.exit(2, f"synthetic-history-sources: {exc}\n")
    manifest = json.loads((output / "sources.json").read_text())
    sys.stdout.flush()
    print(
        json.dumps(
            {
                "output": str(output),
                "rows": manifest["rows"],
                "source": manifest["source"],
                "duplicate_game_keys": len(manifest["duplicate_game_keys"]),
                "opponent_per_game_rows": manifest.get("opponent_per_game_rows"),
            }
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
