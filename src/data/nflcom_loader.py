"""Fetch + cache + name-normalize NFL.com weekly projection CSVs.

Source: https://github.com/hvpkod/NFL-Data — community archive of NFL.com's
official weekly fantasy projections (2015-2025), one CSV per (year, week,
position).

Provides two public entry points:

    load_nflcom_projections(seasons, ...) -> pd.DataFrame
        One row per (player_name, position, season, week). Raw stats are mapped
        to our internal target names (passing_yards, rushing_tds, etc.). Cached
        to ``data/raw/nflcom_projections_v2_{seasons_sig}_{weeks_sig}.parquet``
        (a contiguous season range renders as ``{min}_{max}``; a sparse list
        adds a disambiguating hash — see ``cache_signature``).

    load_nflcom_with_gsis_id(seasons, ...) -> pd.DataFrame
        Same frame, joined to ``player_id`` (gsis_id) via roster lookup. Cached
        separately. Raises if global match rate falls below ``min_match_rate``.

Mirrors the cache idiom of ``src/data/loader.py``: parquet under
``data/raw/`` (gitignored), idempotent, season-range suffix in the filename.
``_CACHE_VERSION`` is baked into the filename so future schema changes can
invalidate old caches without surgery.
"""

from __future__ import annotations

from itertools import product

import numpy as np
import pandas as pd

from src.config import CACHE_DIR
from src.data import nfl_source
from src.data.cache_io import atomic_write_parquet, cache_signature
from src.data.expert_sources import (
    join_projection_rosters,
    load_projection_pages,
    read_projection_cache,
    read_projection_url,
)
from src.data.identity import normalize_team_code, valid_player_ids

NFLCOM_BASE = "https://raw.githubusercontent.com/hvpkod/NFL-Data/main/NFL-data-Players"
NFLCOM_POSITIONS: tuple[str, ...] = ("QB", "RB", "WR", "TE", "K")
"""Positions available in upstream archive. There is no DST/Defense file."""

NFLCOM_DEFAULT_WEEKS = tuple(range(1, 19))  # NFL regular season is 18 weeks since 2021.
# v2 retains cross-position offense stats; v1 caches already lost those values.
_CACHE_VERSION = "v2"
_FETCH_COMPLETE_ATTR = "nflcom_fetch_complete_v1"

_MAX_FETCH_WORKERS = 8  # Concurrent (year, week, position) HTTP fetches.

# NFL.com 'Fum' column is total fumbles; our internal `fumbles_lost` target is
# the lost subset. League-average lost rate is ~50%; impact on FP is ~0.1 pt/game
# so this approximation is fine. Documented here so it shows up in code search.
_FUM_LOST_RATIO = 0.5


# Map NFL.com column names -> our internal target names, per position.
# QB/RB/WR/TE share the offensive-stat schema and we map every relevant column.
# K's projected file is per-distance-bucket FG/PAT counts, which doesn't align
# with our K raw-stat targets — only `nflcom_projected_pts` (their PlayerWeekProjectedPts)
# is reusable downstream.
_OFFENSE_COLUMN_MAP = {
    "PassingYDS": "passing_yards",
    "PassingTD": "passing_tds",
    "PassingInt": "interceptions",
    "RushingYDS": "rushing_yards",
    "RushingTD": "rushing_tds",
    "ReceivingRec": "receptions",
    "ReceivingYDS": "receiving_yards",
    "ReceivingTD": "receiving_tds",
    "Fum": "fumbles_lost",  # × _FUM_LOST_RATIO at ingestion
}
NFLCOM_COLUMN_MAP: dict[str, dict[str, str]] = {
    pos: _OFFENSE_COLUMN_MAP if pos != "K" else {} for pos in NFLCOM_POSITIONS
}


def _projection_url(year: int, week: int, position: str) -> str:
    return f"{NFLCOM_BASE}/{year}/{week}/projected/{position}_projected.csv"


def _read_one_projection(
    year: int,
    week: int,
    position: str,
    *,
    reader=pd.read_csv,
    backoff_s: float = 0.5,
) -> pd.DataFrame | None:
    """Read a weekly projection CSV, preserving raw columns for the upstream schema check."""
    try:
        frame = read_projection_url(
            reader,
            _projection_url(year, week, position),
            f"NFL.com {position} {year} W{week}",
            backoff_s=backoff_s,
        )
    except (FileNotFoundError, pd.errors.EmptyDataError):
        print(f"  WARN NFL.com: skip {position} {year} W{week} (missing or empty CSV)")
        return None
    if frame is None or frame.empty:
        return None
    return frame.assign(season=year, week=week, position=position)


def _numeric_col(df: pd.DataFrame, col: str) -> pd.Series:
    """Coerce ``df[col]`` to numeric, returning an all-NaN Series if absent.

    ``pd.to_numeric(df.get(col))`` returns a *scalar* ``np.nan`` when ``col`` is
    missing (``df.get`` yields ``None``), and any chained ``.fillna()`` then
    raises ``AttributeError`` on the scalar. Guard the existence check so a
    missing upstream column degrades to an all-NaN column of the right length
    instead of crashing the whole fetch.
    """
    if col not in df.columns:
        return pd.Series(np.nan, index=df.index, dtype="float64")
    return pd.to_numeric(df[col], errors="coerce")


def _normalize_one_position(df: pd.DataFrame, position: str) -> pd.DataFrame:
    """Apply per-position column mapping + universal columns.

    Output schema (all positions): season, week, position, nflcom_player_id,
    player_name, team, opponent, nflcom_projected_pts, nflcom_projected_rank,
    plus scoring columns from ``_OFFENSE_COLUMN_MAP`` (0 for absent source stats).
    """
    out = pd.DataFrame(
        {
            "season": df["season"].astype(int),
            "week": df["week"].astype(int),
            "position": df["position"],
            "nflcom_player_id": df["PlayerId"].astype(str),
            "player_name": df["PlayerName"].astype(str),
            # Don't .astype(str) before normalizing — that would coerce NaN to
            # the literal string "nan" (which then survives team-canonicalization
            # as "NAN"). Pass the original series and let normalize_team_code
            # detect float NaN via pd.isna and emit "" instead.
            "team": df["Team"].map(normalize_team_code),
            "opponent": df["PlayerOpponent"].map(normalize_team_code),
            "nflcom_projected_pts": _numeric_col(df, "PlayerWeekProjectedPts").fillna(0.0),
            "nflcom_projected_rank": _numeric_col(df, "ProjectedRank"),
        }
    )
    column_map = NFLCOM_COLUMN_MAP[position]
    for src_col, target_col in column_map.items():
        vals = _numeric_col(df, src_col).fillna(0.0)
        if target_col == "fumbles_lost":
            vals = vals * _FUM_LOST_RATIO
        out[target_col] = vals.astype(float)
    # K has no normalized offense stats, but keeps the same frame schema.
    for col in _OFFENSE_COLUMN_MAP.values():
        if col not in out.columns:
            out[col] = 0.0
    return out


def load_nflcom_projections(
    seasons: list[int],
    weeks: tuple[int, ...] | list[int] | None = None,
    cache_dir: str = CACHE_DIR,
    force_refresh: bool = False,
    *,
    reader=pd.read_csv,
) -> pd.DataFrame:
    """Fetch + cache projected CSVs for one or more seasons.

    Cache: ``{cache_dir}/nflcom_projections_{_CACHE_VERSION}_{seasons_sig}_{weeks_sig}.parquet``
    (a contiguous season range renders as ``{min}_{max}`` — byte-identical to the
    legacy key — while a sparse list adds a disambiguating hash so it can't
    collide with the contiguous superset's cache). Subsequent calls with the
    same season range and ``force_refresh=False`` skip the network entirely.

    Network behaviour mirrors ``src/data/loader.py``: ``pd.read_parquet/csv(url)``
    with no ``requests`` dependency. Per-(year, week, position) HTTP errors are
    logged + skipped rather than fatal.
    """
    if not seasons:
        raise ValueError("seasons must be a non-empty list of ints")
    weeks_to_try = tuple(weeks) if weeks is not None else NFLCOM_DEFAULT_WEEKS
    # Include a weeks signature in the cache key. Without it, a first call with
    # the default 1-18 range and a later call with a narrower (or different)
    # week range collide on the same file, so the later call silently returns
    # the earlier frame's week coverage. The full week range is canonicalized
    # (de-duped + ordered) so equivalent-but-unsorted inputs hash to one key.
    weeks_sig = "w" + cache_signature(weeks_to_try, separator="-")
    # Signature the seasons dimension too (contiguous -> byte-identical {min}_{max},
    # sparse -> disambiguated hash) so a sparse list like [2015, 2025] can't collide
    # on the contiguous superset's cache file and silently return partial coverage
    # (the #488 defect class, fixed here to mirror loader.py/external_sources.py).
    seasons_sig = cache_signature(seasons)
    cache_path = (
        f"{cache_dir}/nflcom_projections_{_CACHE_VERSION}_{seasons_sig}_{weeks_sig}.parquet"
    )
    if not force_refresh:
        cached = read_projection_cache(cache_path, _FETCH_COMPLETE_ATTR)
        if cached is not None:
            return cached

    def read_page(year, week, position):
        raw = _read_one_projection(year, week, position, reader=reader)
        return None if raw is None else _normalize_one_position(raw, position)

    return load_projection_pages(
        "NFL.com",
        product(seasons, weeks_to_try, NFLCOM_POSITIONS),
        read_page,
        cache_path,
        _FETCH_COMPLETE_ATTR,
        workers=_MAX_FETCH_WORKERS,
    )


def load_nflcom_with_gsis_id(
    seasons: list[int],
    cache_dir: str = CACHE_DIR,
    force_refresh: bool = False,
    *,
    weeks: tuple[int, ...] | list[int] | None = None,
    rosters: pd.DataFrame | None = None,
    min_match_rate: float = 0.90,
    reader=pd.read_csv,
) -> pd.DataFrame:
    """Augment ``load_nflcom_projections`` with internal ``player_id`` (gsis_id).

    Join strategy (in order):
      1. (norm_name, season, team, position) — exact match
      2. (norm_name, season, position)       — fallback when team disagrees
         (mid-season trades, NFL.com bye-week roster snapshots, etc.)

    Diagnostics:
      - Match rate logged per (year, position).
      - Top-5 unmatched names logged for inspection.
      - Raises ``RuntimeError`` if the global match rate < ``min_match_rate``.

    Cache: ``{cache_dir}/nflcom_projections_joined_{_CACHE_VERSION}_{seasons_sig}_{rate_sig}.parquet``
    (a contiguous season range renders as ``{min}_{max}``; a sparse list adds a
    disambiguating hash — see ``cache_signature``).
    """
    if not seasons:
        raise ValueError("seasons must be a non-empty list of ints")
    # Thresholds sharing a rounded filename must still pass the exact check below.
    rate_sig = f"mr{int(round(min_match_rate * 100))}"
    # Signature the seasons dimension (contiguous -> byte-identical {min}_{max},
    # sparse -> disambiguated hash) so a sparse season list can't collide on the
    # contiguous superset's cache file (the #488 defect class).
    seasons_sig = cache_signature(seasons)
    # `weeks` joined the cache key later (upcoming-week fetches ask for a
    # single week): default-None keeps the historical filename so warm
    # full-range caches stay valid; an explicit week range gets its own file
    # (same collision rationale as load_nflcom_projections' weeks_sig).
    weeks_part = "_ww" + cache_signature(weeks, separator="-") if weeks is not None else ""
    cache_path = (
        f"{cache_dir}/nflcom_projections_joined_{_CACHE_VERSION}"
        f"_{seasons_sig}_{rate_sig}{weeks_part}.parquet"
    )
    # ``rosters`` is the one input not captured by the cache key (seasons +
    # version + match-rate). A caller-supplied override must bypass the cache
    # read or write so it cannot replace a default-rosters cache; with the
    # default (``rosters is None``) the rosters are derived from ``seasons``, so
    # the key is complete and the cache hit is correct. (#439)
    default_rosters = rosters is None
    if not force_refresh and default_rosters:
        cached = read_projection_cache(cache_path, _FETCH_COMPLETE_ATTR)
        if cached is not None and "player_id" in cached and len(cached):
            valid = valid_player_ids(cached["player_id"])
            if valid.mean() >= min_match_rate:
                return cached

    proj = load_nflcom_projections(
        seasons, weeks=weeks, cache_dir=cache_dir, force_refresh=force_refresh, reader=reader
    )
    fetch_complete = proj.attrs.get(_FETCH_COMPLETE_ATTR) is True

    if rosters is None:
        rosters = nfl_source.rosters(list(seasons))
    primary = join_projection_rosters(
        proj, rosters, source="NFL.com", min_match_rate=min_match_rate
    )
    primary.attrs[_FETCH_COMPLETE_ATTR] = fetch_complete
    if fetch_complete and default_rosters:
        atomic_write_parquet(primary, cache_path)
    return primary
