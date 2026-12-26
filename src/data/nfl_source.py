"""Convert nflreadpy Polars frames to the pipeline's pandas schema.

Keep loader names and arguments stable: snapshot capture and replay use
them to identify each request. Team-week stats, transactions, QBR and the verified 2012
snap-count supplement read nflverse parquet releases directly.
"""

from __future__ import annotations

import hashlib
import io
import tempfile
import threading
import time
from contextlib import contextmanager
from contextvars import ContextVar
from pathlib import Path

import nflreadpy as _nflreadpy
import pandas as pd
import polars as pl
import requests

from src.data.providers.snapshot import snapshot_source

# Modern stats_player → legacy weekly column names. Matches the rename the loader's
# pre-migration 2025+ branch applied before this shim unified the weekly path.
_WEEKLY_RENAME = {
    "team": "recent_team",
    "passing_interceptions": "interceptions",
    "sacks_suffered": "sacks",
    "sack_yards_lost": "sack_yards",
}

# PBP column projections (replace nfl_data_py's removed ``columns=``/``downcast=``).
# ``load_pbp`` returns ~370 columns; selecting only these before converting to pandas
# keeps memory bounded. Missing columns are tolerated in ``pbp_data`` so a single
# season's schema break degrades that season instead of erroring the whole load —
# matching the per-year try/except the PBP consumers already wrap the call in.
PBP_REDZONE_COLS: tuple[str, ...] = (
    "season",
    "season_type",
    "week",
    "posteam",
    "rusher_player_id",
    "receiver_player_id",
    "pass_attempt",
    "play_type",
    "yardline_100",
    # Two-point-conversion plays sit at yardline_100==2 (inside the 20) and carry
    # a rusher/receiver id + pass_attempt/play_type=="run", so without this column
    # they inflate red-zone carries/targets even though 2pt conversions are scored
    # separately from the rushing/receiving TDs these features predict (#369 F28).
    "two_point_attempt",
)
PBP_KICKER_COLS: tuple[str, ...] = (
    "season",
    "season_type",
    "week",
    "posteam",
    "kicker_player_id",
    "kicker_player_name",
    "field_goal_attempt",
    "field_goal_result",
    "extra_point_attempt",
    "extra_point_result",
    "kick_distance",
    "fg_prob",
    "qtr",
    "score_differential",
    "play_id",
    "wind",
    "temp",
    "roof",
    "surface",
)


def _to_pandas(df: pl.DataFrame | pl.LazyFrame) -> pd.DataFrame:
    """Convert a Polars frame to numpy-backed pandas.

    Numpy-backed (the default ``to_pandas()``) rather than pyarrow-extension arrays:
    it preserves classic ``NaN`` semantics so the downstream
    ``.astype``/``.fillna``/``.map``/``.merge`` code behaves exactly as it did with
    nfl_data_py's pandas frames.
    """
    if isinstance(df, pl.LazyFrame):  # defensive: 0.1.5 is eager; future-proofing
        df = df.collect()
    return df.to_pandas()


def _native_int_seasons(seasons: list[int]) -> list[int]:
    """nflreadpy rejects NumPy integer seasons derived from pandas series."""
    return [int(s) for s in seasons]


@snapshot_source
def weekly_data(seasons: list[int]) -> pd.DataFrame:
    df = _to_pandas(
        _nflreadpy.load_player_stats(_native_int_seasons(seasons), summary_level="week")
    )
    return df.rename(columns=_WEEKLY_RENAME)


def _roster_frame(raw: pl.DataFrame) -> pd.DataFrame:
    df = _to_pandas(raw)
    if "player_id" not in df.columns and "gsis_id" in df.columns:
        df["player_id"] = df["gsis_id"]
    return df


@snapshot_source
def rosters(seasons: list[int]) -> pd.DataFrame:
    return _roster_frame(_nflreadpy.load_rosters(_native_int_seasons(seasons)))


@snapshot_source
def rosters_weekly(seasons: list[int]) -> pd.DataFrame:
    """Weekly roster status for vacancy features. Seasonal rosters also carry
    week/status columns but do not cover every rostered week (#1106).
    """
    return _roster_frame(_nflreadpy.load_rosters_weekly(_native_int_seasons(seasons)))


def _load_shared_file(label: str, loader, *args) -> pd.DataFrame:
    """Retry temporary failures of shared nflverse files, including brief 404s.

    All years use one schedule and one ID bridge. A 404 during replacement
    differs from a missing season-specific PBP release. Snapshot replay
    bypasses this downloader entirely.
    """
    for delay in (2, 5):
        try:
            return _to_pandas(loader(*args))
        except (ConnectionError, TimeoutError) as exc:
            response = getattr(exc.__cause__, "response", None)
            status = getattr(response, "status_code", None)
            if status is not None and status < 500 and status not in {404, 408, 429}:
                raise
            retry_after = getattr(response, "headers", {}).get("Retry-After")
            if retry_after:
                # Respect a provider delay without stalling a game-day refresh.
                if not retry_after.isdecimal() or int(retry_after) > 30:
                    raise
                delay = max(delay, int(retry_after))
            print(f"[{label}] download failed (HTTP {status}), retrying in {delay}s")
            _sleep(delay)
    return _to_pandas(loader(*args))


@snapshot_source
def schedules(seasons: list[int]) -> pd.DataFrame:
    return _load_shared_file("schedules", _nflreadpy.load_schedules, _native_int_seasons(seasons))


# nflreadpy 0.1.5's snap_counts_2012 release is empty. The alternate feed
# also changes later seasons, so admit only the audited 2012 file (#1567).
# Before changing this pin, reconcile all 23,832 native GSIS player-weeks
# with the bridge, 267 scheduled games (teams/weeks), and participation.
_SNAPS_2012_URL = (
    "https://github.com/nflverse/nflverse-data/releases/download/snap_counts/"
    "snap_counts_new_2012.parquet"
)
_SNAPS_2012_SHA256 = "9e65092e6cbe6f93b6539b41c5dae8d130ca5ff467610143f5ae71530d91a553"


class _UnverifiedSnapSource(ValueError):
    """The optional 2012 supplement needs a new reconciliation."""


@snapshot_source
def _snap_counts_2012(expected_sha256: str) -> pd.DataFrame:
    """Capture the verified response separately, including its native IDs."""
    response = requests.get(_SNAPS_2012_URL, timeout=30)
    response.raise_for_status()
    if hashlib.sha256(response.content).hexdigest() != expected_sha256:
        raise _UnverifiedSnapSource("2012 snap counts changed since reconciliation")
    return pd.read_parquet(io.BytesIO(response.content))


@snapshot_source
def snap_counts(seasons: list[int]) -> pd.DataFrame:
    """Preserve historical captures and supplement only a fresh, missing 2012."""
    seasons = _native_int_seasons(seasons)
    legacy = _to_pandas(_nflreadpy.load_snap_counts(seasons))
    if 2012 not in seasons or legacy["season"].eq(2012).any():
        return legacy
    try:
        context = _snap_counts_2012(_SNAPS_2012_SHA256)
        if not set(legacy.columns).issubset(context):
            raise _UnverifiedSnapSource("incompatible snap-count schemas")
    except (requests.RequestException, _UnverifiedSnapSource) as exc:
        # Keep the explicit missing-year contract. Release integrity and
        # snapshot replay errors must still reach the caller.
        print(f"WARNING: 2012 snap coverage remains unknown ({exc})")
        return legacy
    context = context[legacy.columns].astype(legacy.dtypes)
    return pd.concat([context, legacy], ignore_index=True)


@snapshot_source
def injuries(seasons: list[int]) -> pd.DataFrame:
    return _to_pandas(_nflreadpy.load_injuries(_native_int_seasons(seasons)))


@snapshot_source
def depth_charts(seasons: list[int]) -> pd.DataFrame:
    return _to_pandas(_nflreadpy.load_depth_charts(_native_int_seasons(seasons)))


@snapshot_source
def player_ids() -> pd.DataFrame:
    return _load_shared_file("player_ids", _nflreadpy.load_ff_playerids)


@snapshot_source
def player_metadata() -> pd.DataFrame:
    """NFL identity and documented name variants, independent of fantasy IDs."""
    return _to_pandas(_nflreadpy.load_players())


@snapshot_source
def teams() -> pd.DataFrame:
    # nflreadpy 0.2 defaults to current teams, dropping historical abbreviations.
    return _to_pandas(_nflreadpy.load_teams(current=False))


@snapshot_source
def transactions_release(season: int) -> pd.DataFrame:
    """One league year of NFL moves. nflreadpy 0.2 only exposes the separate trades feed."""
    url = (
        "https://github.com/nflverse/nflverse-data/releases/download/"
        f"transactions/transactions_{season}.parquet"
    )
    # Retry transient failures inside the snapshot boundary. A missing
    # release or malformed parquet must fail the build without a partial year.
    for attempt in range(3):
        try:
            response = requests.get(url, timeout=30)
            response.raise_for_status()
            break
        except (requests.Timeout, requests.ConnectionError, requests.HTTPError) as exc:
            status = exc.response.status_code if exc.response is not None else None
            if attempt == 2 or (status is not None and status < 500 and status != 429):
                raise
            _sleep(2**attempt)
    return pd.read_parquet(io.BytesIO(response.content))


@snapshot_source
def team_week_stats_release(season: int) -> pd.DataFrame:
    """One season of team-week stats from the nflverse ``stats_team`` release.

    DST's ``build_data`` depends on the full team-week
    defensive/ST schema (``def_tds``/``def_safeties``/``def_fumbles_forced``/
    ``fg_blocked``/``pat_blocked``/...) the player-stats loaders don't expose. It
    lives here so every nflverse fetch stays centralized and monkeypatchable in
    tests (the loader read this URL inline before). (#397)
    """
    url = (
        "https://github.com/nflverse/nflverse-data/releases/download/"
        f"stats_team/stats_team_week_{season}.parquet"
    )
    return pd.read_parquet(url)


# nflreadpy keeps one module-level ``requests.Session`` with no retries. Seven
# refresh-splits runs since 2026-09-23 (three before #1631 raised the read timeout
# from 30 s to 120 s, four after) died on the first play-by-play request of the
# D/ST pass, always season 2012 or 2013, with ``Read timed out (read timeout=N)``:
# urllib3 waited that long for response headers, on the session's first request
# after roughly nine idle minutes. That is a dead pooled connection, not a slow
# download, so a longer timeout changed nothing; urllib3 discards the failed
# connection, so one more attempt on a fresh socket is the fix. nflreadpy wraps
# every ``requests`` failure, a hang and a 404 alike, in the builtin
# ``ConnectionError``; a 4xx response on the cause chain is raised at once.
_PBP_MAX_RETRIES = 2
_PBP_RETRY_BACKOFF_S = 5.0
_sleep = time.sleep  # tests patch this name, never the process-wide ``time.sleep``


def _retryable_download_error(error: BaseException) -> bool:
    """True for a hang, reset or 5xx; False for a 4xx such as a missing season file."""
    status = getattr(getattr(error.__cause__, "response", None), "status_code", None)
    return status is None or int(status) >= 500


def _load_pbp_with_retry(seasons: list[int]) -> pl.DataFrame:
    """Load PBP seasons, retrying a hung or reset download on a fresh connection."""
    for retry in range(1, _PBP_MAX_RETRIES + 1):
        try:
            return _nflreadpy.load_pbp(seasons)
        except ConnectionError as e:
            if not _retryable_download_error(e):
                raise
            print(
                f"WARNING: nflverse PBP download for {seasons} failed ({e}); "
                f"retry {retry} of {_PBP_MAX_RETRIES} in {_PBP_RETRY_BACKOFF_S:.0f}s"
            )
            _sleep(_PBP_RETRY_BACKOFF_S)
    return _nflreadpy.load_pbp(seasons)


_refresh_pbp = ContextVar("refresh_pbp", default=None)


@contextmanager
def reuse_refresh_pbp(seasons: list[int]):
    """Share one season download across the refresh's three PBP projections.

    Raw and D/ST loader threads inherit this scope through copy_context(). Only
    the union of the fields needed by these consumers lives on scratch disk,
    with at most one parquet per configured season. Each actual provider request
    still passes through snapshot_source, including replay and missing-data checks.
    """
    from src.data.dst_scoring import PBP_COLUMNS

    columns = frozenset((*PBP_REDZONE_COLS, *PBP_KICKER_COLS, *PBP_COLUMNS))
    locks = {year: threading.Lock() for year in seasons}
    with tempfile.TemporaryDirectory(prefix="ff-refresh-pbp-") as scratch:

        def load(years, cols):
            if len(years) != 1 or years[0] not in locks or not columns.issuperset(cols):
                return _load_pbp_with_retry(years)
            year = years[0]
            path = Path(scratch) / f"{year}.parquet"
            with locks[year]:
                if path.exists():
                    return pl.read_parquet(path)
                source = _load_pbp_with_retry(years)
                frame = source.select([name for name in source.columns if name in columns])
                staging = path.with_suffix(".tmp")
                frame.write_parquet(staging)
                staging.replace(path)
                return frame

        token = _refresh_pbp.set(load)
        try:
            yield
        finally:
            _refresh_pbp.reset(token)


@snapshot_source
def pbp_data(seasons: list[int], cols: tuple[str, ...]) -> pd.DataFrame:
    years = _native_int_seasons(seasons)
    load = _refresh_pbp.get()
    df = _load_pbp_with_retry(years) if load is None else load(years, cols)
    available = [c for c in cols if c in df.columns]
    return _to_pandas(df.select(available))


@snapshot_source
def ff_opportunity(seasons: list[int]) -> pd.DataFrame:
    """ff_opportunity expected-points per player-game (ffverse ``ep_weekly``
    model). gsis-keyed (``player_id``); ``*_exp`` columns are the modeled
    expected stats the opportunity features read."""
    return _to_pandas(_nflreadpy.load_ff_opportunity(_native_int_seasons(seasons)))


@snapshot_source
def contracts() -> pd.DataFrame:
    """Historical player contracts (OTC via nflverse). One row per contract,
    all seasons (no season filter at the source); carries ``gsis_id`` +
    ``year_signed`` / ``apy_cap_pct`` / ``guaranteed`` / ``years``."""
    return _to_pandas(_nflreadpy.load_contracts())


# Keep the validated weekly release path when upgrading nflreadpy.
# espnscrapeR-data/master/data/qbr-nfl-weekly.csv stopped updating in 2023.
_QBR_WEEKLY_URL = (
    "https://github.com/nflverse/nflverse-data/releases/download/espn_data/qbr_week_level.parquet"
)


def _validated_qbr_games(qbr: pd.DataFrame, schedule: pd.DataFrame) -> pd.DataFrame:
    """Keep regular-season QBR tied to a completed game in the stated season.

    The maintained feed has published an entire prior season under the new
    season label (2026 repeated all 540 2025 rows). Validate ESPN game identity
    AND season/week; a recent file timestamp cannot detect that corruption.
    """
    required = {"season", "game_id", "game_week", "season_type"}
    sched_required = {"season", "week", "espn", "game_type", "home_score", "away_score", "gameday"}
    if not required.issubset(qbr) or not sched_required.issubset(schedule):
        raise ValueError(
            "QBR game validation requires season/week/game IDs and completed schedules"
        )
    regular = qbr["season_type"].astype(str).str.lower().isin(["regular", "reg"])
    q = qbr.loc[regular].copy()
    played = schedule.loc[
        schedule["game_type"].eq("REG")
        & schedule["home_score"].notna()
        & schedule["away_score"].notna()
        & pd.to_datetime(schedule["gameday"], errors="coerce", utc=True).le(pd.Timestamp.now("UTC"))
    ].copy()
    qkeys = pd.MultiIndex.from_arrays(
        [pd.to_numeric(q[c], errors="coerce") for c in ("season", "game_week", "game_id")]
    )
    skeys = pd.MultiIndex.from_arrays(
        [pd.to_numeric(played[c], errors="coerce") for c in ("season", "week", "espn")]
    ).dropna()
    valid = qkeys.isin(skeys)
    if not valid.all():
        print(f"WARNING: rejected {int((~valid).sum())} QBR rows without a matching completed game")
    return q.loc[valid].copy()


@snapshot_source
def qbr_weekly(seasons: list[int]) -> pd.DataFrame:
    """Maintained weekly QBR, validated against completed regular-season games."""
    seasons = _native_int_seasons(seasons)
    df = pd.read_parquet(_QBR_WEEKLY_URL)
    if seasons:
        df = df[df["season"].isin(seasons)]
    if df.empty:
        return df
    return _validated_qbr_games(df, schedules(seasons or df["season"].unique().tolist()))
