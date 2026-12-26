"""Historical NFL roster moves, kept at event granularity outside weekly model rows."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from contextvars import copy_context
from datetime import date
from pathlib import Path

import pandas as pd

from src import config
from src.data import nfl_source
from src.data.cache_io import atomic_write_parquet
from src.data.providers.snapshot import provider_replay_mode
from src.data.release import assert_source_fetch_allowed
from src.training.context import raw_data_dir

_EVENT_FIELDS = ("transaction_type", "transaction_code", "esb_id")
_REQUIRED = {
    "season",
    "date",
    *_EVENT_FIELDS,
    "description",
    "gsis_id",
    "full_name",
    "from_team",
    "to_team",
}


def _validated(frame: pd.DataFrame, season: int) -> pd.DataFrame:
    missing = _REQUIRED.difference(frame.columns)
    if missing:
        raise ValueError(f"Transactions for {season} missing columns: {sorted(missing)}")
    if frame.empty or not frame["season"].isin([season]).all():
        raise ValueError(f"Empty or mislabeled transactions for league year {season}")
    # League years run into the following calendar year. Some events have
    # neither team and some players have only the NFL's ESB identifier.
    # Pin resolution across the provider's date32 and the cached timestamp.
    dates = pd.to_datetime(frame["date"], format="%Y-%m-%d", errors="coerce")
    if (
        not dates.dt.year.isin([season, season + 1]).all()
        or frame[list(_EVENT_FIELDS)].isna().any().any()
    ):
        raise ValueError(f"Invalid transaction date, type, code or ESB ID for {season}")
    return frame.assign(date=dates.dt.as_unit("us"))


def _load_year(directory: Path, season: int) -> pd.DataFrame:
    path = directory / f"transactions_{season}.parquet"
    if path.is_file():
        try:
            return _validated(pd.read_parquet(path), season)
        except (OSError, ValueError):
            # Only a mutable cache may replace a stale or malformed season.
            pass
    assert_source_fetch_allowed(path)
    frame = _validated(nfl_source.transactions_release(season), season)
    # Dataset-only replay may supply a captured response without a derived
    # cache. Neither replay path should write back into the selected dataset.
    if provider_replay_mode() is None:
        atomic_write_parquet(frame, str(path), index=False)
    return frame


def load_transactions(
    seasons: list[int] | None = None,
    cache_dir: str | Path | None = None,
    *,
    before: date | None = None,
) -> pd.DataFrame:
    """Return all moves for the requested league years, optionally before a calendar day.

    The source has no publication times. Exclude the entire cutoff day and
    keep distinct same-day events without inferring their order. Missing
    reserve activations make this unsuitable for reconstructing a roster.
    """
    years = sorted({int(year) for year in (config.SEASONS if seasons is None else seasons)})
    if not years:
        raise ValueError("Transactions require at least one league year")
    directory = Path(raw_data_dir(config.CACHE_DIR) if cache_dir is None else cache_dir)
    with ThreadPoolExecutor(max_workers=min(3, len(years))) as pool:
        futures = [pool.submit(copy_context().run, _load_year, directory, year) for year in years]
        events = pd.concat((future.result() for future in futures), ignore_index=True)
    if before is not None:
        cutoff = pd.Timestamp(before.year, before.month, before.day)
        events = events.loc[events["date"] < cutoff]
    return events
