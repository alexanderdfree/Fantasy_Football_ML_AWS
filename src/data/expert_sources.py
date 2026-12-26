"""Serving-safe expert projection helpers.

NFL.com and FFToday use the same weekly archive fetch and name-to-roster
join. Sleeper provides its own player IDs and returns all positions in one
request. Its projections come from RotoWire. Historical kickoff-snapshot
provenance is unverified.
"""

from __future__ import annotations

import json
import os
import time
import urllib.error
import urllib.request
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from itertools import product

import numpy as np
import pandas as pd

from src.config import CACHE_DIR, SCORING_HALF_PPR, SCORING_PPR, SCORING_STANDARD
from src.data import nfl_source
from src.data.cache_io import atomic_write_parquet
from src.data.identity import normalize_player_name, normalize_team_code, valid_player_ids
from src.data.release import assert_source_fetch_allowed
from src.shared.aggregate_targets import POSITION_TARGET_MAP
from src.shared.comparison_scoring import score_forecast_components
from src.shared.expert_eligibility import filter_eligible_forecasts

_EXPERT_KEY_COLS = ["player_id", "season", "week"]
EXPERT_SCORING_VERSION = 2


def project_expert_comparison(
    raw: pd.DataFrame, pos: str, scoring_format: str = "ppr", *, source: str | None = None
) -> pd.DataFrame:
    """Score normalized forecasts on exactly the components used by comparison truth.

    Full display forecasts may include other offensive stats. Missing required
    comparison components remain unavailable rather than falling back to totals,
    and an all-zero roster placeholder row is a missing forecast, not a zero.
    """
    columns = [*_EXPERT_KEY_COLS, "expert_pred_total"]
    if raw is None or raw.empty or not {*_EXPERT_KEY_COLS, "position"}.issubset(raw.columns):
        return pd.DataFrame(columns=columns)
    frame = raw.loc[raw["position"].eq(pos) & raw["player_id"].notna()]
    if source is not None:
        frame = filter_eligible_forecasts(frame, source, pos)
    out = frame[_EXPERT_KEY_COLS].copy()
    out["expert_pred_total"] = score_forecast_components(frame, pos, scoring_format).to_numpy()
    return out


def score_offensive_projections(frame: pd.DataFrame, scoring_format: str) -> np.ndarray:
    """Score every supplied offensive stat, independently of a model's heads.

    Expert feeds use normalized raw stat names and total ``fumbles_lost``.
    Missing/sparse stats are zero; reception weight follows the selected format.
    """
    scoring = {"ppr": SCORING_PPR, "half_ppr": SCORING_HALF_PPR, "standard": SCORING_STANDARD}[
        scoring_format
    ]
    stats = frame.reindex(columns=list(scoring), fill_value=0.0)
    stats = stats.apply(pd.to_numeric, errors="coerce").fillna(0.0)
    return stats.mul(pd.Series(scoring)).sum(axis=1).to_numpy()


def project_nflcom_to_fantasy(
    nflcom_df: pd.DataFrame, pos: str, scoring_format: str = "ppr"
) -> pd.DataFrame:
    """Score NFL.com projected raw stats on this app's fantasy-point scale."""
    value_col = "nflcom_pred_total"
    if nflcom_df is None or nflcom_df.empty or "position" not in nflcom_df.columns:
        return pd.DataFrame(columns=[*_EXPERT_KEY_COLS, value_col])

    pos_df = nflcom_df[(nflcom_df["position"] == pos) & nflcom_df["player_id"].notna()].copy()
    pos_df = filter_eligible_forecasts(pos_df, "nflcom", pos)
    if pos_df.empty:
        return pd.DataFrame(columns=[*_EXPERT_KEY_COLS, value_col])

    out = pos_df[_EXPERT_KEY_COLS].copy()
    if pos == "K":
        out[value_col] = pd.to_numeric(
            pos_df.get("nflcom_projected_pts", np.nan), errors="coerce"
        ).to_numpy()
        return out

    if pos not in POSITION_TARGET_MAP:
        return pd.DataFrame(columns=[*_EXPERT_KEY_COLS, value_col])
    out[value_col] = score_offensive_projections(pos_df, scoring_format)
    return out


class ProjectionFetchUnavailable(RuntimeError):
    """Missing coverage after a transient outage must never become a cache hit."""


class NoProjectionRows(RuntimeError):
    """A projection request yielded no usable rows across all requested pages."""


def read_projection_url(reader, url: str, label: str, *, backoff_s: float = 0.5):
    """An absent week is expected. Retry a transient transport error once."""
    for attempt in range(2):
        try:
            return reader(url)
        except (urllib.error.URLError, TimeoutError) as exc:
            if getattr(exc, "code", None) == 404:
                print(f"  WARN {label}: skipping missing week (404)")
                return None
            if attempt:
                print(f"  WARN {label}: {exc} after retry, not caching partial coverage")
                raise ProjectionFetchUnavailable(f"{label}: {exc}") from exc
            print(f"  WARN {label}: transient {type(exc).__name__}, retrying in {backoff_s}s")
            time.sleep(backoff_s)


def read_projection_cache(path: str, complete_attr: str) -> pd.DataFrame | None:
    if os.path.exists(path):
        frame = pd.read_parquet(path)
        if frame.attrs.get(complete_attr) is True:
            return frame
    return None


def _combine_projections(parts, complete_attr, complete):
    frame = pd.concat(parts, ignore_index=True)
    frame = frame.sort_values(["season", "week", "position", "player_name"], ignore_index=True)
    frame.attrs[complete_attr] = complete
    return frame


def _finish_projections(source, parts, path, complete_attr, complete):
    if not parts:
        raise NoProjectionRows(
            f"No {source} projection rows fetched for {path}, check network access."
        )
    frame = _combine_projections(parts, complete_attr, complete)
    if complete:
        atomic_write_parquet(frame, path)
    return frame


def load_projection_pages(source, tasks, read_page, path, complete_attr, *, workers):
    """Collect one normalized frame per week and position, caching complete pulls only."""
    parts = []
    complete = True
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(read_page, *task) for task in tasks]
        # Keep the first page's column order and any tied rows deterministic.
        for future in futures:
            try:
                page = future.result()
            except ProjectionFetchUnavailable:
                complete = False
                continue
            if page is not None and not page.empty:
                parts.append(page)
    return _finish_projections(source, parts, path, complete_attr, complete)


def _build_roster_lookup(rosters: pd.DataFrame) -> pd.DataFrame:
    """Normalize seasonal rosters to one player per name, season, team and position."""

    def required(*names):
        for name in names:
            if name in rosters:
                return rosters[name]
        raise ValueError(f"rosters frame must have one of: {', '.join(names)}")

    lookup = pd.DataFrame(
        {
            "norm_name": required("player_name", "full_name", "player_display_name").map(
                normalize_player_name
            ),
            "season": required("season").astype(int),
            "team": required("team_abbr", "team", "recent_team").map(normalize_team_code),
            "position": required("position").astype(str),
            "player_id": required("player_id").astype(str),
        }
    )
    lookup = lookup[lookup["norm_name"].ne("") & valid_player_ids(lookup["player_id"])]
    return lookup.drop_duplicates(["norm_name", "season", "team", "position"], ignore_index=True)


def join_projection_rosters(projections, rosters, *, source: str, min_match_rate: float):
    """Match by team first, allowing a trade only for unambiguous player identities."""
    lookup = _build_roster_lookup(rosters)
    keys = ["norm_name", "season", "position"]
    named = projections.assign(norm_name=projections["player_name"].map(normalize_player_name))
    joined = named.merge(lookup, on=[*keys, "team"], how="left", validate="many_to_one")
    if joined["player_id"].isna().any():
        # One player can appear on multiple teams. Reject names with multiple
        # distinct IDs, and use a left join to preserve each projection row.
        unique = lookup.drop(columns="team").drop_duplicates().drop_duplicates(keys, keep=False)
        joined = joined.merge(
            unique.rename(columns={"player_id": "_fallback"}),
            on=keys,
            how="left",
            validate="many_to_one",
        )
        joined["player_id"] = joined["player_id"].fillna(joined.pop("_fallback"))

    matched = joined["player_id"].notna()
    rate = matched.mean() if len(joined) else 0.0
    print(f"\n{source} gsis_id join: {matched.sum()}/{len(joined)} = {rate:.1%} matched")
    for (year, pos), group in matched.groupby([joined["season"], joined["position"]]):
        print(f"  {year} {pos}: {group.sum()}/{len(group)}")
    counts = (
        joined.loc[~matched]
        .groupby(["player_name", "position", "team"], dropna=False)
        .size()
        .sort_values(ascending=False)
        .head(5)
    )
    diagnostic = "\n".join(
        f"  - {name} ({pos}, {team}) × {n}" for (name, pos, team), n in counts.items()
    )
    if diagnostic:
        print("Top-5 unmatched names:", diagnostic, sep="\n")
    if rate < min_match_rate:
        raise RuntimeError(
            f"{source} gsis_id match rate {rate:.1%} < min_match_rate "
            f"{min_match_rate:.1%}. Top-5 unmatched:\n{diagnostic}"
        )
    return joined.drop(columns="norm_name")


SLEEPER_BASE = "https://api.sleeper.app/projections/nfl"
SLEEPER_OFFENSE_POSITIONS: tuple[str, ...] = ("QB", "RB", "WR", "TE")
_SLEEPER_DEF_CODE = "DEF"
SLEEPER_FETCH_POSITIONS: tuple[str, ...] = (*SLEEPER_OFFENSE_POSITIONS, _SLEEPER_DEF_CODE)
SLEEPER_DEFAULT_WEEKS = tuple(range(1, 19))
_CACHE_VERSION = "v2"
_FETCH_COMPLETE_ATTR = "sleeper_fetch_complete_v1"
_MIN_SEASON = 2018
_REQUEST_TIMEOUT_S = 30

SLEEPER_STAT_MAP: dict[str, str] = {
    "pass_yd": "passing_yards",
    "pass_td": "passing_tds",
    "pass_int": "interceptions",
    "rush_yd": "rushing_yards",
    "rush_td": "rushing_tds",
    "rec": "receptions",
    "rec_yd": "receiving_yards",
    "rec_td": "receiving_tds",
    "fum_lost": "fumbles_lost",
}

SLEEPER_DST_STAT_MAP: dict[str, str] = {
    "sack": "def_sacks",
    "int": "def_ints",
    "fum_rec": "def_fumble_rec",
    "ff": "def_fumbles_forced",
    "safe": "def_safeties",
    "def_td": "def_tds",
    "blk_kick": "def_blocked_kicks",
    "st_td": "special_teams_tds",
    "pts_allow": "points_allowed",
    "yds_allow": "yards_allowed",
}

_DST_TEAM_FIXUP: dict[str, str] = {"LAR": "LA"}
_ALL_TARGET_COLUMNS: tuple[str, ...] = (
    *SLEEPER_STAT_MAP.values(),
    *SLEEPER_DST_STAT_MAP.values(),
)


def _default_sleeper_reader(url: str) -> list:
    req = urllib.request.Request(url, headers={"User-Agent": "fantasy-ml-serving"})
    with urllib.request.urlopen(req, timeout=_REQUEST_TIMEOUT_S) as resp:
        return json.load(resp)


def _projection_url(season: int, week: int, positions: Sequence[str]) -> str:
    pos_q = "".join(f"&position[]={p}" for p in positions)
    return f"{SLEEPER_BASE}/{season}/{week}?season_type=regular{pos_q}"


def _normalize_sleeper_week(records: list, season: int, week: int) -> pd.DataFrame:
    rows: list[dict] = []
    for rec in records:
        player = rec.get("player") or {}
        raw_pos = player.get("position")
        stats = rec.get("stats") or {}
        if raw_pos in SLEEPER_OFFENSE_POSITIONS:
            stat_map = SLEEPER_STAT_MAP
            row = {
                "position": raw_pos,
                "sleeper_player_id": str(rec.get("player_id")),
                "player_name": f"{player.get('first_name', '')} {player.get('last_name', '')}".strip(),
                "team": rec.get("team") or player.get("team_abbr") or player.get("team") or "",
            }
        elif raw_pos == _SLEEPER_DEF_CODE:
            stat_map = SLEEPER_DST_STAT_MAP
            team = _DST_TEAM_FIXUP.get(str(rec.get("player_id")), str(rec.get("player_id")))
            row = {"position": "DST", "sleeper_player_id": team, "player_name": team, "team": team}
        else:
            continue
        if "pts_ppr" not in stats and stat_map.keys().isdisjoint(stats):
            continue
        row["season"] = int(rec.get("season", season))
        row["week"] = int(rec.get("week", week))
        row["company"] = rec.get("company")
        row["sleeper_projected_pts"] = float(stats.get("pts_ppr") or 0.0)
        for src_field, target in stat_map.items():
            row[target] = float(stats.get(src_field) or 0.0)
        rows.append(row)

    base_cols = [
        "season",
        "week",
        "position",
        "sleeper_player_id",
        "player_name",
        "team",
        "company",
        "sleeper_projected_pts",
    ]
    if not rows:
        return pd.DataFrame(columns=[*base_cols, *_ALL_TARGET_COLUMNS])
    df = pd.DataFrame(rows)
    for col in _ALL_TARGET_COLUMNS:
        df[col] = df[col].fillna(0.0) if col in df.columns else 0.0
    return df


def _validate_sleeper_seasons(seasons: Sequence[int]) -> list[int]:
    seasons = sorted({int(s) for s in seasons})
    if not seasons:
        raise ValueError("seasons must be a non-empty sequence of ints")
    too_early = [s for s in seasons if s < _MIN_SEASON]
    if too_early:
        raise ValueError(
            f"Sleeper projections are only genuine from {_MIN_SEASON} onward; got {too_early}"
        )
    return seasons


def _weeks_signature(weeks: Sequence[int]) -> str:
    uniq = sorted({int(w) for w in weeks})
    return (
        f"w{uniq[0]}-{uniq[-1]}"
        if uniq == list(range(uniq[0], uniq[-1] + 1))
        else f"w{'_'.join(map(str, uniq))}"
    )


def load_sleeper_projections(
    seasons: Sequence[int],
    cache_dir: str = CACHE_DIR,
    force_refresh: bool = False,
    *,
    weeks: Sequence[int] | None = None,
    positions: Sequence[str] = SLEEPER_FETCH_POSITIONS,
    reader=_default_sleeper_reader,
) -> pd.DataFrame:
    """Fetch + cache Sleeper/RotoWire projections for offense and DST."""
    seasons = _validate_sleeper_seasons(seasons)
    weeks_to_try = tuple(weeks) if weeks is not None else SLEEPER_DEFAULT_WEEKS
    suffix = f"{_weeks_signature(weeks_to_try)}_{'-'.join(sorted(positions))}.parquet"

    def path_for(years):
        signature = "-".join(map(str, years))
        return f"{cache_dir}/sleeper_projections_{_CACHE_VERSION}_s{signature}_{suffix}"

    cache_path = path_for(seasons)
    if not force_refresh:
        cached = read_projection_cache(cache_path, _FETCH_COMPLETE_ATTR)
        if cached is not None:
            return cached
        # The release producer records single-season slates. Replay a complete
        # set in memory without introducing a new file into the sealed cache.
        if len(seasons) > 1:
            parts = []
            for year in seasons:
                part = read_projection_cache(path_for([year]), _FETCH_COMPLETE_ATTR)
                if part is None or part.empty or not part["season"].eq(year).fillna(False).all():
                    break
                parts.append(part)
            else:
                return _combine_projections(parts, _FETCH_COMPLETE_ATTR, True)

    assert_source_fetch_allowed(cache_path)

    def read_page(season, week):
        records = read_projection_url(
            reader, _projection_url(season, week, positions), f"Sleeper {season} W{week}"
        )
        return _normalize_sleeper_week(records, season, week) if records else None

    return load_projection_pages(
        "Sleeper",
        product(seasons, weeks_to_try),
        read_page,
        cache_path,
        _FETCH_COMPLETE_ATTR,
        workers=4,
    )


def load_sleeper_with_gsis_id(
    seasons: Sequence[int],
    cache_dir: str = CACHE_DIR,
    force_refresh: bool = False,
    *,
    weeks: Sequence[int] | None = None,
    reader=_default_sleeper_reader,
    player_ids_loader=None,
) -> pd.DataFrame:
    """Augment Sleeper/RotoWire projections with internal ``player_id``."""
    proj = load_sleeper_projections(
        seasons, cache_dir=cache_dir, force_refresh=force_refresh, weeks=weeks, reader=reader
    )
    if player_ids_loader is None:
        player_ids_loader = nfl_source.player_ids
    ids = player_ids_loader()

    bridge = ids[["sleeper_id", "gsis_id"]].dropna().drop_duplicates(subset=["sleeper_id"])
    bridge = bridge.assign(sleeper_player_id=bridge["sleeper_id"].astype("int64").astype(str))

    is_dst = proj["position"] == "DST"
    offense = (
        proj[~is_dst]
        .merge(bridge[["sleeper_player_id", "gsis_id"]], on="sleeper_player_id", how="left")
        .rename(columns={"gsis_id": "player_id"})
    )
    dst = proj[is_dst].copy()
    dst["player_id"] = dst["sleeper_player_id"]
    merged = pd.concat([offense, dst], ignore_index=True)
    merged.attrs[_FETCH_COMPLETE_ATTR] = proj.attrs.get(_FETCH_COMPLETE_ATTR) is True

    n_off = len(offense)
    n_matched = int(offense["player_id"].notna().sum())
    rate = n_matched / n_off if n_off else 0.0
    print(
        f"\nSleeper gsis_id join: {n_matched}/{n_off} = {rate:.1%} offense matched "
        f"(rotowire); DST team-keyed (n={len(dst)})"
    )
    return merged
