"""ESPN's own offensive results for its archived stock-league projections.

Only the results come from this endpoint. Pregame forecasts stay pinned to
the published board. These totals cannot serve as shared-component truth for
a comparison against another source.
"""

from __future__ import annotations

import json
import math
from collections.abc import Iterable

import pandas as pd

from src.data import espn_live, nfl_source
from src.data.espn_projections import _POS_MAP, _TEAM_MAP
from src.data.identity import valid_player_ids
from src.data.providers.snapshot import live_provider_sources
from src.shared.aggregate_targets import POSITION_TARGET_MAP

_COLUMNS = [
    "week",
    "team",
    "player_id",
    "espn_actual_ppr",
    "espn_actual_half_ppr",
    "espn_actual_standard",
    "espn_has_event",
]


def _player_ids(crosswalk: pd.DataFrame | None) -> dict[str, str]:
    """Keep only one-to-one mappings, including after ESPN ID normalization."""
    if crosswalk is None:
        with live_provider_sources():
            crosswalk = nfl_source.player_ids()
    pairs = crosswalk[["espn_id", "gsis_id"]].copy()
    pairs["espn_id"] = pairs.espn_id.map(espn_live._norm_espn_id)
    pairs["gsis_id"] = pairs.gsis_id.astype("string").str.strip()
    pairs = pairs.loc[valid_player_ids(pairs.espn_id) & valid_player_ids(pairs.gsis_id)]
    pairs = pairs.drop_duplicates()
    unique = ~pairs.espn_id.duplicated(keep=False) & ~pairs.gsis_id.duplicated(keep=False)
    return pairs.loc[unique].set_index("espn_id").gsis_id.to_dict()


def _number(value) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def load_espn_results(
    season: int, weeks: Iterable[int], *, crosswalk: pd.DataFrame | None = None
) -> pd.DataFrame:
    """Fetch weekly results once for the season. The caller gates on completed games."""
    weeks = set(weeks)
    if not weeks:
        return pd.DataFrame(columns=_COLUMNS)
    if not weeks <= set(range(1, 19)):
        raise ValueError("Expected regular-season weeks 1..18")

    # The stock PPR view includes the entire season, even when requested
    # for a single week. Mirror espn_live.fetch_fantasy_projections.
    filters = {
        "players": {
            "limit": espn_live._FANTASY_FILTER_LIMIT,
            "sortPercOwned": {"sortAsc": False, "sortPriority": 1},
        }
    }
    payload = espn_live._get_json(
        espn_live._fantasy_projections_url(season, min(weeks)),
        headers={"X-Fantasy-Filter": json.dumps(filters)},
    )
    players = payload.get("players")
    if not isinstance(players, list) or not 0 < len(players) < espn_live._FANTASY_FILTER_LIMIT:
        raise ValueError("Missing or potentially truncated ESPN player results")
    ids = _player_ids(crosswalk)
    rows = []
    for entry in players:
        player = entry.get("player") or {}
        player_id = ids.get(espn_live._norm_espn_id(player.get("id")))
        if (
            not player_id
            or _POS_MAP.get(player.get("defaultPositionId")) not in POSITION_TARGET_MAP
        ):
            continue
        for split in player.get("stats") or []:
            week = split.get("scoringPeriodId")
            if (
                split.get("seasonId") != season
                or week not in weeks
                or split.get("statSourceId") != 0
                or split.get("statSplitTypeId") != espn_live._STAT_SPLIT_WEEKLY
            ):
                continue
            # Current roster teams can change after a game. Only the weekly
            # split identifies the team that earned this result.
            team = _TEAM_MAP.get(split.get("proTeamId"))
            stats = split.get("stats")
            ppr = split.get("appliedTotal")
            if not team or not isinstance(stats, dict) or not stats or not _number(ppr):
                continue
            # ESPN omits zero receptions from observed stat lines. An empty
            # stat line above is a placeholder, even with an appliedTotal of 0.
            rec = stats.get(espn_live._STAT_ID_RECEPTIONS, 0)
            if not _number(rec) or rec < 0 or not float(rec).is_integer():
                continue
            # Win/loss and game metadata can be present for a backup who
            # never took a snap. A stat line with only those keys needs
            # independent participation evidence, even if appliedTotal is 0.
            has_event = any(
                key not in {"155", "156", "210"} and _number(value) and value != 0
                for key, value in stats.items()
            )
            rows.append((week, team, player_id, ppr, ppr - 0.5 * rec, ppr - rec, has_event))

    results = pd.DataFrame(rows, columns=_COLUMNS)
    if results.duplicated(["week", "player_id"]).any():
        raise ValueError("Duplicate ESPN results for one player-week")
    return results.sort_values(["week", "team", "player_id"]).reset_index(drop=True)
