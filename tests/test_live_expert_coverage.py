"""Live expert display scores and final matching coverage."""

from copy import deepcopy

import numpy as np
import pandas as pd
import pytest

from src.contracts.api import SCORING_FORMATS
from src.contracts.upcoming_status import data_quality
from src.data import espn_live
from src.prediction import forecast_evidence, historical
from src.prediction.live_experts import expert_coverage, load_live_rotowire, project_live_kickers
from src.prediction.upcoming import _apply_upcoming_experts, _expert_digest

pytestmark = pytest.mark.unit


def _player(pid, pos, stats, *, team=14):
    return {
        "player": {
            "id": pid,
            "proTeamId": team,
            "defaultPositionId": pos,
            "stats": [
                {
                    "seasonId": 2026,
                    "scoringPeriodId": 16,
                    "statSourceId": 1,
                    "statSplitTypeId": 1,
                    "appliedTotal": 999.0,
                    "stats": stats,
                }
            ],
        }
    }


_K = _player(100, 5, {"214": 40, "86": 2, "85": 0.5, "88": 0.1, "215": 77})
_DST = _player(
    -16014,
    16,
    {
        "120": 10,
        "127": 250,
        "99": 2,
        "95": 1,
        "96": 0.0,
        "106": 0.0,
        "98": 0.0,
        "97": 0.0,
        "94": 0.1,
        "93": 0.2,
        "101": 0.3,
        "102": 0.4,
        "105": 999.0,
    },
)


def _fetch(monkeypatch, players, *, team="LA", pos="K", roster_team="LA"):
    monkeypatch.setattr(espn_live, "_get_json", lambda *a, **kw: {"players": players})
    roster = pd.DataFrame(
        [dict(player_id="k1", position=pos, espn_id="100", recent_team=roster_team)]
    )
    return espn_live.fetch_fantasy_projections(
        2026,
        16,
        id_map={"100": "k1", "-16014": "invalid-athlete"},
        roster=roster,
        team_id_to_code={"14": team},
    )


def test_k_and_defense_use_project_scoring_in_all_formats_and_count_only_matches(monkeypatch):
    raw = _fetch(monkeypatch, [_K, _DST])
    # Deliberately wrong ESPN stock points and already-combined TD fields.
    # K = 4 + 2 - 0.5 - 0.1. DST = 2 sacks, 2 INT points, 6 TD points, 6 tier points.
    assert set(raw.player_id) == {"k1", "LA"}
    board = pd.DataFrame(
        {"player_id": ["k1", "k2", "LA"], "position": ["K", "K", "DST"], "season": 2026, "week": 16}
    )
    _apply_upcoming_experts(board, None, None, raw)
    experts = expert_coverage(board, nflcom_enabled=False, archive_through=2025)
    assert experts["nflcom"]["status"] == "historical_only"
    assert experts["nflcom"]["verified_archive_through_season"] == 2025
    for fmt in SCORING_FORMATS:
        scores = board[f"espn_pred_{fmt}"]
        assert scores[0] == pytest.approx(5.4)
        assert pd.isna(scores[1])
        assert scores[2] == pytest.approx(16.0)
        counts = experts["espn"]["coverage"][fmt]
        assert counts["K"] == {"observed": 1, "expected": 2, "status": "partial"}
        assert counts["DST"] == {"observed": 1, "expected": 1, "status": "available"}
        assert experts["rotowire"]["coverage"][fmt]["K"]["status"] == "unavailable"
    issues = data_quality({"experts": experts})["issues"]
    assert "espn" not in {issue["source"] for issue in issues}
    assert "rotowire" in {issue["source"] for issue in issues}


@pytest.mark.parametrize("player,stat", [(_K, "214"), (_K, "85"), (_DST, "120"), (_DST, "101")])
@pytest.mark.parametrize("value", [None, -1, np.inf, np.nan, "invalid"])
def test_incomplete_or_invalid_provider_stats_are_unavailable(monkeypatch, player, stat, value):
    broken = deepcopy(player)
    stats = broken["player"]["stats"][0]["stats"]
    if value is None:
        stats.pop(stat)
    else:
        stats[stat] = value
    frame = _fetch(monkeypatch, [broken])
    assert frame.empty
    assert frame.attrs["archive_stats"] == []


def test_live_archive_keeps_provider_teams_and_complete_components_before_roster_filter(
    monkeypatch,
):
    raw = _fetch(monkeypatch, [_K, _DST], roster_team="KC")
    assert raw.player_id.tolist() == ["LA"]
    stats, reference = forecast_evidence._expert_stats({"espn": raw}, 2026, 16)
    assert stats["K", "k1"]["espn"][0] == "LA"
    assert stats["K", "k1"]["espn"][1]["fg_misses"] == 0.5
    assert stats["DST", "LA"]["espn"][1]["def_sacks"] == 2
    assert reference["K"] == {"k1"}


def test_no_score_from_all_zero_fields_or_wrong_split(monkeypatch):
    k = deepcopy(_K)
    split = k["player"]["stats"][0]
    split["stats"] = dict.fromkeys(split["stats"], 0)
    assert _fetch(monkeypatch, [k]).empty
    for field, other in (
        ("seasonId", 2025),
        ("scoringPeriodId", 15),
        ("statSourceId", 0),
        ("statSplitTypeId", 0),
    ):
        defense = deepcopy(_DST)
        defense["player"]["stats"][0][field] = other
        assert _fetch(monkeypatch, [defense]).empty


def test_reject_unmatched_or_duplicate_identities(monkeypatch):
    assert _fetch(monkeypatch, [_K], pos="WR").empty
    assert _fetch(monkeypatch, [_K], roster_team="KC").empty
    assert _fetch(monkeypatch, [_K, _DST], team="KC").empty
    dst = deepcopy(_DST)
    dst["player"]["id"] = -16012
    frame = _fetch(monkeypatch, [dst])
    assert frame.empty and frame.attrs["archive_stats"] == []
    assert _fetch(monkeypatch, [_K, _K, _DST]).player_id.tolist() == ["LA"]


def test_missing_joined_scores_and_nonfinite_fields_count_per_format():
    board = pd.DataFrame({"position": ["K", "DST"], "espn_pred_ppr": [np.inf, 0]})
    experts = expert_coverage(board, nflcom_enabled=True, archive_through=2025)
    counts = experts["espn"]["coverage"]
    assert counts["ppr"]["K"]["status"] == "unavailable"
    assert counts["ppr"]["DST"]["observed"] == 1
    assert counts["standard"]["DST"]["status"] == "unavailable"
    assert experts["nflcom"]["coverage"]["ppr"]["DST"]["status"] == "unsupported"
    assert "espn" in {issue["source"] for issue in data_quality({"experts": experts})["issues"]}


def _sleeper_record(**overrides):
    return {
        "category": "proj",
        "company": "rotowire",
        "season": "2026",
        "week": 16,
        "sport": "nfl",
        "season_type": "regular",
        "team": "LAR",
        "player_id": "10",
        "player": {"position": "K"},
        "stats": {"fgm_yds": 40, "fgm": 1, "fga": 1.5, "xpm": 2, "xpa": 2.1, "pts_ppr": 999},
        **overrides,
    }


def _rotowire(records, *, ambiguous=False):
    def reader(url):
        assert "position[]=K" in url and "position[]=DEF" in url
        return records

    ids = pd.DataFrame({"sleeper_id": [10, 11], "gsis_id": ["k1", "qb1"]})
    if ambiguous:
        ids.loc[2] = [10, "duplicate"]
    return load_live_rotowire(
        [2026],
        weeks=[16],
        force_refresh=True,
        roster=pd.DataFrame(
            {
                "player_id": ["k1", "k2", "qb1", "k3"],
                "position": ["K", "K", "QB", "K"],
                "recent_team": ["LA", "LA", "LA", "NYG"],
            }
        ),
        reader=reader,
        player_ids_loader=lambda: ids,
    )


def test_live_rotowire_scores_kickers_but_leaves_historical_policy_unchanged():
    raw = _rotowire(
        [
            _sleeper_record(),
            _sleeper_record(player_id="11", player={"position": "QB"}, stats={"pass_yd": 300}),
            _sleeper_record(
                player_id="LAR",
                player={"position": "DEF"},
                stats={"pts_allow": 10, "yds_allow": 250, "sack": 2},
            ),
        ]
    )
    assert set(raw.player_id) == {"k1", "qb1", "LA"}
    assert historical._project_rotowire_to_fantasy(raw, "K", "ppr").empty
    for fmt in SCORING_FORMATS:
        projected = project_live_kickers(raw, fmt)
        assert projected.player_id.tolist() == ["k1"]
        assert projected.rotowire_pred_total.iloc[0] == pytest.approx(5.4)
    board = pd.DataFrame(
        {
            "player_id": ["k1", "k2", "qb1", "k3", "LA"],
            "position": ["K", "K", "QB", "K", "DST"],
            "recent_team": ["LA", "LA", "LA", "NYG", "LA"],
            "season": 2026,
            "week": 16,
        }
    )
    _apply_upcoming_experts(board, None, raw, None)
    coverage = expert_coverage(board, nflcom_enabled=False, archive_through=2025)["rotowire"][
        "coverage"
    ]
    for fmt in SCORING_FORMATS:
        assert coverage[fmt]["K"] == {
            "status": "partial",
            "observed": 1,
            "expected": 3,
            "missing_teams": ["NYG"],
        }
        assert coverage[fmt]["DST"]["missing_teams"] == []
        assert coverage[fmt]["QB"]["observed"] == 1


@pytest.mark.parametrize(
    "field,value", [("fgm", 1.9), ("fgm_yds", np.inf), ("fgm_yds", None), ("xpa", 0.1), ("xpm", -1)]
)
def test_kicker_stats_require_made_yardage_and_coherent_attempts(field, value):
    bad = _sleeper_record()
    if value is None:
        bad["stats"].pop(field)
    else:
        bad["stats"][field] = value
    assert _rotowire([bad]).empty


def test_kicker_source_requires_verified_position_identity_and_period():
    assert _rotowire([_sleeper_record()], ambiguous=True).empty
    assert _rotowire([_sleeper_record(), _sleeper_record()]).empty
    assert _rotowire(
        [
            _sleeper_record(category="stat"),
            _sleeper_record(company="other"),
            _sleeper_record(week=14),
            _sleeper_record(team="NYG"),
            _sleeper_record(player_id="11"),
            _sleeper_record(player_id="unknown"),
        ]
    ).empty


def test_rotowire_reference_ranks_full_week_before_roster_and_team_filters():
    records = [
        _sleeper_record(
            player_id=str(i),
            player={"position": "QB"},
            team="LAR" if i == 1 else "WSH",
            stats={"pass_yd": 100 + i},
        )
        for i in range(1, 27)
    ]
    ids = pd.DataFrame({"sleeper_id": range(1, 27), "gsis_id": [f"qb{i}" for i in range(1, 27)]})
    roster = pd.DataFrame({"player_id": ["qb1", "qb26"], "position": "QB", "recent_team": "LA"})
    raw = load_live_rotowire(
        [2026],
        weeks=[16],
        force_refresh=True,
        roster=roster,
        reader=lambda _: records,
        player_ids_loader=lambda: ids,
    )
    # qb26's provider affiliation is stale. Its projection cannot appear on
    # the board, but it still occupies a reference slot on the full slate.
    assert raw.player_id.tolist() == ["qb1"]
    projections, reference = forecast_evidence._expert_stats({"rotowire": raw}, 2026, 16)
    assert projections["QB", "qb26"]["rotowire"][0] == "WAS"
    assert reference["QB"] == {f"qb{i}" for i in range(3, 27)}
    digest = _expert_digest(None, raw, None)
    archive = raw.attrs["archive_stats"]
    archive[-1]["passing_yards"] += 1
    assert digest != _expert_digest(None, raw, None)
    raw.attrs["sleeper_fetch_complete_v1"] = False
    assert not forecast_evidence._expert_stats({"rotowire": raw}, 2026, 16)[1]
    raw.attrs["sleeper_fetch_complete_v1"] = True
    archive.append(archive[-1])
    projections, reference = forecast_evidence._expert_stats({"rotowire": raw}, 2026, 16)
    assert "QB" not in reference and ("QB", "qb26") not in projections


@pytest.mark.parametrize("unverified", [1, 25])
def test_rotowire_ambiguous_bridge_cannot_promote_the_25th_quarterback(unverified):
    records = [
        _sleeper_record(player_id=str(i), player={"position": "QB"}, stats={"pass_yd": 100 + i})
        for i in range(1, 26)
    ]
    ids = pd.DataFrame({"sleeper_id": range(1, 26), "gsis_id": [f"qb{i}" for i in range(1, 26)]})
    # A second Sleeper alias makes the GSIS match unsafe. The provider still
    # issued 25 distinct projections, including the one we cannot attribute.
    ids.loc[25] = [26, f"qb{unverified}"]
    roster = pd.DataFrame(
        {"player_id": ids.gsis_id.iloc[:25], "position": "QB", "recent_team": "LA"}
    )
    raw = load_live_rotowire(
        [2026],
        weeks=[16],
        force_refresh=True,
        roster=roster,
        reader=lambda _: records,
        player_ids_loader=lambda: ids,
    )
    projections, reference = forecast_evidence._expert_stats({"rotowire": raw}, 2026, 16)
    assert len(raw) == len(projections) == 24
    assert f"qb{unverified}" not in set(raw.player_id)
    assert ("QB", f"qb{unverified}") not in projections
    if unverified == 25:
        assert "QB" not in reference
    else:
        assert reference["QB"] == {f"qb{i}" for i in range(2, 26)}


def test_rotowire_keeps_verified_archive_when_no_player_is_displayable():
    raw = historical._load_expert(
        "rotowire",
        _rotowire,
        [
            _sleeper_record(team="NYG"),
            _sleeper_record(week=15),
            _sleeper_record(player_id="unknown"),
            _sleeper_record(category="stat"),
        ],
    )
    assert raw.empty
    assert len(raw.attrs["archive_stats"]) == 1
    projections, reference = forecast_evidence._expert_stats({"rotowire": raw}, 2026, 16)
    team, targets = projections["K", "k1"]["rotowire"]
    assert team == "NYG" and targets["fg_yard_points"] == 4
    assert "K" not in reference  # ESPN remains the kicker reference.
    assert _expert_digest(None, raw, None) != _expert_digest(None, None, None)
