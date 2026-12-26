"""The live tracker grades published points only when the matching result exists."""

import numpy as np
import pandas as pd
import pytest

from src.analysis import season_actuals as tracker
from src.data import nfl_source
from src.data.dst_scoring import PBP_COLUMNS

pytestmark = pytest.mark.unit


@pytest.fixture
def schedule(monkeypatch):
    games = pd.DataFrame(
        [
            ("played", 1, "2026-09-13", "13:00", "SEA", "STL", 20, 0, "REG"),
            ("pending", 1, "2026-09-13", "16:00", "BUF", "CLE", 7, 10, "REG"),
            ("future", 1, "2026-09-14", "20:15", "KC", "TB", None, None, "REG"),
            ("winter", 16, "2026-12-27", "20:15", "SF", "MIA", None, 0, "REG"),
            ("post", 19, "2027-01-17", "20:15", "SEA", "LA", 10, 3, "POST"),
        ],
        columns=[
            "game_id",
            "week",
            "gameday",
            "gametime",
            "home_team",
            "away_team",
            "home_score",
            "away_score",
            "game_type",
        ],
    ).assign(season=2026)
    monkeypatch.setattr(nfl_source, "schedules", lambda seasons: games)
    return tracker.load_schedule(2026)


@pytest.fixture
def sources(monkeypatch):
    key = dict(season=2026, week=1, game_id="played", season_type="REG")
    player = dict(
        **key,
        recent_team="SEA",
        opponent_team="LA",
        passing_yards=0,
        rushing_yards=0,
        receiving_yards=0,
        interceptions=0,
        receptions=0,
        passing_tds=0,
        rushing_tds=0,
        receiving_tds=0,
        sack_fumbles_lost=0,
        rushing_fumbles_lost=0,
        receiving_fumbles_lost=0,
    )
    weekly = pd.DataFrame(
        [
            {
                **player,
                "player_id": "q",
                "position": "QB",
                "passing_yards": 250,
                "passing_tds": 2,
                "interceptions": 1,
                "sack_fumbles_lost": 1,
                "rushing_yards": 40,
                "rushing_tds": 1,
            },
            {**player, "player_id": "b", "position": "FB", "rushing_yards": 65, "receptions": 1},
            {
                **player,
                "player_id": "w",
                "position": "WR",
                "receptions": 2,
                "receiving_yards": 20,
                "rushing_yards": 99,
            },
            {
                **player,
                "player_id": "k",
                "position": "K",
                "fg_made_distance": 76,
                "pat_made": 2,
                "fg_missed": 0,
                "fg_blocked": 1,
                "pat_missed": 1,
                "pat_blocked": 0,
            },
            {
                **player,
                "player_id": "later",
                "position": "QB",
                "recent_team": "KC",
                "game_id": "future",
            },
            {**player, "player_id": "wrong", "position": "RB", "recent_team": "BUF"},
            {**player, "player_id": "post", "position": "QB", "season_type": "POST"},
        ]
    )
    rosters = pd.DataFrame(
        {"player_id": ["b", "t", "inactive", "absent"], "position": ["RB", "TE", "TE", "RB"]}
    ).assign(season=2026)
    snaps = pd.DataFrame(
        {
            "pfr_player_id": ["t", "inactive", "absent"],
            "offense_snaps": [3, 0, 1],
            "team": ["SEA", "SEA", "BUF"],
            "opponent": ["LA", "LA", "CLE"],
        }
    ).assign(season=2026, week=1, game_type="REG")
    ids = pd.DataFrame({"pfr_id": rosters.player_id, "gsis_id": rosters.player_id})
    teams = pd.DataFrame({"team": ["SEA", "LA"], "passing_yards": [300, 95]}).assign(
        **key,
        rushing_yards=20,
        sack_yards_lost=-16,
        sacks_suffered=3,
        passing_interceptions=1,
        fumble_recovery_opp=1,
        def_fumbles_forced=1,
        def_safeties=1,
        fg_blocked=1,
        pat_blocked=1,
    )
    pbp = pd.DataFrame([dict.fromkeys(PBP_COLUMNS, 0)]).assign(
        **key,
        home_team="SEA",
        away_team="LA",
        posteam="LA",
        defteam="SEA",
        td_team="SEA",
        touchdown=1,
        punt_attempt=1,
        punt_blocked=1,
    )
    fixtures = dict(
        weekly_data=weekly,
        team_week_stats_release=teams,
        pbp_data=pbp,
        snap_counts=snaps,
        rosters=rosters,
        rosters_weekly=rosters,
        player_ids=ids,
    )
    for name, frame in fixtures.items():
        monkeypatch.setattr(nfl_source, name, lambda *args, value=frame: value.copy())
    return fixtures


def test_regular_schedule_preserves_local_kickoff_and_partial_week(schedule):
    dates = schedule.set_index("game_id")
    assert dates.index.tolist() == ["played", "pending", "future", "winter"]
    assert dates.at["played", "kickoff"] == pd.Timestamp("2026-09-13T17:00Z")
    assert dates.at["winter", "kickoff"] == pd.Timestamp("2026-12-28T01:15Z")
    assert dates.at["played", "away_team"] == "LA"
    assert dates.completed.tolist() == [True, True, False, False]
    assert tracker.load_actuals(2026, schedule[~schedule.completed]).empty


def test_scores_all_positions_without_counting_absences_as_zero(schedule, sources):
    result = tracker.load_actuals(2026, schedule)
    assert result.columns.tolist() == [
        "week",
        "team",
        "position",
        "player_id",
        "ppr",
        "half_ppr",
        "standard",
    ]
    scores = result.set_index("player_id")
    assert set(scores.index) == {"q", "b", "w", "t", "k", "SEA", "LA"}
    assert scores.at["b", "position"] == "RB"
    assert scores.at["t", "position"] == "TE"
    assert scores.at["SEA", "position"] == "DST"
    assert scores.at["q", "ppr"] == 24
    assert scores.at["b", "ppr"] == 7.5
    assert scores.loc["w", ["ppr", "half_ppr", "standard"]].tolist() == [4, 3, 2]
    assert scores.at["t", "ppr"] == 0
    assert scores.at["k", "ppr"] == pytest.approx(7.6)
    # 10 (shutout) + 5 (99 net yards) + 3 sacks + 2 INT + 2 recovery + 1 forced
    # + 2 safety + 6 special-teams TD + 6 for three blocked attempts.
    assert scores.loc["SEA", ["ppr", "half_ppr", "standard"]].tolist() == [37, 37, 37]


def test_missing_observations_never_become_scores(schedule, sources):
    weekly = sources["weekly_data"]
    weekly.loc[weekly.player_id.eq("q"), "rushing_fumbles_lost"] = np.nan
    weekly.loc[weekly.player_id.eq("k"), "fg_made_distance"] = np.nan
    weekly.loc[weekly.player_id.eq("w"), "receptions"] = np.nan
    stats = sources["team_week_stats_release"]
    stats.loc[stats.team.eq("LA"), "sack_yards_lost"] = np.nan
    scores = tracker.load_actuals(2026, schedule)
    assert set(scores.player_id) == {"t", "b", "LA"}


def test_missing_pbp_leaves_defenses_ungraded(schedule, sources):
    sources["pbp_data"].drop(index=0, inplace=True)
    scores = tracker.load_actuals(2026, schedule)
    assert set(scores.player_id) == {"q", "b", "w", "t", "k"}
