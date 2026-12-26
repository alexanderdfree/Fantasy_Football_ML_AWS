"""The live tracker grades published points only when the matching result exists."""

import numpy as np
import pandas as pd
import pytest

from src.analysis import season_actuals as tracker
from src.data import nfl_source
from src.data.dst_scoring import PBP_COLUMNS

pytestmark = pytest.mark.unit

_SLEEPER_COLUMNS = ["sleeper_actual_ppr", "sleeper_actual_half_ppr", "sleeper_actual_standard"]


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
    ).assign(season=2026, overtime=0)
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
    weekly_rosters = pd.DataFrame(
        columns=["player_id", "position", "team", "season", "week", "game_type"]
    )
    snaps = pd.DataFrame(
        {
            "game_id": ["played", "played", "pending"],
            "pfr_player_id": ["t", "inactive", "absent"],
            "offense_snaps": [3, 0, 1],
            "team": ["SEA", "SEA", "BUF"],
            "opponent": ["STL", "LA", "CLE"],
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
    pbp = pd.DataFrame([dict.fromkeys(PBP_COLUMNS, 0)] * 4).assign(
        **key,
        home_team="SEA",
        away_team="LA",
        play_id=[10, 20, 30, 40],
        qtr=[1, 2, 3, 4],
        play_type=["punt", "pass", "run", "pass"],
        posteam=["LA", "SEA", "LA", "SEA"],
        defteam=["SEA", "LA", "SEA", "LA"],
        td_team=["SEA", None, None, None],
        touchdown=[1, 0, 0, 0],
        punt_attempt=[1, 0, 0, 0],
        punt_blocked=[1, 0, 0, 0],
        desc=["Punt", "Pass", "Run", "Pass"],
    )
    pbp.loc[4] = {
        **key,
        "home_team": "SEA",
        "away_team": "LA",
        "qtr": 4,
        "play_id": 50,
        "desc": " end game ",
    }
    fixtures = dict(
        weekly_data=weekly,
        team_week_stats_release=teams,
        pbp_data=pbp,
        snap_counts=snaps,
        rosters=rosters,
        rosters_weekly=weekly_rosters,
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
    pending = tracker.load_actuals(2026, schedule[~schedule.completed], include_experts=True)
    assert pending.empty
    assert pending.columns[-3:].tolist() == _SLEEPER_COLUMNS


def test_pinned_season_identities_replace_provider_calls(schedule, sources, monkeypatch):
    expected = tracker.load_actuals(2026, schedule)
    pinned = {}
    for key, method in (
        ("seasonal_rosters", "rosters"),
        ("weekly_rosters", "rosters_weekly"),
        ("crosswalk", "player_ids"),
    ):
        pinned[key] = sources[method]
        monkeypatch.setattr(
            nfl_source, method, lambda *args: pytest.fail("unexpected roster fetch")
        )
    pd.testing.assert_frame_equal(
        tracker.load_actuals(2026, schedule, roster_frames=pinned), expected
    )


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


def test_sleeper_scores_all_offensive_components_and_preserves_model_results(schedule, sources):
    baseline = tracker.load_actuals(2026, schedule)
    result = tracker.load_actuals(2026, schedule, include_experts=True)
    pd.testing.assert_frame_equal(result.drop(columns=_SLEEPER_COLUMNS), baseline)
    scores = result.set_index("player_id")[_SLEEPER_COLUMNS]
    assert scores.loc["q"].tolist() == [24, 24, 24]
    assert scores.loc["b"].tolist() == [7.5, 7, 6.5]
    # The WR's 99 rushing yards contribute 9.9 points to the published scoring basis.
    assert scores.loc["w"].tolist() == pytest.approx([13.9, 12.9, 11.9])
    assert scores.loc["t"].tolist() == [0, 0, 0]  # verified snap-only appearance
    assert scores.loc[["k", "SEA", "LA"]].isna().all().all()


def test_sleeper_requires_observed_components_even_outside_model_targets(schedule, sources):
    weekly = sources["weekly_data"]
    weekly["fantasy_points_ppr"] = 99
    weekly.loc[weekly.player_id.eq("q"), "receptions"] = np.nan
    weekly["rushing_yards"] = weekly.rushing_yards.astype(float)
    weekly.loc[weekly.player_id.eq("w"), "rushing_yards"] = np.inf
    weekly.loc[weekly.player_id.eq("b"), "passing_tds"] = np.nan
    result = tracker.load_actuals(2026, schedule, include_experts=True).set_index("player_id")
    assert result.loc[["q", "w", "b"], "ppr"].tolist() == [24, 4, 7.5]
    # Receptions must be known even for standard scoring, where they have zero weight.
    assert result.loc[["q", "w", "b"], _SLEEPER_COLUMNS].isna().all().all()
    assert result.at["t", "sleeper_actual_ppr"] == 0


def test_missing_offensive_column_does_not_make_partial_sleeper_scores(schedule, sources):
    del sources["weekly_data"]["interceptions"]
    result = tracker.load_actuals(2026, schedule, include_experts=True)
    assert set(result.player_id) == {"b", "w", "t", "k", "SEA", "LA"}
    assert result[_SLEEPER_COLUMNS].isna().all().all()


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
    pbp = sources["pbp_data"]
    pbp.drop(index=pbp.index, inplace=True)
    scores = tracker.load_actuals(2026, schedule)
    assert set(scores.player_id) == {"q", "b", "w", "t", "k"}


def test_week_specific_roles_apply_to_stat_and_snap_only_rows(schedule, sources):
    roster = sources["rosters_weekly"]
    # Week 1 was a different position than the end-of-season roster. Other
    # weeks and another team's designation for the same player cannot win.
    for player, role in (("b", "TE"), ("t", "RB")):
        roster.loc[len(roster)] = [player, "QB", "DEN", 2026, 1, "REG"]
        roster.loc[len(roster)] = [player, "QB", "SEA", 2026, 2, "REG"]
        roster.loc[len(roster)] = [player, role, "SEA", 2026, 1, "REG"]
    result = tracker.load_actuals(2026, schedule).set_index("player_id")
    assert result.at["b", "position"] == "TE"
    assert result.at["b", "ppr"] == 1  # the TE score omits rushing yards
    assert result.at["t", "position"] == "RB"
    assert result.at["t", "ppr"] == 0


def test_weekly_position_requires_matching_team_and_normalizes_it(schedule, sources):
    weekly = sources["weekly_data"]
    weekly.loc[weekly.player_id.eq("b"), ["recent_team", "opponent_team"]] = ["LA", "SEA"]
    roster = sources["rosters_weekly"]
    roster.loc[0] = ["b", "TE", "SEA", 2026, 1, "REG"]
    result = tracker.load_actuals(2026, schedule).set_index("player_id")
    assert result.at["b", "position"] == "RB"  # seasonal fallback
    roster.loc[0, "team"] = "STL"
    result = tracker.load_actuals(2026, schedule).set_index("player_id")
    assert result.at["b", "position"] == "TE"


@pytest.mark.parametrize(
    ("field", "bad_value"),
    [("game_id", "pending"), ("opponent", "CLE"), ("week", 2), ("team", "BUF")],
)
def test_snap_only_zero_requires_completed_matchup(schedule, sources, field, bad_value):
    sources["snap_counts"].loc[0, field] = bad_value
    assert "t" not in set(tracker.load_actuals(2026, schedule).player_id)


@pytest.mark.parametrize(("field", "bad_value"), [("opponent_team", "NE"), ("game_id", "wrong")])
def test_conflicting_weekly_matchup_cannot_be_restored_as_zero(schedule, sources, field, bad_value):
    weekly = sources["weekly_data"]
    weekly.loc[weekly.player_id.eq("q"), field] = bad_value
    weekly.loc[weekly.player_id.eq("b"), "opponent_team"] = "STL"
    # Even a verified appearance cannot resolve the conflicting quarterback line.
    sources["rosters"].loc[4] = {"player_id": "q", "season": 2026, "position": "QB"}
    sources["player_ids"].loc[4] = {"pfr_id": "q", "gsis_id": "q"}
    snaps = sources["snap_counts"]
    snaps.loc[3] = snaps.loc[0]
    snaps.loc[3, "pfr_player_id"] = "q"
    result = tracker.load_actuals(2026, schedule)
    assert "q" not in set(result.player_id)
    assert "b" in set(result.player_id)


def test_conflicting_team_opponent_leaves_both_defenses_pending(schedule, sources):
    teams = sources["team_week_stats_release"]
    teams["opponent_team"] = ["NE", "SEA"]
    result = tracker.load_actuals(2026, schedule)
    assert "DST" not in set(result.position)
    assert "QB" in set(result.position)


def test_missing_event_flags_and_incomplete_pbp_cannot_create_zero_events(schedule, sources):
    pbp = sources["pbp_data"]
    pbp.loc[0, "punt_blocked"] = np.nan
    assert "DST" not in set(tracker.load_actuals(2026, schedule).position)
    pbp.loc[0, "punt_blocked"] = 1
    pbp.drop(index=3, inplace=True)  # early, partial PBP release
    assert "DST" not in set(tracker.load_actuals(2026, schedule).position)
    pbp.drop(index=[1, 2], inplace=True)
    pbp.loc[0, "play_type"] = None
    pbp.loc[0, ["posteam", "defteam", "touchdown", "punt_attempt", "punt_blocked"]] = None
    assert "DST" not in set(tracker.load_actuals(2026, schedule).position)


@pytest.mark.parametrize("missing", ["play_type", "indicators"])
def test_incomplete_scoring_play_still_blocks_a_fully_covered_quarter(schedule, sources, missing):
    pbp = sources["pbp_data"]
    pbp.loc[5] = pbp.loc[1]
    pbp.loc[5, ["qtr", "play_id"]] = [1, 15]
    if missing == "play_type":
        pbp.loc[0, "play_type"] = None
    else:
        pbp.loc[
            0,
            [
                "touchdown",
                "punt_blocked",
                "punt_attempt",
                "kickoff_attempt",
                "field_goal_attempt",
                "extra_point_attempt",
                "two_point_attempt",
            ],
        ] = None
    assert "DST" not in set(tracker.load_actuals(2026, schedule).position)


def test_administrative_rows_and_explicit_no_plays_do_not_invalidate_games(schedule, sources):
    pbp = sources["pbp_data"]
    pbp.loc[5] = pbp.loc[4]
    pbp.loc[5, ["qtr", "play_id", "desc"]] = [1, 16, "END QUARTER 1"]
    pbp.loc[6] = pbp.loc[4]
    pbp.loc[6, ["play_type", "qtr", "play_id", "desc"]] = [
        "kickoff",
        1,
        15,
        "TOUCHDOWN NULLIFIED by Penalty - No Play.",
    ]
    result = tracker.load_actuals(2026, schedule).set_index("player_id")
    assert result.at["SEA", "ppr"] == 37


def test_no_touchdowns_or_blocks_is_observed_with_play_coverage(schedule, sources):
    pbp = sources["pbp_data"]
    pbp["touchdown"] = pbp["punt_blocked"] = 0
    result = tracker.load_actuals(2026, schedule).set_index("player_id")
    assert result.at["SEA", "ppr"] == 29
    pbp.drop(columns="touchdown", inplace=True)
    assert "DST" not in set(tracker.load_actuals(2026, schedule).position)


@pytest.mark.parametrize(
    ("field", "value"),
    [("desc", "END QUARTER"), ("desc", None), ("game_id", "other"), ("play_id", 35)],
)
def test_four_quarters_without_a_matching_terminal_marker_are_pending(
    schedule, sources, field, value
):
    sources["pbp_data"].loc[4, field] = value
    scores = tracker.load_actuals(2026, schedule)
    assert set(scores.position) == {"QB", "RB", "WR", "TE", "K"}


def test_overtime_needs_actual_overtime_plays_and_end_marker(schedule, sources):
    schedule.loc[schedule.game_id.eq("played"), "overtime"] = 1
    pbp = sources["pbp_data"]
    assert "DST" not in set(tracker.load_actuals(2026, schedule).position)
    pbp.loc[4, "qtr"] = 5
    assert "DST" not in set(tracker.load_actuals(2026, schedule).position)
    pbp.loc[5] = pbp.loc[3].copy()
    pbp.loc[5, ["qtr", "play_id"]] = [5, 45]
    scores = tracker.load_actuals(2026, schedule)
    assert set(scores.loc[scores.position.eq("DST"), "team"]) == {"SEA", "LA"}
