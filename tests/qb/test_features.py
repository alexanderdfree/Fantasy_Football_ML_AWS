"""Tests for src.qb.features — _compute_features and fill_nans."""

import numpy as np
import pandas as pd
import pytest

from src.qb.features import _compute_features, add_specific_features, fill_nans
from src.qb.run_pipeline import CONFIG
from src.shared.feature_build import build_position_features
from tests.shared.position_fixtures import check_train_mean_fill


def _make_player_games(
    player_id="QB1",
    season=2023,
    n_weeks=5,
    completions=20,
    attempts=30,
    passing_yards=250,
    passing_tds=2,
    interceptions=1,
    sacks=2,
    rushing_yards=15,
    passing_epa=5.0,
    passing_air_yards=200,
    carries=3,
    passing_first_downs=10,
    rushing_first_downs=1,
    rushing_epa=1.0,
    passing_yards_after_catch=120,
    sack_yards=14,
):
    """Create a multi-week DataFrame for one QB."""
    return pd.DataFrame(
        {
            "player_id": [player_id] * n_weeks,
            "season": [season] * n_weeks,
            "week": list(range(1, n_weeks + 1)),
            "completions": [completions] * n_weeks,
            "attempts": [attempts] * n_weeks,
            "passing_yards": [passing_yards] * n_weeks,
            "passing_tds": [passing_tds] * n_weeks,
            "interceptions": [interceptions] * n_weeks,
            "sacks": [sacks] * n_weeks,
            "rushing_yards": [rushing_yards] * n_weeks,
            "passing_epa": [passing_epa] * n_weeks,
            "passing_air_yards": [passing_air_yards] * n_weeks,
            "carries": [carries] * n_weeks,
            "passing_first_downs": [passing_first_downs] * n_weeks,
            "rushing_first_downs": [rushing_first_downs] * n_weeks,
            "rushing_epa": [rushing_epa] * n_weeks,
            "passing_yards_after_catch": [passing_yards_after_catch] * n_weeks,
            "sack_yards": [sack_yards] * n_weeks,
        }
    )


FEATURE_COLS = [
    "completion_pct_L3",
    "yards_per_attempt_L3",
    "td_rate_L3",
    "int_rate_L3",
    "sack_rate_L3",
    "qb_rushing_share_L3",
    "passing_epa_per_dropback_L3",
    "deep_ball_rate_L3",
    "pass_first_down_rate_L3",
    "rushing_epa_per_carry_L3",
    "rush_first_down_rate_L3",
    "yac_rate_L3",
    "sack_damage_per_dropback_L3",
]


@pytest.mark.unit
def test_fill_nans():
    check_train_mean_fill(fill_nans)


@pytest.mark.unit
def test_opening_week_features():
    games = _make_player_games(n_weeks=4)
    _compute_features(games)
    assert set(FEATURE_COLS) <= set(games.columns)
    opening = games.loc[
        games["week"] == 1, ["completion_pct_L3", "yards_per_attempt_L3", "td_rate_L3"]
    ].iloc[0]
    assert (opening.fillna(0) == 0).all()


@pytest.mark.unit
def test_rolling_features_reset_between_seasons():
    games = pd.concat(
        [
            _make_player_games(season=2022, n_weeks=3, attempts=30, passing_yards=300),
            _make_player_games(season=2023, n_weeks=3, attempts=20, passing_yards=150),
        ],
        ignore_index=True,
    )
    _compute_features(games)
    opening = games.loc[
        (games["season"] == 2023) & (games["week"] == 1), "yards_per_attempt_L3"
    ].iat[0]
    assert opening == 0 or pd.isna(opening)


@pytest.mark.unit
@pytest.mark.parametrize(
    "zero_stats",
    [
        pytest.param(
            (
                "completions",
                "attempts",
                "passing_yards",
                "passing_tds",
                "interceptions",
                "sacks",
                "passing_air_yards",
                "passing_epa",
                "passing_first_downs",
                "passing_yards_after_catch",
                "sack_yards",
            ),
            id="attempts",
        ),
        pytest.param(
            ("carries", "rushing_yards", "rushing_first_downs", "rushing_epa"), id="carries"
        ),
        pytest.param(("passing_yards", "passing_yards_after_catch"), id="passing_yards_yac_rate"),
    ],
)
def test_zero_denominators(zero_stats):
    games = _make_player_games(n_weeks=4, **dict.fromkeys(zero_stats, 0))
    _compute_features(games)
    assert not games[FEATURE_COLS].isin([np.inf, -np.inf]).any().any()


@pytest.mark.unit
def test_unbundled_qb_weights_keep_zero_for_missing_prior_rating(tmp_path, monkeypatch):
    from src.prediction import frames
    from src.shared.models import RidgeMultiTarget
    from src.shared.registry import get_inference_spec

    qbr = "prior_season_mean_qbr_total"
    spec = get_inference_spec("QB")
    spec.update(
        model_dir=str(tmp_path),
        min_games_per_season=1,
        get_feature_columns_fn=lambda: [qbr],
        filter_fn=lambda df: df.copy(),
        compute_targets_fn=lambda df: df,
    )
    monkeypatch.setattr(frames, "MODEL_SOURCES", ("ridge",))
    model = RidgeMultiTarget(spec["targets"], alpha=1.0)
    inputs = np.array([[0.0], [40.0], [70.0]], dtype=np.float32)
    model.fit(inputs, {target: inputs[:, 0] for target in spec["targets"]})
    model.save(str(tmp_path))

    def frame(year, values):
        df = _make_player_games(season=year, n_weeks=3)
        df["_schedule_merged"] = df["_team_box_score_merged"] = True
        df[qbr] = values
        return df

    result = frames.predict_position(
        "QB",
        frame(2023, [40.0, 70.0, None]),
        frame(2024, [None, 90.0, None]),
        frame(2025, [None, 0.0, 60.0]),
        spec,
    )
    assert not result.errors
    assert not result.bundles
    assert result.frame[qbr].tolist() == [0.0, 0.0, 60.0]
    assert result.raw["ridge"]["passing_yards"][0] == result.raw["ridge"]["passing_yards"][1]
    assert spec["fill_nans_fn"] is fill_nans


@pytest.mark.unit
def test_prior_qbr_uses_training_mean_and_replays_fitted_value():
    qbr = "prior_season_mean_qbr_total"
    games = "prior_season_games_played"
    points = "prior_season_mean_pts_added"
    assert qbr in CONFIG["get_feature_columns_fn"]()
    assert qbr in CONFIG["attn_static_features"]
    specific = list(CONFIG["specific_features"])

    def frame(season, ratings):
        df = _make_player_games(season=season, n_weeks=len(ratings))
        df["_schedule_merged"] = df["_team_box_score_merged"] = True
        df[qbr] = ratings
        df[games] = [10.0, 12.0, float("nan")]
        df[points] = [2.0, 4.0, float("nan")]
        return df

    def prepare(train_ratings, fitted_state=None):
        return build_position_features(
            frame(2023, train_ratings),
            frame(2024, [95.0, None, None]),
            frame(2025, [0.0, None, None]),
            CONFIG,
            [qbr, games, points],
            fitted_state=fitted_state,
        )

    train, val, test = prepare([40.0, 70.0, None])
    assert train[qbr].tolist() == [40.0, 70.0, 55.0]
    assert val[qbr].tolist() == [95.0, 55.0, 55.0]
    assert test[qbr].tolist() == [0.0, 55.0, 55.0]
    assert test[games].tolist() == [10.0, 12.0, 0.0]
    assert test[points].tolist() == [2.0, 4.0, 0.0]
    assert CONFIG["specific_features"] == specific

    state = train.attrs["preprocessing_state"]
    assert state["fill_values"][qbr] == 55.0
    # A later prediction build may see a different set of historical rows.
    _, _, replay = prepare([10.0, 20.0, None], fitted_state=state)
    assert replay[qbr].tolist() == test[qbr].tolist()


@pytest.mark.unit
class TestComputeQBRates:
    """QB-specific per-rate computation tests (kept verbatim from the
    pre-refactor suite). Each asserts the exact rolling-window numeric value
    the implementation must produce at week 3 (shift+rolling(3) sees weeks 1-2).
    """

    def test_completion_pct_computation(self):
        """completion_pct_L3 = rolling completions / rolling attempts."""
        df = _make_player_games(n_weeks=5, completions=20, attempts=30)
        _compute_features(df)
        # Week 3 (index 2): shift sees weeks 1,2; rolling(3, sum) = [40]/[60] = 0.667
        week3 = df[df["week"] == 3]
        assert pytest.approx(week3["completion_pct_L3"].iloc[0], abs=0.01) == 20 / 30

    def test_yards_per_attempt_computation(self):
        df = _make_player_games(n_weeks=5, attempts=30, passing_yards=240)
        _compute_features(df)
        week3 = df[df["week"] == 3]
        # 480 / 60 = 8.0
        assert pytest.approx(week3["yards_per_attempt_L3"].iloc[0], abs=0.01) == 8.0

    def test_td_rate_computation(self):
        df = _make_player_games(n_weeks=5, attempts=25, passing_tds=2)
        _compute_features(df)
        week3 = df[df["week"] == 3]
        # 4 / 50 = 0.08
        assert pytest.approx(week3["td_rate_L3"].iloc[0], abs=0.01) == 2 / 25

    def test_int_rate_computation(self):
        df = _make_player_games(n_weeks=5, attempts=25, interceptions=1)
        _compute_features(df)
        week3 = df[df["week"] == 3]
        assert pytest.approx(week3["int_rate_L3"].iloc[0], abs=0.01) == 1 / 25

    def test_sack_rate_computation(self):
        """sack_rate = sacks / (attempts + sacks)."""
        df = _make_player_games(n_weeks=5, attempts=30, sacks=2)
        _compute_features(df)
        week3 = df[df["week"] == 3]
        # sacks=4, dropbacks=60+4=64, rate = 4/64 = 0.0625
        assert pytest.approx(week3["sack_rate_L3"].iloc[0], abs=0.01) == 4 / 64

    def test_rushing_share_computation(self):
        """qb_rushing_share = rush_yds / (pass_yds + rush_yds)."""
        df = _make_player_games(n_weeks=5, passing_yards=300, rushing_yards=30)
        _compute_features(df)
        week3 = df[df["week"] == 3]
        # 60 / 660 = 0.0909
        assert pytest.approx(week3["qb_rushing_share_L3"].iloc[0], abs=0.01) == 60 / 660

    def test_short_debut_season_still_counts_toward_veteran_history(self):
        train = _make_player_games("starter", 2022, 7)
        full = pd.concat([train, _make_player_games("backup", 2023, 1)], ignore_index=True)
        val = _make_player_games("backup", 2024, 2)
        test = _make_player_games("rookie", 2025, 1)
        _, val, test = add_specific_features(train, val, test, full_train=full)
        assert val.rookie_early.tolist() == [0.0, 0.0]
        assert val.season_starts_to_date.tolist() == [0.0, 1.0]
        assert test.rookie_early.tolist() == [1.0]

    def test_observed_debut_before_window_is_preserved(self):
        train = _make_player_games("starter", 2022, 7).assign(history_debut=True)
        val = _make_player_games("returning", 2023, 2).assign(history_debut=False)
        test = _make_player_games("rookie", 2024, 1).assign(history_debut=True)
        train, val, test = add_specific_features(train, val, test)
        assert train.rookie_early.sum() == 3.0
        assert val.rookie_early.sum() == 0.0
        assert test.rookie_early.sum() == 1.0

    def test_rookie_phase_features_are_split_aware(self):
        train = pd.concat(
            [
                _make_player_games(player_id="VET", season=2022, n_weeks=4),
                _make_player_games(player_id="ROOK_TRAIN", season=2023, n_weeks=4),
            ],
            ignore_index=True,
        )
        val = _make_player_games(player_id="ROOK_VAL", season=2024, n_weeks=4)
        test = pd.concat(
            [
                _make_player_games(player_id="VET", season=2025, n_weeks=2),
                _make_player_games(player_id="ROOK_TEST", season=2025, n_weeks=4),
            ],
            ignore_index=True,
        )

        train, val, test = add_specific_features(train, val, test)

        # First data season is ambiguous; do not label 2022 rows as rookies.
        assert train.loc[train["player_id"].eq("VET"), "is_rookie"].eq(0.0).all()
        assert test.loc[test["player_id"].eq("VET"), "is_rookie"].eq(0.0).all()

        train_rook = train[train["player_id"].eq("ROOK_TRAIN")].sort_values("week")
        assert train_rook["is_rookie"].tolist() == [1.0, 1.0, 1.0, 1.0]
        assert train_rook["rookie_early"].tolist() == [1.0, 1.0, 1.0, 0.0]
        # season_starts_to_date = count of prior in-season games (week 1 -> 0),
        # leakage-safe and independent of the rookie label.
        assert train_rook["season_starts_to_date"].tolist() == [0.0, 1.0, 2.0, 3.0]

        test_rook = test[test["player_id"].eq("ROOK_TEST")].sort_values("week")
        assert test_rook["is_rookie"].tolist() == [1.0, 1.0, 1.0, 1.0]
        assert test_rook["rookie_early"].tolist() == [1.0, 1.0, 1.0, 0.0]
        assert test_rook["season_starts_to_date"].tolist() == [0.0, 1.0, 2.0, 3.0]

        # season_starts_to_date resets each season: VET has 4 games in 2022
        # (train) and 2 in 2025 (test); the counter restarts at 0 in 2025 even
        # across the train/test split boundary.
        vet_train = train[train["player_id"].eq("VET")].sort_values("week")
        assert vet_train["season_starts_to_date"].tolist() == [0.0, 1.0, 2.0, 3.0]
        vet_test = test[test["player_id"].eq("VET")].sort_values("week")
        assert vet_test["season_starts_to_date"].tolist() == [0.0, 1.0]
