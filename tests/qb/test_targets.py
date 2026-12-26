"""Tests for src.qb.targets — compute_targets (raw-stat migration)."""

import pytest

from src.qb.config import POSITION_CONFIG
from src.qb.targets import compute_targets
from tests.qb.conftest import _build_qb_row as _make_row
from tests.shared.position_fixtures import (
    check_fumble_sources,
    check_missing_targets,
    check_target_schema,
)

TARGET_COLS = POSITION_CONFIG.targets


@pytest.mark.unit
def test_target_schema_and_input_preservation():
    check_target_schema(compute_targets, _make_row(), TARGET_COLS)


@pytest.mark.unit
def test_missing_stats():
    columns = (
        "passing_yards",
        "rushing_yards",
        "receiving_yards",
        "receptions",
        "passing_tds",
        "rushing_tds",
        "receiving_tds",
        "interceptions",
        "sack_fumbles_lost",
        "rushing_fumbles_lost",
        "receiving_fumbles_lost",
        "passing_2pt_conversions",
        "rushing_2pt_conversions",
        "receiving_2pt_conversions",
    )
    expected = dict.fromkeys(TARGET_COLS, 0.0)
    check_missing_targets(compute_targets, columns, expected)


@pytest.mark.unit
def test_fumbles_lost():
    check_fumble_sources(compute_targets, _make_row)


@pytest.mark.unit
@pytest.mark.parametrize(
    "stats",
    [
        pytest.param({"passing_yards": 317}, id="passing_yards"),
        pytest.param({"rushing_yards": 42}, id="rushing_yards"),
        pytest.param({"passing_tds": 3}, id="passing_tds"),
        pytest.param({"rushing_tds": 2}, id="rushing_tds"),
        pytest.param({"interceptions": 2}, id="interceptions"),
        pytest.param(
            {
                "passing_yards": 500,
                "passing_tds": 5,
                "rushing_yards": 10,
                "rushing_tds": 0,
                "interceptions": 0,
            },
            id="big-game",
        ),
    ],
)
def test_raw_stats_preserved(stats):
    result = compute_targets(_make_row(**stats))
    for name, value in stats.items():
        if name in TARGET_COLS:
            assert result[name].iat[0] == pytest.approx(value), name


# ---------------------------------------------------------------------------
# QB-specific tests (sanity-check warnings, extra fumble variant, zero-stat)
# ---------------------------------------------------------------------------


@pytest.mark.unit
class TestComputeQBTargets:
    def test_fumbles_lost_rushing_only(self):
        df = _make_row(sack_fumbles_lost=0, rushing_fumbles_lost=1)
        result = compute_targets(df)
        assert result["fumbles_lost"].iloc[0] == 1

    def test_zero_stat_game(self):
        df = _make_row(
            passing_yards=0,
            rushing_yards=0,
            passing_tds=0,
            rushing_tds=0,
            interceptions=0,
        )
        result = compute_targets(df)
        for col in TARGET_COLS:
            assert result[col].iloc[0] == 0.0

    def test_sanity_check_no_warning_on_clean_input(self, capsys):
        """Aggregator on true targets should reproduce fantasy_points (ex-receiving)."""
        df = _make_row(
            passing_yards=275,
            passing_tds=2,
            rushing_yards=30,
            rushing_tds=1,
            interceptions=1,
        )
        _ = compute_targets(df)
        captured = capsys.readouterr()
        assert "discrepancy" not in captured.out

    def test_sanity_check_warns_on_inconsistent_fantasy_points(self, capsys):
        """If fantasy_points doesn't match the raw stats + receiving, warn."""
        df = _make_row(passing_yards=275, passing_tds=2, fantasy_points=999.0)
        _ = compute_targets(df)
        captured = capsys.readouterr()
        assert "discrepancy" in captured.out

    def test_no_spurious_warning_on_2pt_conversion_row(self, capsys):
        """Canonical fantasy_points excludes unmodeled two-point conversions."""
        df = _make_row(receiving_2pt_conversions=1)
        compute_targets(df)
        assert "target decomposition discrepancy" not in capsys.readouterr().out
