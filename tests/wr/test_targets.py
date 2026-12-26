"""Tests for src.wr.targets - compute_targets (raw-stat targets)."""

import pytest

from src.wr.config import POSITION_CONFIG
from src.wr.targets import compute_targets
from tests.shared.position_fixtures import (
    check_fumble_sources,
    check_missing_targets,
    check_target_schema,
)
from tests.wr.conftest import _build_wr_row as _make_row

TARGETS = POSITION_CONFIG.targets


@pytest.mark.unit
def test_target_schema_and_input_preservation():
    check_target_schema(compute_targets, _make_row(), TARGETS)


@pytest.mark.unit
def test_missing_stats():
    columns = (
        "receiving_yards",
        "rushing_yards",
        "receptions",
        "targets",
        "receiving_tds",
        "rushing_tds",
        "sack_fumbles_lost",
        "rushing_fumbles_lost",
        "receiving_fumbles_lost",
        "passing_yards",
        "passing_tds",
        "interceptions",
        "passing_2pt_conversions",
        "rushing_2pt_conversions",
        "receiving_2pt_conversions",
    )
    expected = dict.fromkeys(TARGETS, 0.0)
    check_missing_targets(compute_targets, columns, expected)


@pytest.mark.unit
def test_fumbles_lost():
    check_fumble_sources(compute_targets, _make_row)


@pytest.mark.unit
@pytest.mark.parametrize(
    "stats",
    [
        pytest.param({"receiving_tds": 2}, id="receiving_tds"),
        pytest.param({"receiving_yards": 95}, id="receiving_yards"),
        pytest.param({"receptions": 7}, id="receptions"),
        pytest.param(
            {
                "receptions": 10,
                "receiving_yards": 150,
                "receiving_tds": 2,
                "rushing_yards": 0,
                "rushing_tds": 0,
            },
            id="big-game",
        ),
    ],
)
def test_raw_stats_preserved(stats):
    result = compute_targets(_make_row(**stats))
    for name, value in stats.items():
        if name in TARGETS:
            assert result[name].iat[0] == pytest.approx(value), name


# ---------------------------------------------------------------------------
# WR-specific tests — zero game smoke
# ---------------------------------------------------------------------------


@pytest.mark.unit
class TestComputeWRTargets:
    def test_zero_game(self):
        df = _make_row(
            receptions=0,
            receiving_yards=0,
            receiving_tds=0,
            rushing_tds=0,
            rushing_yards=0,
        )
        result = compute_targets(df)
        assert result["receiving_tds"].iloc[0] == 0.0
        assert result["receiving_yards"].iloc[0] == 0.0
        assert result["receptions"].iloc[0] == 0.0
        assert result["fumbles_lost"].iloc[0] == 0.0

    def test_decomposition_allows_trick_play_passing(self, capsys):
        df = _make_row(passing_yards=25, passing_tds=1, interceptions=1)
        compute_targets(df)
        assert "target decomposition discrepancy" not in capsys.readouterr().out

    def test_no_spurious_warning_on_2pt_conversion_row(self, capsys):
        """Canonical fantasy_points excludes unmodeled two-point conversions."""
        df = _make_row(receiving_2pt_conversions=1)
        compute_targets(df)
        assert "target decomposition discrepancy" not in capsys.readouterr().out

    def test_decomposition_still_warns_on_corrupt_fantasy_points(self, capsys):
        """Positive control: an inconsistent
        fantasy_points value must still trip the WARN."""
        df = _make_row(fantasy_points=999.0)
        compute_targets(df)
        assert "target decomposition discrepancy" in capsys.readouterr().out
