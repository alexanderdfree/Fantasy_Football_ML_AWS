"""Tests for src.rb.targets — compute_targets (raw-stat targets)."""

import pytest

from src.rb.config import POSITION_CONFIG
from src.rb.targets import compute_targets
from src.shared.aggregate_targets import predictions_to_fantasy_points
from tests.rb.conftest import _build_row as _make_row
from tests.shared.position_fixtures import (
    check_fumble_sources,
    check_missing_targets,
    check_target_schema,
)

TARGETS = POSITION_CONFIG.targets


@pytest.mark.unit
def test_target_schema_and_input_preservation():
    check_target_schema(compute_targets, _make_row(), TARGETS)


@pytest.mark.unit
def test_missing_stats():
    columns = (
        "rushing_yards",
        "receiving_yards",
        "receptions",
        "rushing_tds",
        "receiving_tds",
        "sack_fumbles_lost",
        "rushing_fumbles_lost",
        "receiving_fumbles_lost",
        "passing_yards",
        "passing_tds",
        "interceptions",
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
        pytest.param({"rushing_yards": 123}, id="rushing_yards"),
        pytest.param({"receiving_yards": 57}, id="receiving_yards"),
        pytest.param({"receptions": 7}, id="receptions"),
        pytest.param({"rushing_tds": 2}, id="rushing_tds"),
        pytest.param({"receiving_tds": 3}, id="receiving_tds"),
        pytest.param(
            {
                "rushing_yards": 300,
                "receiving_yards": 200,
                "receptions": 10,
                "rushing_tds": 4,
                "receiving_tds": 2,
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
# RB-specific tests — aggregator PPR sanity, nflverse drift warning
# ---------------------------------------------------------------------------


@pytest.mark.unit
class TestComputeRBTargets:
    def test_aggregator_matches_fantasy_points_check(self):
        """RB aggregator output matches manual raw-stat scoring (PPR).

        ``compute_targets`` keeps the aggregator value as a local variable
        (used only for the decomposition-discrepancy warning), so the test
        re-runs the same aggregator call on the row's raw-stat targets to
        confirm bit-equality with manual scoring.
        """
        df = _make_row(
            rushing_yards=80,
            receiving_yards=40,
            receptions=4,
            rushing_tds=1,
            receiving_tds=0,
            rushing_fumbles_lost=1,
        )
        result = compute_targets(df)
        preds = {t: result[t].to_numpy() for t in POSITION_CONFIG.targets}
        aggregator_value = predictions_to_fantasy_points("RB", preds, "ppr")
        expected = 80 * 0.1 + 40 * 0.1 + 4 * 1.0 + 1 * 6 + 0 * 6 + 1 * -2
        assert pytest.approx(aggregator_value[0]) == expected

    def test_nflverse_ppr_mismatch_warning(self, capsys):
        """If `fantasy_points_ppr` (nflverse) drifts from `fantasy_points` by
        more than 0.5 pt on any row, compute_targets prints an INFO line so
        the discrepancy is visible during pipeline runs."""
        df = _make_row(rushing_yards=80, receiving_yards=40, receptions=4, rushing_tds=1)
        df["fantasy_points_ppr"] = df["fantasy_points"] - 1.0
        compute_targets(df)
        captured = capsys.readouterr().out
        assert "differ from nflverse fantasy_points_ppr" in captured
