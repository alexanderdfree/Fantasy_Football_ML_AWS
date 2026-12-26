"""Tests for src.te.targets — compute_targets emits 4 raw-stat columns."""

import pytest

from src.te.config import POSITION_CONFIG
from src.te.targets import compute_targets
from tests.shared.position_fixtures import (
    check_fumble_sources,
    check_missing_targets,
    check_target_schema,
)
from tests.te.conftest import _build_te_row as _make_row

pytestmark = pytest.mark.unit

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
        pytest.param({"receiving_yards": 87}, id="receiving_yards"),
        pytest.param({"receptions": 6}, id="receptions"),
        pytest.param({"receptions": 8, "receiving_yards": 120, "receiving_tds": 2}, id="big-game"),
    ],
)
def test_raw_stats_preserved(stats):
    result = compute_targets(_make_row(**stats))
    for name, value in stats.items():
        if name in TARGETS:
            assert result[name].iat[0] == pytest.approx(value), name


# ---------------------------------------------------------------------------
# TE-specific tests
# ---------------------------------------------------------------------------


class TestComputeTETargets:
    def test_zero_catch_game(self):
        """TE with 0 catches on blocking-heavy game."""
        df = _make_row(
            receptions=0, receiving_yards=0, receiving_tds=0, rushing_tds=0, rushing_yards=0
        )
        result = compute_targets(df)
        assert result["receiving_tds"].iloc[0] == 0
        assert result["receiving_yards"].iloc[0] == 0
        assert result["receptions"].iloc[0] == 0

    def test_aggregator_reproduces_te_fantasy_points(self):
        """Aggregating the 4 raw targets to fantasy points should match the
        TE-only slice of fantasy_points (no passing/rushing contributions)."""
        from src.shared.aggregate_targets import predictions_to_fantasy_points

        df = _make_row(receptions=6, receiving_yards=60, receiving_tds=1)
        result = compute_targets(df)
        preds = {
            t: result[t].values
            for t in ("receiving_tds", "receiving_yards", "receptions", "fumbles_lost")
        }
        total = predictions_to_fantasy_points("TE", preds, "ppr")
        # 6 rec × 1 + 60 yds × 0.1 + 1 TD × 6 = 18
        assert pytest.approx(total[0]) == 18.0

    def test_decomposition_discrepancy_emits_warning(self, capsys):
        """Rows whose ``fantasy_points`` cannot be reconstructed from the raw
        stats (data corruption upstream) should print a WARNING line."""
        # Why: pin fantasy_points to a value the 4 raw targets can't sum to;
        # _make_row's default stats reconstruct to 15.5 PPR pts
        # (4 rec*1 + 55 yds*0.1 + 1 TD*6), far from 99.0.
        df = _make_row(fantasy_points=99.0)
        compute_targets(df)
        assert "target decomposition discrepancy" in capsys.readouterr().out

    def test_no_spurious_warning_on_2pt_conversion_row(self, capsys):
        """Canonical fantasy_points excludes unmodeled two-point conversions."""
        df = _make_row(receiving_2pt_conversions=1)
        compute_targets(df)
        assert "target decomposition discrepancy" not in capsys.readouterr().out
