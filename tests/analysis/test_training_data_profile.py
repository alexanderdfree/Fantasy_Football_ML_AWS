"""Profile warnings must describe the inspected splits, including schema differences."""

import pandas as pd
import pytest

from src.analysis import analysis_training_data_profile as profile


@pytest.mark.unit
@pytest.mark.parametrize("with_gaps", [False, True])
def test_profile_reports_observed_coverage(tmp_path, monkeypatch, with_gaps):
    monkeypatch.setattr(profile, "SPLITS_DIR", tmp_path)
    for season, name in enumerate(("train", "val", "test"), 2026):
        frame = pd.DataFrame(
            {
                "player_id": ["q", "r", "w", "t", "k"],
                "position": ["QB", "RB", "WR", "TE", "K"],
                "season": season,
                "season_type": "REG",
                "week": 1,
                "fantasy_points": [1, 2, 3, 4, 100],
                "passing_yards": [10, 0, 0, 0, 0],
                "stable": [1.0, None, None, None, None],
            }
        )
        if with_gaps:
            frame["empty"] = None
            frame["partial"] = frame["stable"] if name == "test" else None
            frame["vanished"] = None if name == "test" else 1
            if name == "test":
                frame["new"] = 1
                frame = frame.drop(columns="passing_yards")
        frame.to_parquet(tmp_path / f"{name}.parquet")

    report = profile.build_profile()
    assert "| `fantasy_points` | all | 2.50 | 2.50 | 2.50 |" in report
    assert "| train | 2026 | 5 |" in report
    assert "K rows are inconsistent" not in report
    assert "`snap_pct`" not in report
    assert "63 fully-empty" not in report
    assert "56 columns" not in report
    if with_gaps:
        assert "Missing from train (1): `new`" in report
        assert "Missing from test (1): `passing_yards`" in report
        assert "| `passing_yards` | QB | 10.00 | 10.00 | unavailable |" in report
        assert "All-null across all splits: `empty` |" in report
        assert "Observations only in test: `partial` |" in report
        assert "Availability drift (1 cols)" in report
        assert "| `vanished` | 0% | 0% | 100% |" in report
    else:
        assert "| MED |" not in report
        assert "All-null in every split: 0." in report
        assert "Shared columns with values only in test: 0." in report
        assert "Availability drift" not in report
