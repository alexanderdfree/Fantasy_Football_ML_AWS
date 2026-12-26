"""Position-group indexing and shared vacancy totals during a refresh."""

import numpy as np
import pandas as pd
import pytest

from src.features.engineer import _build_inheritance_features

pytestmark = pytest.mark.unit


@pytest.mark.parametrize("unseen_status", ["ACT", "INA"])
def test_tied_winners_share_only_strictly_higher_vacancies(unseen_status):
    # The week-4 rows are interleaved with history, use duplicate index labels
    # and have deliberately misleading current/future targets.
    frame = pd.DataFrame(
        [
            ("a", 4, 0),
            ("out", 3, 10),
            ("b", 4, 17),
            ("a", 1, 8),
            ("tie", 2, 4),
            ("lower", 4, 50),
            ("b", 2, 4),
            ("unseen", 1, 6),
            ("a", 3, np.nan),
            ("out", 1, 8),
            ("lower", 1, 2),
            ("a", 5, 100),
        ],
        columns=["player_id", "week", "targets"],
        index=[7] * 12,
    ).assign(position="WR", season=2025, recent_team="KC")
    roster = pd.DataFrame(
        {
            "player_id": ["a", "b", "lower", "out", "tie", "unseen"],
            "status": ["ACT", "ACT", "ACT", "INA", "RES", unseen_status],
        }
    ).assign(position="WR", team="KC", season=2025, week=4)
    injuries = pd.DataFrame(
        [dict(gsis_id="out", position="WR", team="KC", season=2025, week=4, report_status="Out")]
    )

    actual = _build_inheritance_features(frame, injuries, roster)
    pd.testing.assert_frame_equal(actual[frame.columns], frame.reset_index(drop=True))
    week = actual.loc[actual.week.eq(4)]
    # The active nonparticipant wins alone. When inactive, he adds 6 to
    # the absent starter's 9. Duplicate reports count once, and 4 is not > 4.
    if unseen_status == "ACT":
        assert week.is_top_available.tolist() == [0.0, 0.0, 0.0]
        assert week.inherited_opportunity.tolist() == [0.0, 0.0, 0.0]
    else:
        assert week.is_top_available.tolist() == [1.0, 1.0, 0.0]
        assert week.inherited_opportunity.tolist() == [15.0, 15.0, 0.0]
