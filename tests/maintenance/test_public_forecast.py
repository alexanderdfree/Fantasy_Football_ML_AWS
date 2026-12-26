"""The public check uses independent clocks and a bounded propagation budget."""

from datetime import UTC, datetime, timedelta
from unittest.mock import Mock, call

import pytest

from src.maintenance import check_public

pytestmark = pytest.mark.unit
URL = "https://example.test"


def forecast(**changes):
    return {
        "available": True,
        "season": 2026,
        "week": 16,
        "generated_at": datetime.now(UTC).isoformat(),
        "input_signature": "new",
        "freshness": {"status": "fresh"},
        "scoring": {"ppr": [{"team": "DAL"}, {"team": "JAX"}]},
        **changes,
    }


def test_waits_for_exact_release_and_keeps_list_deadlines_separate():
    expected = forecast(gameday={"missing_inactive_teams": ["DAL"]})
    fetch = Mock(
        side_effect=[OSError("temporary"), dict(expected, input_signature="old"), expected]
    )
    sleep = Mock()
    assert (
        check_public.check(URL, expected=expected, fetch=fetch, sleep=sleep)
        == expected["generated_at"]
    )
    assert sleep.call_args_list == [call(30), call(30)]
    with pytest.raises(RuntimeError, match="Missing due inactive lists for DAL"):
        check_public.check(URL, fetch=lambda _: expected, sleep=sleep)


@pytest.mark.parametrize(
    "changes", [{"generated_at": "2026-01-01T00:00:00Z"}, {"roster_release_id": "old"}]
)
def test_never_accepts_an_older_publication_or_roster_release(changes):
    expected = forecast(roster_release_id="current")
    fetch = Mock(return_value=dict(expected, **changes))
    with pytest.raises(RuntimeError, match="has not installed"):
        check_public.check(URL, expected=expected, fetch=fetch, sleep=Mock())
    assert fetch.call_count == 6


def test_monitor_checks_legacy_feed_independently_of_producer():
    game = {"game_id": "2026_16_JAX_DAL"}
    payload = forecast(source_status={"weather": [game]})
    now = datetime.now(UTC)
    game["kickoff"] = (now + timedelta(minutes=75)).isoformat()
    with pytest.raises(RuntimeError, match="DAL, JAX"):
        check_public.check(URL, fetch=lambda _: payload, sleep=Mock())
    payload["sources"] = {"inactives": {"covered_teams": ["DAL", "JAX"]}}
    assert check_public.check(URL, fetch=lambda _: payload) == payload["generated_at"]
    game["kickoff"] = now.isoformat()
    with pytest.raises(RuntimeError, match="already|started"):
        check_public.check(URL, fetch=lambda _: payload, sleep=Mock())
    payload.update(scoring={"ppr": []}, gameday={"all_started": True})
    assert check_public.check(URL, fetch=lambda _: payload) == payload["generated_at"]


def test_monitor_distinguishes_missing_rows_stale_inputs_and_verified_offseason():
    old = (datetime.now(UTC) - timedelta(hours=6)).isoformat()
    for payload, message in [
        (forecast(inputs_fetched_at=old), "overdue"),
        (forecast(scoring={"ppr": []}), "no player rows"),
        (forecast(degraded_positions=["K"]), "degraded"),
    ]:
        with pytest.raises(RuntimeError, match=message):
            check_public.check(URL, fetch=Mock(return_value=payload), sleep=Mock())
    empty = {"available": False, "generated_at": old, "reason": "offseason"}
    assert check_public.check(URL, expected=empty, fetch=lambda _: empty) == old


@pytest.mark.parametrize(
    "url", ["", "http://example.test", URL + "/query", "https://user@example.test"]
)
def test_check_requires_a_public_https_origin(url):
    with pytest.raises(ValueError, match="HTTPS origin"):
        check_public.check(url, fetch=lambda _: pytest.fail("Unexpected network access"))
