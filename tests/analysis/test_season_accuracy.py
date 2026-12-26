"""The tracker may grade only original production publications before kickoff."""

import io
import json
import math
from datetime import UTC, datetime, timedelta
from unittest.mock import Mock

import pandas as pd
import pytest
from botocore.exceptions import ClientError

from src.analysis import season_accuracy as tracker
from src.contracts.api import PREDICTION_FIELDS, SCORING_FORMATS

pytestmark = pytest.mark.unit
START = datetime(2026, 9, 13, 17, tzinfo=UTC)
DAY = timedelta(days=1)
KEY = "models/predictions_cache/upcoming_week.json"


def game(week=1, kickoff=START, home="SEA", away="NE", **overrides):
    return {
        "week": week,
        "season": 2026,
        "game_type": "REG",
        "completed": True,
        "game_id": f"2026_{week:02}_{away}_{home}",
        "kickoff": kickoff,
        "home_team": home,
        "away_team": away,
        **overrides,
    }


def player(pid, points, team="NE", opponent="SEA", home=0):
    return {
        "player_id": pid,
        "name": pid,
        "team": team,
        "opponent": opponent,
        "is_home": home,
        "actual": None,
        "position": "WR",
        **dict.fromkeys(PREDICTION_FIELDS, points),
    }


def publication(*players, when=START - DAY, week=1):
    return tracker.Publication(
        when,
        "nonpublic-id",
        "a" * 64,
        {
            "generated_at": when.isoformat(),
            "available": True,
            "no_actuals": True,
            "week": week,
            "season": 2026,
            "scoring": {fmt: [row.copy() for row in players] for fmt in SCORING_FORMATS},
        },
    )


def actuals(*rows):
    return pd.DataFrame(
        [
            dict(
                week=week,
                player_id=pid,
                team=team,
                position="WR",
                **dict.fromkeys(SCORING_FORMATS, value),
            )
            for week, pid, team, value in rows
        ],
        columns=["week", "player_id", "team", "position", *SCORING_FORMATS],
    )


def version(when, version_id, key=KEY):
    return {"LastModified": when, "VersionId": version_id, "Key": key}


def test_split_kickoffs_use_latest_whole_versions_and_one_read_per_snapshot():
    s3 = Mock()
    versions = {"early": START - DAY, "late": START, "after": START + DAY}
    pages = s3.get_paginator.return_value.paginate
    pages.return_value = [
        {"Versions": [version(versions[k], k) for k in ("after", "late")]},
        {
            "Versions": [
                version(START - timedelta(seconds=1), "different", KEY + ".other"),
                version(versions["early"], "early"),
            ]
        },
    ]

    def get(Bucket, Key, VersionId):
        assert (Bucket, Key) == ("archive", KEY)
        rows = (
            [player("withdrawn", 40), player("early", 5)]
            if VersionId == "early"
            else [player("late", 8)]
        )
        return {
            "LastModified": versions[VersionId],
            "VersionId": VersionId,
            "Body": io.BytesIO(
                json.dumps(publication(*rows, when=versions[VersionId]).data).encode()
            ),
        }

    s3.get_object.side_effect = get
    noon = START + timedelta(hours=2)
    snapshots = tracker.load_publications(s3, "archive", KEY, [START, noon, START + DAY])
    pages.assert_called_once_with(Bucket="archive", Prefix=KEY)
    assert s3.get_object.call_count == 2
    assert snapshots[START].version_id == "early"
    assert snapshots[noon] is snapshots[START + DAY]
    assert snapshots[noon].version_id == "late"
    snapshots[noon].data["roster_release_id"] = "b" * 64
    reports, rows = tracker.build_report(
        pd.DataFrame([game(kickoff=noon)]),
        actuals((1, "withdrawn", "NE", 40), (1, "late", "NE", 0)),
        snapshots,
        START + DAY,
    )
    assert rows.player_id.tolist() == ["late"]
    assert rows.forecast_roster_release.tolist() == ["b" * 64]
    assert reports["ppr"]["summary"]["ALL"]["models"]["ridge"]["mae"] == 8
    assert reports["ppr"]["weeks"][0]["games"][0]["sha256"] == snapshots[noon].sha256
    assert "version_id" not in json.dumps(reports)


def test_actuals_pin_season_rosters_independently_of_pregame_publication(monkeypatch):
    from src.artifacts import roster_release

    s3, frames = Mock(), {}
    release = "c" * 64
    load = Mock(return_value=(frames, {"season": 2026, "release_id": release}))
    monkeypatch.setattr(roster_release, "load_frames", load)
    monkeypatch.setenv("FF_ROSTER_MODE", "shadow")
    assert tracker._roster_inputs(s3, "archive") == (None, None)
    load.assert_not_called()
    monkeypatch.setenv("FF_ROSTER_MODE", "active")
    monkeypatch.setenv("FF_ROSTER_RELEASE", release)
    assert tracker._roster_inputs(s3, "archive") == (frames, release)
    load.assert_called_once_with(
        s3, "archive", release, names={"weekly_rosters", "seasonal_rosters", "crosswalk"}
    )
    load.return_value = frames, {"season": 2025, "release_id": release}
    with pytest.raises(ValueError, match="evaluation season"):
        tracker._roster_inputs(s3, "archive")


def test_deleted_ambiguous_or_unversioned_publications_are_not_reconstructed():
    s3 = Mock()
    s3.get_paginator.return_value.paginate.return_value = [
        {
            "Versions": [
                version(START - 2 * DAY, "null"),
                version(START, "one"),
                version(START, "two"),
            ],
            "DeleteMarkers": [version(START - DAY, "deleted")],
        }
    ]
    cutoffs = [START - 3 * DAY, START - DAY, START, START + DAY]
    assert tracker.load_publications(s3, "b", KEY, cutoffs) == {}
    s3.get_object.assert_not_called()


def test_rejects_changed_version_in_download_response():
    s3 = Mock()
    s3.get_paginator.return_value.paginate.return_value = [{"Versions": [version(START, "old")]}]
    s3.get_object.return_value = {
        "Body": io.BytesIO(b"{}"),
        "VersionId": "new",
        "LastModified": START,
    }
    with pytest.raises(ValueError, match="identity"):
        tracker.load_publications(s3, "b", KEY, [START + DAY])


def test_normalizes_offset_aware_generation_to_utc():
    pub = publication(player("a", 1))
    pub.data["generated_at"] = "2026-09-12T13:00:00-04:00"
    data, _ = tracker.build_report(
        pd.DataFrame([game()]), actuals((1, "a", "NE", 1)), {START: pub}, START + DAY
    )
    result = tracker.decode_report(json.dumps(data).encode())
    assert result["ppr"]["weeks"][0]["games"][0]["generated_at"] == "2026-09-12T17:00:00+00:00"


@pytest.mark.parametrize(
    "invalid",
    ["late", "generated", "source", "kickoff", "season", "week", "opponent", "side", "offseason"],
)
def test_publication_requires_both_clocks_and_exact_matchup(invalid):
    row = player(
        "p", 0, opponent="LA" if invalid == "opponent" else "SEA", home=int(invalid == "side")
    )
    pub = publication(row, when=START if invalid == "late" else START - DAY)
    pub.data.update(
        {
            "generated": {"generated_at": START.isoformat()},
            "source": {"inputs_fetched_at": START.isoformat()},
            "kickoff": {
                "source_status": {
                    "weather": [
                        {"game_id": game()["game_id"], "kickoff": (START - DAY).isoformat()}
                    ]
                }
            },
            "season": {"season": 2025},
            "week": {"week": 3},
            "offseason": {"available": False},
        }.get(invalid, {})
    )
    report, _ = tracker.build_report(
        pd.DataFrame([game()]), actuals((1, "p", "NE", 0)), {START: pub}, START + DAY
    )
    assert report["ppr"]["weeks"][0]["games"][0]["status"] == "no_publication"
    assert report["ppr"]["summary"]["ALL"]["models"]["nn"]["mae"] is None


def test_explicit_publication_schedule_requires_one_matching_game_before_both_kickoffs():
    event = game()
    row = pd.Series(event)
    pub = publication(player("p", 0))
    pub.data["games"] = [event]
    assert len(tracker._pregame_rows(row, pub)) == 1
    for entries in (
        [],
        [event, event],
        [game(home="BUF")],
        [game(game_id="wrong")],
        [game(kickoff=None)],
        [game(kickoff=START - DAY)],
        [game(away_team="NYJ")],
    ):
        pub.data["games"] = entries
        assert not tracker._pregame_rows(row, pub)


def test_common_rows_real_zero_pending_and_weighted_season_totals():
    schedule = pd.DataFrame(
        [
            game(),
            game(2, START + DAY),
            game(3, START + DAY * 2),
            game(4, START + 3 * DAY, completed=False),
            game(5, pd.NaT),
            game(6, START, game_type="POST"),
        ]
    )
    pubs = {
        START: publication(player("a", 0), player("b", 3), player("na", 4), player("dnp", 10)),
        START + DAY: publication(player("a", 9), week=2),
        START + 2 * DAY: publication(player("a", 12), week=3),
    }
    pubs[START].data["scoring"]["half_ppr"][2]["lgbm_pred"] = None
    pubs[START].data["scoring"]["standard"][0]["ridge_pred"] = 1
    results = actuals(
        (1, "a", "NE", 0),
        (1, "b", "NE", 6),
        (1, "na", "NE", 4),
        (1, "dnp", "SEA", 10),
        (2, "a", "NE", 0),
    )
    report, _ = tracker.build_report(schedule, results, pubs, START + 5 * DAY)
    assert tracker.decode_report(json.dumps(report).encode()) == report
    all_rows = report["ppr"]["summary"]["ALL"]
    assert (all_rows["n"], all_rows["projected"]) == (3, 6)
    assert all_rows["models"]["ridge"] == {"mae": 4.0, "rmse": round(math.sqrt(30), 4), "bias": 2.0}
    assert report["standard"]["summary"]["WR"]["models"]["ridge"]["mae"] == 4.3333
    assert report["half_ppr"]["summary"]["ALL"]["n"] == 3
    assert report["ppr"]["summary"]["K"]["models"]["ridge"]["mae"] is None
    assert [w["games"][0]["status"] for w in report["ppr"]["weeks"]] == [
        "graded",
        "graded",
        "pending_results",
        "scheduled",
        "unknown_kickoff",
    ]


def test_conditional_publication_preserves_last_good_games():
    # 32 teams with one bye apiece over 18 weeks, including NE at SEA in week 1.
    schedule = pd.DataFrame(
        [
            game(
                week, START + week * DAY, home=f"H{i}" if i else "SEA", away=f"A{i}" if i else "NE"
            )
            for week in range(1, 19)
            for i in range(16)
            if week != i + 2
        ]
    )
    pubs = {START + DAY: publication(player("a", 0), player("b", 1, team="A1", opponent="H1"))}
    data, _ = tracker.build_report(schedule, actuals((1, "a", "NE", 0)), pubs, START + 3 * DAY)
    body = json.dumps(data).encode()
    s3 = Mock()
    s3.get_object.side_effect = ClientError({"Error": {"Code": "NoSuchKey"}}, "GetObject")
    incomplete = json.loads(body)
    for report in incomplete.values():
        report["weeks"][-1]["games"].pop()
    with pytest.raises(ValueError, match="incomplete NFL schedule"):
        tracker.publish(s3, "bucket", "key", json.dumps(incomplete).encode())
    s3.put_object.assert_not_called()
    tracker.publish(s3, "bucket", "key", body)
    assert s3.put_object.call_args.kwargs["IfNoneMatch"] == "*"
    s3.get_object.side_effect = None
    for mode in ("changed", "pending", "partial", "older", "matchup", "good"):
        old = json.loads(body)
        for item in old.values():
            if mode != "older":
                item["as_of"] = START.isoformat()
            if mode == "changed":
                item["weeks"][0]["games"][0]["sha256"] = "b" * 64
            if mode == "pending":
                pending = item["weeks"][0]["games"][1]
                assert pending["status"] == "pending_results"
                pending["sha256"] = "c" * 64
            if mode == "matchup":
                item["weeks"][-1]["games"][0]["away_team"] = "other"
            if mode == "partial":
                # A game can remain graded despite the loss of all but one player.
                item["weeks"][0]["games"][0].update(n=20, projected=20)
                for groups in (item["summary"], item["weeks"][0]["by_position"]):
                    for position in ("WR", "ALL"):
                        groups[position].update(n=20, projected=21)
        s3.get_object.return_value = {
            "Body": io.BytesIO(json.dumps(old).encode()),
            "ETag": "previous",
        }
        s3.put_object.reset_mock()
        if mode == "good":
            tracker.publish(s3, "bucket", "key", body)
            assert s3.put_object.call_args.kwargs["IfMatch"] == "previous"
        else:
            with pytest.raises(ValueError):
                tracker.publish(s3, "bucket", "key", body)
            s3.put_object.assert_not_called()
