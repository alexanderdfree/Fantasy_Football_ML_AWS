"""A prospective forecast is one entire pregame publication for each team."""

import copy
import hashlib
import json

import pandas as pd
import pytest

from src.analysis import forecast_cutoffs as cutoffs
from src.artifacts.forecast_archive import SCHEMA_VERSION, SOURCE_CLOCKS, policy_id
from src.contracts.api import POSITIONS, SERVED_MODEL
from src.shared.comparison_scoring import scoring_components
from src.shared.comparison_truth import SOURCE_AVAILABLE
from src.shared.evaluation_cohorts import REFERENCE_VERSION

pytestmark = pytest.mark.unit

KICKOFF = pd.Timestamp("2027-09-12T17:00:00Z")


def _snapshot(minutes=60, *, pos="WR", players=("a", "b"), adjustment=0):
    served = SERVED_MODEL[pos]
    models = {
        pos: {
            "fit_through": 2025,
            "validation_through": 2026,
            "served_model": served,
            "bundle_ids": {served: "bundle-id"},
            "inference_id": "live-model-code",
        }
    }
    stamp = (KICKOFF - pd.Timedelta(minutes=minutes)).isoformat()
    good = dict.fromkeys(scoring_components(pos), 1.0)
    bad = {**good, scoring_components(pos)[0]: 10.0}
    if pos == "DST":
        good["points_allowed"] = 51
    if pos == "WR":
        good["receptions"] += adjustment
    return {
        "schema_version": SCHEMA_VERSION,
        "policy_id": policy_id(models),
        "models": models,
        "season": 2027,
        "week": 1,
        "evidence_kind": "observed_live_snapshot",
        "observed_at": stamp,
        "source_observed_at": dict.fromkeys(SOURCE_CLOCKS, stamp),
        "data_release": "dataset",
        "reference_version": REFERENCE_VERSION,
        "forecast_available_at": stamp,
        "games": [{"team": "SEA", "kickoff": KICKOFF.isoformat()}],
        "forecast": {
            "available": True,
            "season": 2027,
            "week": 1,
            "generated_at": stamp,
            "code_revision": "commit",
            "input_signature": f"input-{minutes}",
            "scoring": {
                "ppr": [
                    {"team": "SEA", "player_id": pid, "position": pos, f"{served}_pred": 5}
                    for pid in players
                ]
            },
        },
        "players": [
            {
                "team": "SEA",
                "player_id": pid,
                "position": pos,
                "eligible": True,
                "weekly_depth_starters": True,
                "weekly_reference_top24": True,
                "elite_top24": None,
                "stats": {served: good, "nflcom": good, "rotowire": bad, "espn": bad},
            }
            for pid in players
        ],
    }


def _truth(pos="WR", players=("a", "b")):
    return pd.DataFrame(
        [
            {
                "player_id": pid,
                "position": pos,
                "team": "SEA",
                "week": 1,
                "season": 2027,
                "season_type": "REG",
                "played": True,
                "kickoff": KICKOFF,
                **dict.fromkeys(scoring_components(pos), 1.0),
                "points_allowed": 0,
                "fantasy_points": 10000,
            }
            for pid in players
        ]
    )


def _evaluate(*snapshots, truth=None):
    return cutoffs.evaluate_cutoffs(
        snapshots,
        _truth() if truth is None else truth,
        season=2027,
        policy_id=snapshots[0]["policy_id"],
    )["horizons"]


@pytest.mark.parametrize("position", ["K", "DST"])
def test_missed_teams_have_known_starter_membership(position):
    report = _evaluate(_snapshot(pos=position, players=("a",)), truth=_truth(position))
    for label, missed in (("latest", 1), ("24h", 2)):
        block = report[label]["positions"][position]
        assert block["coverage"]["missed_playing_starters"] == missed
        assert block["coverage"]["unknown_starter_status_played"] == 0
        assert block["cohorts"]["weekly_depth_starters"]["played"] == 2


@pytest.mark.parametrize("position", POSITIONS)
def test_served_only_verdict_and_matched_component_truth_all_positions(position):
    block = _evaluate(_snapshot(pos=position), truth=_truth(position))["latest"]["positions"][
        position
    ]
    assert block["status"] == "available"
    cohort = block["cohorts"]["weekly_depth_starters"]
    assert cohort["served_only"]["rmse"] == 0
    assert cohort["comparison"]["served_gap"]["model"] == SERVED_MODEL[position]
    assert cohort["comparison"]["served_gap"]["winner"] == "models"
    assert "nflcom" not in cohort["source_n"]
    assert ("rotowire" in cohort["source_n"]) == (position != "K")
    assert block["cohorts"]["elite_top24"]["unknown_membership"] == 2
    ref = block["cohorts"]["weekly_reference_top24"]["comparison"]
    assert ref["n"] == 2
    assert ref["served_gap"]["status"] == "not_applicable"
    assert "winner" not in ref["served_gap"]


def test_same_team_replaced_as_a_whole_boundary_times_and_temporal_order():
    early = _snapshot(48 * 60, adjustment=3)
    day = _snapshot(24 * 60, adjustment=2)
    inactive = _snapshot(90, players=["b"], adjustment=1)
    last = _snapshot(1, players=["b"])
    result = _evaluate(day, _snapshot(0), early, last, _snapshot(-120), inactive)
    for label, count, error in (("48h", 2, 3), ("24h", 2, 2), ("90m", 1, 1), ("latest", 1, 0)):
        block = result[label]["positions"]["WR"]
        assert block["coverage"]["played_without_forecast"] == 2 - count
        assert block["cohorts"]["all"]["served_only"]["n"] == count
        assert block["cohorts"]["all"]["served_only"]["mae"] == error


@pytest.mark.parametrize(
    "field", ["generated_at", "forecast_available_at", "observed_at", "experts"]
)
def test_latest_input_timestamp_bounds_eligibility(field):
    snap = _snapshot(60 * 49)
    target = {"generated_at": snap["forecast"], "experts": snap["source_observed_at"]}.get(
        field, snap
    )
    target[field] = (KICKOFF - pd.Timedelta(hours=2)).isoformat()
    result = _evaluate(snap)
    assert result["24h"]["team_weeks_observed"] == 0
    assert result["24h"]["missing_team_weeks"] == [(1, "SEA")]
    assert result["90m"]["team_weeks_observed"] == 1


def test_game_relative_cutoff_differs_by_team():
    snap, truth = _snapshot(15), _truth()
    second = KICKOFF + pd.Timedelta(days=2)
    truth.loc[1, ["team", "kickoff"]] = ["LAR", second]
    snap["players"][1]["team"] = "LAR"
    snap["forecast"]["scoring"]["ppr"][1]["team"] = "LAR"
    snap["games"].append({"team": "LAR", "kickoff": second.isoformat()})
    result = _evaluate(snap, truth=truth)
    assert result["48h"]["missing_team_weeks"] == [(1, "SEA")]
    assert result["latest"]["team_weeks_observed"] == 2


def test_withdrawn_public_score_and_stale_reference_do_not_use_private_values():
    snap = _snapshot()
    snap["forecast"]["scoring"]["ppr"][0]["lgbm_pred"] = None
    snap["reference_version"] = "obsolete"
    report = _evaluate(snap)["latest"]["positions"]["WR"]
    assert report["coverage"]["missed_playing_starters"] == 1
    assert report["cohorts"]["all"]["served_only"]["n"] == 1
    assert report["cohorts"]["weekly_reference_top24"]["unknown_membership"] == 2
    assert report["cohorts"]["weekly_reference_top24"]["comparison"]["n"] == 0


def test_missing_expert_components_and_placeholders_never_change_the_comparison_pool():
    snap = _snapshot()
    snap["players"][0]["stats"]["espn"] = dict.fromkeys(scoring_components("WR"), 0.0)
    snap["players"][1]["stats"]["rotowire"] = {"receptions": 1}
    block = _evaluate(snap)["latest"]["positions"]["WR"]["cohorts"]["all"]
    assert block["source_n"] == {"lgbm": 2, "rotowire": 1, "espn": 1}
    assert block["served_only"]["n"] == 2
    assert block["comparison"]["status"] == "unavailable"
    assert block["comparison"]["n"] == 0


def test_missed_starters_nonparticipants_unknowns_and_missing_truth_are_separate():
    snap = _snapshot(players=list("abcdef"))
    snap["players"][0]["eligible"] = False
    truth = _truth(players=list("abcde"))
    truth.loc[1, "played"] = False
    truth.loc[2, "fumbles_lost"] = None
    truth[SOURCE_AVAILABLE] = True
    truth.loc[3, SOURCE_AVAILABLE] = False
    post = truth.iloc[[0]].assign(season_type="POST")
    frame = pd.concat([truth, post], ignore_index=True)
    result = _evaluate(snap, truth=frame)["latest"]["positions"]["WR"]
    assert result["coverage"] == {
        "played": 4,
        "missed_playing_starters": 1,
        "played_without_forecast": 1,
        "forecast_nonparticipants": 1,
        "forecast_unknown_participation": 1,
        "unknown_starter_status_played": 0,
        "played_missing_components": 2,
    }
    assert result["cohorts"]["all"]["served_only"]["n"] == 1


@pytest.mark.parametrize(
    "error", ["replay", "kickoff", "identity", "cutoff", "timestamp", "player", "model"]
)
def test_rejects_invalid_or_inconsistent_archive(error):
    snap = _snapshot()
    if error == "replay":
        snap["evidence_kind"] = "local_snapshot"
    if error == "kickoff":
        snap["games"][0]["kickoff"] = "2027-09-12T19:00:00Z"
    if error == "identity":
        snap["policy_id"] = "other"
    if error == "cutoff":
        snap["models"]["WR"]["fit_through"] = 2027
        snap["policy_id"] = policy_id(snap["models"])
    if error == "timestamp":
        snap["observed_at"] = "2027-09-11"
    if error == "player":
        snap["players"].append(copy.deepcopy(snap["players"][0]))
    if error == "model":
        snap["models"]["WR"]["bundle_ids"] = {}
        snap["policy_id"] = policy_id(snap["models"])
    with pytest.raises(ValueError):
        _evaluate(snap)


@pytest.mark.parametrize(
    "missing", ["roster", "depth", "inference_id", "code_revision", "data_release"]
)
def test_missing_provenance_and_source_clocks_are_not_live_evidence(missing):
    snap = _snapshot()
    if missing in SOURCE_CLOCKS:
        del snap["source_observed_at"][missing]
    elif missing == "inference_id":
        del snap["models"]["WR"][missing]
        snap["policy_id"] = policy_id(snap["models"])
    elif missing == "code_revision":
        del snap["forecast"][missing]
    else:
        del snap[missing]
    with pytest.raises(ValueError):
        _evaluate(snap)


def test_pin_and_validate_live_archive_cli(tmp_path):
    directory = tmp_path / "archive"
    directory.mkdir()
    truth = tmp_path / "truth.parquet"
    output = tmp_path / "report.json"
    _truth().to_parquet(truth)
    snap = _snapshot(90)
    body = json.dumps(snap).encode()
    path = directory / (hashlib.sha256(body).hexdigest() + ".json")
    path.write_bytes(body)
    args = [
        "--archive-dir",
        str(directory),
        "--season",
        "2027",
        "--policy-id",
        snap["policy_id"],
        "--actuals",
        str(truth),
        "--output",
        str(output),
    ]
    cutoffs.main(args)
    report = json.loads(output.read_text())
    assert report["weeks_in_truth"] == [1]
    assert report["horizons"]["90m"]["publications"][0]["input_signature"] == "input-90"
    assert report["horizons"]["90m"]["publications"][0]["archive_sha256"] == path.stem
    path.write_bytes(b"{}")
    with pytest.raises(ValueError, match="hash"):
        cutoffs.main(args)


def test_real_capture_to_cutoff_evaluation_with_stubbed_publication(tmp_path, monkeypatch):
    from src.artifacts import forecast_archive
    from src.prediction.forecast_evidence import capture

    class Storage:
        def put_object(self, *, Key, Body, **kwargs):
            (tmp_path / Key.split("/")[-1]).write_bytes(Body)

    class Clock:
        @staticmethod
        def now(_tz):
            return KICKOFF - pd.Timedelta(minutes=91)

    snap = _snapshot(minutes=100)
    monkeypatch.setenv("FF_DATA_RELEASE", snap["data_release"])
    forecast = dict(snap["forecast"], positions=["WR"])
    results = _truth().rename(columns={"team": "recent_team"})
    for target in scoring_components("WR"):
        results[f"pred_lgbm_{target}"] = results[target]
    metadata = {
        "WR": {
            "lgbm": {
                "bundle_id": "wr-lgbm",
                "provenance": {"fit_through": 2025, "validation_through": 2026},
            }
        }
    }
    evidence = capture(
        forecast,
        results,
        slate=pd.DataFrame(
            [dict(recent_team="SEA", opponent_team="LAR", kickoff=KICKOFF.isoformat())]
        ),
        roster=results,
        live_depth={("SEA", "WR", "a"): 1, ("SEA", "WR", "b"): 2},
        history=None,
        special=None,
        experts={"rotowire": results},
        model_metadata=metadata,
        source_times=snap["source_observed_at"],
    )
    monkeypatch.setattr(forecast_archive, "datetime", Clock)
    forecast_archive.archive_publication(evidence, bucket="test", s3=Storage())
    report = cutoffs.evaluate_cutoffs(
        cutoffs.load_snapshots(tmp_path), _truth(), season=2027, policy_id=evidence["policy_id"]
    )
    assert report["horizons"]["24h"]["team_weeks_observed"] == 0
    grade = report["horizons"]["90m"]["positions"]["WR"]["cohorts"]["weekly_depth_starters"]
    assert grade["served_only"]["n"] == 1
    assert grade["served_only"]["mae"] == 0
    assert grade["source_n"] == {"lgbm": 1, "rotowire": 1, "espn": 0}
    assert grade["comparison"]["status"] == "unavailable"
