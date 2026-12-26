"""One roster release is the unit of publication, replay and recovery."""

import gzip
import io
import json
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq
import pytest
import yaml
from botocore.exceptions import ClientError

from src.analysis.season_accuracy import _roster_inputs
from src.artifacts import roster_release as storage
from src.prediction import publish_rosters as producer
from tests.artifacts.storage import MemoryS3

pytestmark = pytest.mark.unit
BUCKET = "fixture"


def snapshot(minutes=5):
    roster = pd.DataFrame(
        [
            {
                "espn_id": str(n),
                "player_id": None if n == 0 else f"gsis-{n}",
                "name": f"Player {n}",
                "team": f"T{n % 32}",
                "position": "WR",
                "status": "practiceSquad" if n == 0 else "offense",
                "inactive": None,
                "injury_status": None,
                "depth_rank": 1 if n else None,
                "birth_date": "1999-01-01",
                "modeled_roster_member": n != 0,
            }
            for n in range(64)
        ]
    )
    tables = {name: roster[["espn_id"]].copy() for name in storage.TABLES - {"transactions"}}
    tables["rosters"] = roster
    info = {
        "season": 2026,
        "week": 3,
        "as_of": (datetime.now(UTC) - timedelta(minutes=minutes)).isoformat(),
        "raw": {"teams": {"private_field": True}},
        "sources": {"roster": {"provider": "ESPN"}},
    }
    return tables, info


def stage(s3, minutes=5):
    return producer.stage_frames(s3, BUCKET, *snapshot(minutes))


def test_shadow_isolation_and_replay_after_a_trade(monkeypatch):
    s3 = MemoryS3()
    tables, info = snapshot()
    producer.stage_frames(s3, BUCKET, tables, info, shadow=True)
    assert all(key.startswith(storage.SHADOW + "/") for key in s3.writes)
    assert storage.current_manifest(s3, BUCKET) is None
    first = producer.stage_frames(s3, BUCKET, tables, info)
    assert storage.CURRENT not in s3.objects
    with pytest.raises(FileNotFoundError):
        storage.load_directory(s3, BUCKET)
    assert first == producer.stage_frames(s3, BUCKET, tables, info)
    storage.promote(s3, BUCKET, first)
    storage.promote(s3, BUCKET, first)
    assert s3.writes.count(storage.CURRENT) == 1
    data = storage.load_directory(s3, BUCKET)
    assert len(data["players"]) == 64
    player = data["players"][0]
    assert player["status"] == "practiceSquad" and player["player_id"] is None
    assert player["inactive"] is None and player["depth_rank"] is None
    assert set(player) == set(producer.PUBLIC_COLUMNS)
    raw = s3.objects[f"football/raw/espn/{first}.json.gz"]
    assert json.loads(gzip.decompress(raw)) == info["raw"]
    s3.reads.clear()
    assert storage.load_directory(s3, BUCKET, known_release=first) is None
    assert s3.reads == [storage.CURRENT]
    new_tables, new_info = snapshot(minutes=2)
    new_tables["rosters"].loc[1, "team"] = "T2"
    new_tables["rosters"].loc[4, "status"] = "suspended"
    second = producer.stage_frames(s3, BUCKET, new_tables, new_info)
    storage.promote(s3, BUCKET, second)
    current, meta = storage.load_frames(s3, BUCKET)
    assert meta["release_id"] == second
    assert storage.load_metadata(s3, BUCKET) == meta
    assert meta["missing_player_ids"] == 1
    assert "raw" not in meta
    assert current["transactions"].espn_id.tolist() == ["1", "4"]
    assert current["transactions"].previous_team.tolist() == ["T1", "T4"]
    assert current["rosters"].loc[1, "team"] == "T2"
    replay, _ = storage.load_frames(s3, BUCKET, first)
    assert replay["transactions"].empty
    assert replay["rosters"].loc[1, "team"] == "T1"
    monkeypatch.setenv("FF_ROSTER_MODE", "active")
    monkeypatch.setenv("FF_ROSTER_RELEASE", first)
    selected, selected_id = _roster_inputs(s3, BUCKET)
    assert selected_id == first
    assert set(selected) == {"weekly_rosters", "seasonal_rosters", "crosswalk"}


def test_athena_catalog_targets_only_the_selected_table_and_release():
    catalog = Path(__file__).resolve().parents[2] / "infra/aws/roster-catalog.yaml"
    resources = yaml.safe_load(catalog.read_text())["Resources"]
    tables, info = snapshot()
    tables["rosters"] = tables["rosters"].assign(season=2026, week=3)
    tables["players"] = tables["rosters"][
        ["espn_id", "player_id", "name", "position", "birth_date"]
    ]
    tables["player_ids"] = tables["players"][["espn_id", "player_id"]].dropna()
    s3 = MemoryS3()
    release_id = producer.stage_frames(s3, BUCKET, tables, info)
    for resource in resources.values():
        if resource["Type"] != "AWS::Glue::Table":
            continue
        table = resource["Properties"]["TableInput"]
        params = table["Parameters"]
        assert params["projection.release_id.type"] == "injected"
        location = params["storage.location.template"]["Fn::Sub"]
        key = location.removeprefix("s3://${ArtifactBucket}/").replace("${!release_id}", release_id)
        assert key == f"football/releases/{release_id}/{table['Name']}/"
        schema = pq.read_schema(io.BytesIO(s3.objects[key + "data.parquet"]))
        for col in table["StorageDescriptor"]["Columns"]:
            physical = str(schema.field(col["Name"]).type)
            assert {
                "string": "string",
                "large_string": "string",
                "int64": "bigint",
                "bool": "boolean",
                "double": "double",
            }[physical] == col["Type"]


@pytest.mark.parametrize("bad", ["missing_team", "duplicate_id", "duplicate_gsis", "blank_name"])
def test_invalid_directory_rejected_before_upload(bad):
    s3 = MemoryS3()
    tables, meta = snapshot()
    frame = tables["rosters"]
    if bad == "missing_team":
        tables["rosters"] = frame[frame.team != "T0"]
    elif bad == "duplicate_id":
        frame.loc[1, "espn_id"] = "2"
    elif bad == "duplicate_gsis":
        frame.loc[1, "player_id"] = "gsis-2"
    else:
        frame.loc[1, "name"] = " "
    with pytest.raises(ValueError, match="incomplete"):
        producer.stage_frames(s3, BUCKET, tables, meta)
    assert not s3.writes


def test_racing_refresh_cannot_advance_a_stale_change_log():
    s3 = MemoryS3()
    first = stage(s3)
    storage.promote(s3, BUCKET, first)
    winner, loser = stage(s3, 2), stage(s3, 1)

    def race(key, body):
        if key == storage.CURRENT:
            s3.before_put = lambda key, body: None
            storage.promote(s3, BUCKET, winner)

    s3.before_put = race
    with pytest.raises(ClientError, match="PreconditionFailed"):
        storage.promote(s3, BUCKET, loser)
    with pytest.raises(ValueError, match="superseded"):
        storage.promote(s3, BUCKET, loser)
    assert storage.current_manifest(s3, BUCKET)["release_id"] == winner


def test_bad_inputs_cannot_replace_or_contaminate_last_good():
    s3 = MemoryS3()
    first = stage(s3)
    storage.promote(s3, BUCKET, first)
    for minutes in (241, -6):
        with pytest.raises(ValueError, match="fresh"):
            storage.promote(s3, BUCKET, stage(s3, minutes))
    second = stage(s3, 2)
    s3.objects[f"football/releases/{second}/rosters/data.parquet"] = b"invalid"
    with pytest.raises(ValueError, match="checksum"):
        storage.promote(s3, BUCKET, second)
    assert storage.load_directory(s3, BUCKET)["release_id"] == first
    with pytest.raises(ValueError, match="checksum"):
        storage.load_frames(s3, BUCKET, second)
    s3.objects[f"football/releases/{first}/directory.json"] = b"[]"
    with pytest.raises(ValueError, match="checksum"):
        storage.load_directory(s3, BUCKET)
    with pytest.raises(ValueError, match="release ID"):
        storage.load_frames(s3, BUCKET, "../other")
    pointer = json.loads(s3.objects[storage.CURRENT])
    pointer["week"] = 9
    s3.objects[storage.CURRENT] = json.dumps(pointer).encode()
    with pytest.raises(ValueError, match="manifest"):
        storage.current_manifest(s3, BUCKET)


def test_cli_pins_only_published_release(monkeypatch, tmp_path):
    import boto3

    s3 = MemoryS3()
    env = tmp_path / "env"
    monkeypatch.setenv("GITHUB_ENV", str(env))
    monkeypatch.setenv("FF_MODEL_S3_BUCKET", BUCKET)
    monkeypatch.setattr(boto3, "client", lambda _: s3)
    monkeypatch.setattr(
        producer,
        "stage_current",
        lambda client, bucket, shadow: producer.stage_frames(
            client, bucket, *snapshot(), shadow=shadow
        ),
    )
    for mode in ("off", "shadow"):
        monkeypatch.setenv("FF_ROSTER_MODE", mode)
        producer.main()
        assert not env.exists() and storage.CURRENT not in s3.objects
    monkeypatch.setenv("FF_ROSTER_MODE", "active")
    producer.main()
    release_id = storage.current_manifest(s3, BUCKET)["release_id"]
    assert env.read_text().strip() == f"FF_ROSTER_RELEASE={release_id}"
