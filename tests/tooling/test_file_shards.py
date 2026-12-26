"""Unit tests for duration-balanced test file sharding and AST lane detection."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pytest

from tests import file_shards

pytestmark = pytest.mark.unit


def test_parse_shard_validates_bounds():
    assert file_shards.parse_shard("1/4") == (1, 4)
    assert file_shards.parse_shard("4/4") == (4, 4)
    for bad in ("0/4", "5/4", "1/0", "abc", "1/2/3"):
        with pytest.raises(argparse.ArgumentTypeError):
            file_shards.parse_shard(bad)


def test_filter_scope_partitions_positions_serving_and_shared():
    files = [
        "tests/qb/test_qb.py",
        "tests/rb/test_rb.py",
        "tests/serving/test_routes.py",
        "tests/test_app_api.py",
        "tests/test_client_fixture_generation.py",
        "tests/tooling/test_file_shards.py",
    ]
    assert file_shards.filter_scope(files, "qb") == ["tests/qb/test_qb.py"]
    assert file_shards.filter_scope(files, "serving") == [
        "tests/serving/test_routes.py",
        "tests/test_app_api.py",
        "tests/test_client_fixture_generation.py",
    ]
    assert file_shards.filter_scope(files, "shared") == [
        "tests/test_client_fixture_generation.py",
        "tests/tooling/test_file_shards.py",
    ]
    assert file_shards.filter_scope(files, "all") == files


def test_balanced_shards_distributes_heaviest_files_first():
    files = [f"tests/test_{i}.py" for i in range(6)]
    weights = {
        "tests/test_0.py": 10.0,
        "tests/test_1.py": 9.0,
        "tests/test_2.py": 8.0,
        "tests/test_3.py": 2.0,
        "tests/test_4.py": 1.0,
        "tests/test_5.py": 1.0,
    }
    shards, totals = file_shards.balanced_shards(files, weights, 3)
    assert len(shards) == 3
    assert sorted(name for shard in shards for name in shard) == sorted(files)
    assert max(totals) - min(totals) <= 2.5


def test_lane_files_detects_module_and_function_serial_markers(tmp_path: Path):
    (tmp_path / "tests").mkdir()
    (tmp_path / "tests/test_exclusive_mod.py").write_text(
        "import pytest\npytestmark = [pytest.mark.unit, pytest.mark.exclusive]\ndef test_a(): pass\n",
        encoding="utf-8",
    )
    (tmp_path / "tests/test_mixed.py").write_text(
        "import pytest\n@pytest.mark.deadline\ndef test_slow(): pass\ndef test_fast(): pass\n",
        encoding="utf-8",
    )
    (tmp_path / "tests/test_plain.py").write_text("def test_ok(): pass\n", encoding="utf-8")

    files = [
        "tests/test_exclusive_mod.py",
        "tests/test_mixed.py",
        "tests/test_plain.py",
    ]
    lanes = file_shards.lane_files(tmp_path, files)
    assert lanes.workers == {"tests/test_exclusive_mod.py"}
    assert lanes.deadline == {"tests/test_mixed.py"}
    assert lanes.serial_only == {"tests/test_exclusive_mod.py"}
    assert lanes.serial_shares["tests/test_exclusive_mod.py"] == 1.0
    assert lanes.serial_shares["tests/test_mixed.py"] == pytest.approx(0.5)

    parallel_w, serial_w = file_shards.split_lane_weights(
        {
            "tests/test_exclusive_mod.py": 6.0,
            "tests/test_mixed.py": 4.0,
            "tests/test_plain.py": 2.0,
        },
        lanes,
    )
    assert "tests/test_exclusive_mod.py" not in parallel_w
    assert parallel_w["tests/test_mixed.py"] == pytest.approx(2.0)
    assert parallel_w["tests/test_plain.py"] == pytest.approx(2.0)
    assert serial_w["tests/test_exclusive_mod.py"] == pytest.approx(6.0)
    assert serial_w["tests/test_mixed.py"] == pytest.approx(2.0)


def test_junit_timings_and_rolling_history_cache(tmp_path: Path):
    xml = tmp_path / "junit.xml"
    xml.write_text(
        '<?xml version="1.0" encoding="utf-8"?>\n'
        '<testsuite tests="3">\n'
        '  <testcase classname="tests.tooling.test_ok" name="test_1" time="1.25" />\n'
        '  <testcase classname="tests.tooling.test_ok" name="test_2" time="0.75" />\n'
        '  <testcase classname="tests.tooling.test_fail" name="test_bad" time="5.0">'
        '<failure message="boom" /></testcase>\n'
        "</testsuite>\n",
        encoding="utf-8",
    )
    clean, failed, parsed = file_shards.junit_report_timings([xml])
    assert parsed == {xml}
    assert clean == {"tests/tooling/test_ok.py": pytest.approx(2.0)}
    assert failed == {"tests/tooling/test_fail.py"}

    cache = tmp_path / "history.json"
    file_shards.update_history_cache(cache, {"tests/tooling/test_ok.py": 1.0})
    file_shards.update_history_cache(cache, {"tests/tooling/test_ok.py": 9.0})
    file_shards.update_history_cache(cache, {"tests/tooling/test_ok.py": 2.0})
    file_shards.update_history_cache(cache, {"tests/tooling/test_ok.py": 3.0})
    loaded = json.loads(cache.read_text(encoding="utf-8"))
    assert loaded["tests/tooling/test_ok.py"] == [9.0, 2.0, 3.0]
    merged = file_shards.overlay_history({"tests/tooling/test_ok.py": 0.5}, loaded)
    assert merged["tests/tooling/test_ok.py"] == pytest.approx(3.0)
