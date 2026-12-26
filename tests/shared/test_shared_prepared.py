"""CPU and NN branches share only exact, complete, verified prepared frames."""

import json
from pathlib import Path

import boto3
import numpy as np
import pandas as pd
import pytest

from src.batch.train import _branch_config
from src.orchestration.datasets import content_id
from src.shared import feature_cache, pipeline, shared_prepared
from tests._pipeline_e2e_utils import load_tiny_splits
from tests._skip_helpers import require_splits
from tests.training.test_result_store import MemoryS3


@pytest.fixture
def s3(monkeypatch):
    remote = MemoryS3()
    monkeypatch.setattr(boto3, "client", lambda *a, **kw: remote)
    monkeypatch.setenv("FF_BATCH_SHARED_PREPARED", "1")
    monkeypatch.setenv("FF_FEATURE_CACHE_DISABLE", "1")
    monkeypatch.setenv("AWS_BATCH_JOB_ID", "job")
    return remote


def _enable(monkeypatch, branch, position="RB", split="first", seed=42):
    plan = {"data_format": "data-release-v1", "seed": seed, "positions": [position]}
    monkeypatch.setenv("FF_BUILD_PLAN_ID", content_id(plan))
    shared_prepared.enable_handoff(
        plan=plan, bucket="training", position=position, branch=branch, split_run_id=split
    )


@pytest.mark.unit
def test_only_one_matching_verified_branch_can_take_handoff(monkeypatch, s3):
    for position in ("K", "DST"):
        _enable(monkeypatch, "cpu", position)
        assert shared_prepared.take_handoff(position, "cpu") is None
    _enable(monkeypatch, "full")
    assert shared_prepared.take_handoff("RB", "full") is None
    _enable(monkeypatch, "cpu")
    assert shared_prepared.take_handoff("RB", "nn") is None
    _enable(monkeypatch, "nn")
    assert shared_prepared.take_handoff("RB", "nn")
    assert shared_prepared.take_handoff("RB", "nn") is None
    monkeypatch.delenv("FF_BATCH_SHARED_PREPARED")
    _enable(monkeypatch, "nn")
    assert shared_prepared.take_handoff("RB", "nn") is None


@pytest.fixture
def prepare(s3, monkeypatch):
    raw = pd.DataFrame({"feature": [1.0, 2.0], "yards": [3, 4]}, index=[19, 7])
    cfg = {"get_feature_columns_fn": lambda: ["feature"], "targets": ["yards"]}
    calls = []

    def compute(position, recipe, *frames):
        calls.append(recipe["_artifact_branch"])
        values = [frame.copy() for frame in frames]
        values[0].attrs["preprocessing_state"] = {"clip": [-4.0, 4.0]}
        return pipeline._assemble_prepared_data(
            *values, ["feature"], ["yards"], feature_cache.cache_key(position, *frames, recipe)
        )

    monkeypatch.setattr(pipeline, "_prepare_position_data_uncached", compute)
    monkeypatch.setattr(feature_cache, "cache_key", lambda *a: "a" * 64)

    def run(branch, **kwargs):
        _enable(monkeypatch, branch, **kwargs)
        return pipeline._prepare_position_data(
            "RB", {**cfg, "_artifact_branch": branch}, raw, raw, raw
        )

    return run, calls


def _assert_parity(left, right):
    assert left.data_id == right.data_id and left.feature_columns == right.feature_columns
    for split in ("train", "val", "test"):
        original, restored = getattr(left, split), getattr(right, split)
        pd.testing.assert_frame_equal(original, restored, check_exact=True)
        assert original.attrs == restored.attrs
        np.testing.assert_array_equal(
            getattr(left, f"X_{split}"), getattr(right, f"X_{split}"), strict=True
        )
        for key, expected in getattr(left, f"y_{split}").items():
            actual = getattr(right, f"y_{split}")[key]
            np.testing.assert_array_equal(expected, actual, strict=True)
            assert actual.flags.writeable


@pytest.mark.unit
def test_one_shot_cache_handoff_handles_hit_miss_drift_and_corruption(
    prepare, s3, monkeypatch, capsys
):
    run, calls = prepare
    run("nn")  # No CPU job yet, no dependency or waiting.
    assert not s3.objects
    expected = run("cpu")
    assert len(s3.objects) == 1
    _assert_parity(expected, run("nn"))
    assert calls == ["nn", "cpu"]
    run("nn", split="different")
    run("nn", seed=123)
    with monkeypatch.context() as m:
        # The NN lookup sees an exact hit but a side input changes before use.
        values = iter(["a" * 64, "b" * 64, "b" * 64, "b" * 64])
        m.setattr(feature_cache, "cache_key", lambda *a: next(values))
        assert run("nn").data_id == "b" * 64
        assert json.loads(capsys.readouterr().out.splitlines()[-1])["result"] == "changed"
    s3.objects[next(iter(s3.objects))] = b"corrupt"
    run("nn")
    assert calls[2:] == ["nn"] * 4


@pytest.mark.unit
def test_verified_files_for_another_split_are_rejected_before_decoding(prepare, monkeypatch, s3):
    run, calls = prepare
    publish = shared_prepared.ResultStore.publish

    def offer_other_split(store, key, writer, *, source_run_id, identity):
        # Keep the expected object key and valid checksums but bind the manifest
        # to a different split. The generic store cannot detect this mix-up.
        publish(
            store,
            key,
            writer,
            source_run_id=source_run_id,
            identity={**identity, "split": "other"},
        )

    monkeypatch.setattr(shared_prepared.ResultStore, "publish", offer_other_split)
    expected = run("cpu")
    assert len(s3.objects) == 1
    monkeypatch.setattr(pd, "read_parquet", lambda *a, **kw: pytest.fail("decoded stale frames"))
    _assert_parity(expected, run("nn"))
    assert calls == ["cpu", "nn"]


@pytest.mark.unit
@pytest.mark.parametrize("change", ["attrs", "dtype", "extra", "order"])
def test_lossy_parquet_roundtrip_is_a_miss(prepare, monkeypatch, change):
    run, calls = prepare
    expected = run("cpu")
    read = pd.read_parquet

    def modified(*args, **kwargs):
        frame = read(*args, **kwargs)
        if change == "attrs":
            frame.attrs.pop("preprocessing_state", None)
        elif change == "dtype":
            frame["feature"] = frame["feature"].astype("float32")
        elif change == "extra":
            frame["unexpected"] = 0
        else:
            return frame.iloc[::-1]
        return frame

    monkeypatch.setattr(pd, "read_parquet", modified)
    _assert_parity(expected, run("nn"))
    assert calls == ["cpu", "nn"]


@pytest.mark.unit
def test_remote_errors_fall_back_but_compute_errors_propagate(prepare, monkeypatch):
    run, calls = prepare

    def fail(*args, **kwargs):
        raise OSError("unavailable")

    monkeypatch.setattr(boto3, "client", fail)
    _assert_parity(run("cpu"), run("nn"))
    assert calls == ["cpu", "nn"]
    monkeypatch.setattr(pipeline, "_prepare_position_data_uncached", fail)
    with pytest.raises(OSError, match="unavailable"):
        run("nn")


@pytest.mark.e2e
@pytest.mark.parametrize("position", ["QB", "RB", "WR", "TE"])
def test_real_split_preparation_parity(position, monkeypatch, s3):
    require_splits(Path(__file__).resolve().parents[2] / "data" / "splits")
    frames = load_tiny_splits(position)
    _enable(monkeypatch, "cpu", position)
    original = pipeline._prepare_position_data(position, _branch_config(position, "cpu"), *frames)
    assert len(s3.objects) == 1
    _enable(monkeypatch, "nn", position)
    monkeypatch.setattr(
        pipeline, "_prepare_position_data_uncached", lambda *a: pytest.fail("unexpected cache miss")
    )
    restored = pipeline._prepare_position_data(position, _branch_config(position, "nn"), *frames)
    _assert_parity(original, restored)
