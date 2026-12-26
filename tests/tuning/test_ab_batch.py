"""Unit tests for src/tuning/ab_batch.py (Batch container entry for the A/B
harness).

No AWS, no pipeline runs — boto3 and run_cell are mocked; we assert the
checkpoint/resume contract (which cells run, what lands at which S3 key) and
the tune_nn env-flag dispatch route.
"""

from __future__ import annotations

import json
import os
import sys
from unittest.mock import MagicMock

import pytest

from src.tuning import ab_batch

pytestmark = pytest.mark.unit

SPEC = "src.tuning.ab_example"


def _fake_s3(existing_keys=()):
    """MagicMock S3 client whose list paginator reports ``existing_keys``."""
    s3 = MagicMock()
    page = {"Contents": [{"Key": k} for k in existing_keys]} if existing_keys else {}
    s3.get_paginator.return_value.paginate.return_value = [page]
    return s3


def _ok_result(cell, variant, metric_fn, *, data_dir):
    return {
        "position": cell.position,
        "variant": cell.variant,
        "seed": cell.seed,
        "label": cell.variant,
        "ok": True,
        "metrics": {"Ridge": {"mae": 1.0}},
        "ridge_mae": 1.0,
        "error": None,
    }


@pytest.fixture
def batch_env(monkeypatch):
    # run_batch_entry intentionally installs its process default. Register an
    # undo even when the key starts absent, so that default cannot leak into
    # unrelated tests sharing an xdist worker.
    monkeypatch.setenv("FF_FEATURE_CACHE_DISABLE", "")
    monkeypatch.delenv("FF_FEATURE_CACHE_DISABLE")
    monkeypatch.setenv("FF_TUNE_AB_SPEC", SPEC)
    monkeypatch.setenv("FF_AB_RUN_ID", "test-run")
    monkeypatch.setenv("S3_BUCKET", "test-bucket")
    monkeypatch.setenv("FF_AB_SEEDS", "42,123")
    monkeypatch.setenv("FF_AB_ONLY", "nn_dropout=0")
    monkeypatch.delenv("FF_AB_S3_PREFIX", raising=False)
    # Keep the entry hermetic: no S3 data pull, no real pipeline, fixed
    # provenance (the real one imports torch via cuda_graph_enabled).
    monkeypatch.setattr("src.tuning._execution.ensure_data_from_s3", lambda: None)
    monkeypatch.setattr(ab_batch, "_provenance", lambda: {"git_sha": "abc"})


def test_cell_result_key_shape():
    assert (
        ab_batch.cell_result_key("ab_runs", "r1", "TE-baseline-42")
        == "ab_runs/r1/cells/TE-baseline-42.json"
    )
    # Stray slashes on the prefix don't double up in the key.
    assert ab_batch.cell_result_key("/ab_runs/", "r1", "k") == "ab_runs/r1/cells/k.json"


def test_run_batch_entry_runs_grid_and_uploads(batch_env, monkeypatch):
    """--only keeps the baseline, seeds come from FF_AB_SEEDS, and every cell's
    JSON (with elapsed + provenance stamped) lands at cell_result_key."""
    ran = []

    def _run(cell, variant, metric_fn, *, data_dir):
        ran.append(cell.key)
        return _ok_result(cell, variant, metric_fn, data_dir=data_dir)

    monkeypatch.setattr("src.tuning.ab_harness.run_cell", _run)
    s3 = _fake_s3()
    monkeypatch.setattr("boto3.client", lambda *a, **k: s3)

    ab_batch.run_batch_entry("TE")

    # 2 variants (baseline + the --only one) x 2 seeds.
    assert ran == [
        "TE-baseline-42",
        "TE-baseline-123",
        "TE-nn_dropout=0-42",
        "TE-nn_dropout=0-123",
    ]
    assert s3.put_object.call_count == 4
    first = s3.put_object.call_args_list[0].kwargs
    assert first["Bucket"] == "test-bucket"
    assert first["Key"] == "ab_runs/test-run/cells/TE-baseline-42.json"
    body = json.loads(first["Body"])
    assert body["ok"] is True
    assert body["provenance"] == {"git_sha": "abc"}
    assert "elapsed_sec" in body


def test_batch_fixture_restores_cache_default_before_other_diagnostics(monkeypatch):
    from src.tuning import attn_knob_experiments as knobs

    monkeypatch.setenv("FF_FEATURE_CACHE_DISABLE", "")
    monkeypatch.delenv("FF_FEATURE_CACHE_DISABLE")
    with pytest.MonkeyPatch.context() as scoped:
        batch_env.__wrapped__(scoped)
        scoped.setattr("src.tuning.ab_harness.run_cell", _ok_result)
        scoped.setattr("boto3.client", lambda *a, **k: _fake_s3())
        ab_batch.run_batch_entry("TE")
        assert os.environ["FF_FEATURE_CACHE_DISABLE"] == "1"
    assert "FF_FEATURE_CACHE_DISABLE" not in os.environ
    seen = []
    monkeypatch.setattr(
        knobs, "_load_position", lambda position: ({}, lambda **kw: seen.append(kw))
    )
    knobs._prime_feature_cache("RB")
    assert len(seen) == 1 and seen[0]["config"]["train_attention_nn"] is False


def test_run_batch_entry_resume_skips_completed_cells(batch_env, monkeypatch):
    """A Spot-retry attempt must not re-run cells whose JSON already landed."""
    ran = []

    def _run(cell, variant, metric_fn, *, data_dir):
        ran.append(cell.key)
        return _ok_result(cell, variant, metric_fn, data_dir=data_dir)

    monkeypatch.setattr("src.tuning.ab_harness.run_cell", _run)
    s3 = _fake_s3(
        existing_keys=[
            "ab_runs/test-run/cells/TE-baseline-42.json",
            "ab_runs/test-run/cells/TE-nn_dropout=0-42.json",
        ]
    )
    monkeypatch.setattr("boto3.client", lambda *a, **k: s3)

    ab_batch.run_batch_entry("TE")

    assert ran == ["TE-baseline-123", "TE-nn_dropout=0-123"]
    assert s3.put_object.call_count == 2


def test_run_batch_entry_uploads_failure_and_exits_nonzero(batch_env, monkeypatch):
    """A failing cell is recorded to S3 like a success (so aggregation can
    surface it) and the job still exits non-zero at the end."""

    def _run(cell, variant, metric_fn, *, data_dir):
        if cell.seed == 123:
            raise RuntimeError("boom")
        return _ok_result(cell, variant, metric_fn, data_dir=data_dir)

    monkeypatch.setattr("src.tuning.ab_harness.run_cell", _run)
    s3 = _fake_s3()
    monkeypatch.setattr("boto3.client", lambda *a, **k: s3)

    with pytest.raises(SystemExit, match="2 cell"):
        ab_batch.run_batch_entry("TE")

    # All four cells uploaded regardless — failures carry the error message.
    assert s3.put_object.call_count == 4
    bodies = [json.loads(c.kwargs["Body"]) for c in s3.put_object.call_args_list]
    failed = [b for b in bodies if not b["ok"]]
    assert len(failed) == 2
    assert all("boom" in b["error"] for b in failed)


def test_run_batch_entry_requires_env(monkeypatch):
    monkeypatch.delenv("FF_TUNE_AB_SPEC", raising=False)
    with pytest.raises(SystemExit, match="FF_TUNE_AB_SPEC"):
        ab_batch.run_batch_entry("TE")


@pytest.mark.parametrize("flag", ["FF_TUNE_AB_SPEC", "FF_TUNE_ABLATE_MOD"])
def test_tune_nn_main_dispatches_on_ab_spec_env(monkeypatch, flag):
    """The Batch route: FF_TUNE_AB_SPEC in the job env makes tune_nn.main
    divert into run_batch_entry before any Optuna work (the #1142 env-flag
    pattern; the container command is train.py's fixed --mode=tune argv)."""
    from src.tuning import tune_nn

    monkeypatch.setenv(flag, SPEC)
    monkeypatch.delenv("FF_TUNE_ENSEMBLE_AB", raising=False)
    called = []
    monkeypatch.setattr("src.tuning.ab_batch.run_batch_entry", lambda pos: called.append(pos))
    monkeypatch.setattr(sys, "argv", ["tune_nn", "qb"])

    tune_nn.main()

    assert called == ["QB"]


def test_run_batch_entry_stacked_uploads_per_seed_and_group_resume(batch_env, monkeypatch):
    """FF_AB_STACKED=1 runs (variant) GROUPS via run_group_stacked, uploads
    each member's JSON under the unchanged per-seed cell key (the collector
    contract), and resume-skips a group only when EVERY seed JSON landed."""
    monkeypatch.setenv("FF_AB_STACKED", "1")
    monkeypatch.setenv("FF_AB_STACKED_EPOCHS", "3")
    ran = []

    def fake_group(group, variant, metric_fn, *, data_dir, stacked_epochs):
        ran.append((group.key, stacked_epochs))
        return [
            {
                "position": group.position,
                "variant": group.variant,
                "seed": s,
                "label": group.variant,
                "ok": True,
                "metrics": {},
                "ridge_mae": 1.0,
                "error": None,
                "stacked": True,
            }  # fmt: skip
            for s in group.seeds
        ]

    monkeypatch.setattr("src.tuning.ab_harness.run_group_stacked", fake_group)
    # baseline group fully complete -> resume-skip; the --only variant has one
    # seed missing -> the whole group reruns (stacked arms can't splice).
    s3 = _fake_s3(
        existing_keys=[
            "ab_runs/test-run/cells/TE-baseline-42.json",
            "ab_runs/test-run/cells/TE-baseline-123.json",
            "ab_runs/test-run/cells/TE-nn_dropout=0-42.json",
        ]
    )
    monkeypatch.setattr("boto3.client", lambda *a, **k: s3)

    ab_batch.run_batch_entry("TE")

    assert ran == [("TE-nn_dropout=0-stacked2", 3)]
    assert s3.put_object.call_count == 2  # both seeds of the rerun group
    keys = {c.kwargs["Key"] for c in s3.put_object.call_args_list}
    assert keys == {
        "ab_runs/test-run/cells/TE-nn_dropout=0-42.json",
        "ab_runs/test-run/cells/TE-nn_dropout=0-123.json",
    }
    body = json.loads(s3.put_object.call_args_list[0].kwargs["Body"])
    assert body["stacked"] is True and body["provenance"] == {"git_sha": "abc"}


def test_eager_ablation_rejects_two_grid_local_experiment():
    with pytest.raises(SystemExit, match="not Batch-runnable"):
        ab_batch.load_ablation_module("src.tuning.ablate_batch_lr")


@pytest.mark.parametrize("fail", [False, True])
def test_eager_attention_checkpoint_and_resume(batch_env, monkeypatch, fail):
    from src.tuning.ablation_runner import AblationResult

    monkeypatch.delenv("FF_TUNE_AB_SPEC")
    monkeypatch.setenv("FF_TUNE_ABLATE_MOD", "src.tuning.ablate_attn_arch")
    monkeypatch.setenv("FF_ABLATE_RUN_ID", "experiment")
    monkeypatch.setenv("FF_ABLATE_SEEDS", "42,123")
    monkeypatch.setenv("FF_ABLATE_VARIANTS", "selfattn")
    monkeypatch.delenv("FF_ABLATE_S3_PREFIX", raising=False)
    prefix = "ablation_runs/experiment/cells/RB-"
    s3 = _fake_s3(existing_keys=[prefix + "baseline-42.json"])
    monkeypatch.setattr("boto3.client", lambda *a, **k: s3)

    def run(job, log_path, data_dir):
        error = "failed" if fail and job.seed == 42 else None
        return AblationResult(job.position, job.seed, job.variant, {"mae": 2.0}, {}, {}, error)

    monkeypatch.setattr("src.tuning.ablation_runner._run_job", run)
    if fail:
        with pytest.raises(SystemExit, match="1 cell"):
            ab_batch.run_batch_entry("RB")
    else:
        ab_batch.run_batch_entry("RB")
    uploaded = {c.kwargs["Key"]: json.loads(c.kwargs["Body"]) for c in s3.put_object.call_args_list}
    assert set(uploaded) == {
        prefix + x + ".json" for x in ("selfattn-42", "baseline-123", "selfattn-123")
    }
    row = uploaded[prefix + "selfattn-42.json"]
    assert row["provenance"] == {"git_sha": "abc"}
    assert "elapsed_sec" in row and "ok" not in row
    assert bool(row["error"]) is fail
