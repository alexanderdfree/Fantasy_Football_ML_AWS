"""Worker dispatch must preserve GPU preflight, Optuna defaults and Spot checkpoints."""

import sys
from unittest.mock import patch

import pytest

from src.batch import train

pytestmark = pytest.mark.unit


@pytest.fixture(autouse=True)
def configured_worker_bucket(monkeypatch):
    monkeypatch.setenv("S3_BUCKET", "test-bucket")


@pytest.mark.parametrize(
    "pos,seed,options",
    [
        ("RB", "7", ["--n-trials", "5", "--timeout", "300"]),
        ("QB", None, []),
        ("K", None, ["--parallel-backend", "auto", "--n-jobs", "3"]),
        ("DST", None, ["--n-trials", "5"]),
    ],
)
def test_batch_tune_arguments(monkeypatch, pos, seed, options):
    argv = ["train", "--position", pos, "--mode", "tune", *options]
    if seed:
        argv.extend(["--seed", seed])
    monkeypatch.setattr(sys, "argv", argv)
    with patch.object(train, "_assert_gpu") as check, patch("src.tuning.tune_nn.main") as tune:
        train.main()
    check.assert_called_once_with(pos, force=True)
    tune.assert_called_once_with([pos, "--checkpoint-s3", "--seed", seed or "42", *options])
    assert sys.argv is argv


@pytest.mark.parametrize("conflict", [["--ablation", "rb-gate"], ["--dry-run"], ["--branch", "nn"]])
def test_mode_tune_rejects_conflicting_flags(monkeypatch, conflict):
    monkeypatch.setattr(sys, "argv", ["train", "--position", "RB", "--mode", "tune", *conflict])
    with pytest.raises(SystemExit) as exc:
        train.main()
    assert exc.value.code == 2


def test_default_dry_run_never_tunes(monkeypatch, tmp_path):
    monkeypatch.setenv("MODEL_OUTPUT_DIR", str(tmp_path))
    monkeypatch.setattr(sys, "argv", ["train", "--position", "RB", "--dry-run"])
    with patch.object(train, "_dry_run_artifacts") as dry, patch("src.tuning.tune_nn.main") as tune:
        train.main()
    dry.assert_called_once()
    tune.assert_not_called()
