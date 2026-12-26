"""The tuning boundary must precede both the development score and checkpoint."""

import json
from types import SimpleNamespace
from unittest.mock import MagicMock

import pandas as pd
import pytest

from src.tuning import aggregate_results, launch_tune, search_protocol, tune_lgbm, tune_nn
from src.tuning.tune_nn_storage import nn_protocol, resolve_batch_storage_versions

pytestmark = pytest.mark.unit


@pytest.mark.parametrize("origin", [2022, 2023])
def test_eager_trial_cannot_see_checkpoint_or_score(monkeypatch, tmp_path, origin):
    from src.shared import pipeline

    # No val/test parquets exist. Include a future canary in train too.
    years = list(range(2013, 2026))
    pd.DataFrame({"season": years, "season_type": "REG"}).to_parquet(tmp_path / "train.parquet")
    monkeypatch.setattr(search_protocol, "SPLITS_DIR", str(tmp_path))
    seen = []

    def inspect(position, cfg, train, val, score, seed, context):
        assert position == "QB" and seed == 7
        assert context.artifact_sink is context.report_sink is None
        assert cfg["experimental_options"]["fit_without_score"]
        assert train.season.tolist() == list(range(2013, origin - 2))
        assert val.season.tolist() == [origin - 2]
        assert score is None
        seen.append(position)
        cfg["epoch_callback"](0, 0.42)
        return {}

    monkeypatch.setattr(pipeline, "run_pipeline", inspect)
    monkeypatch.setattr(tune_nn, "_sample_overrides", lambda *args: {})
    monkeypatch.setattr(tune_nn, "_validate_overrides", lambda *args: None)
    trial = SimpleNamespace(report=lambda *a: None, should_prune=lambda: False)
    cfg = {"fill_nans_fn": object()}
    objective = tune_nn._make_objective("QB", cfg, 7, origin=origin)
    assert objective(trial) == 0.42
    assert seen == ["QB"]
    assert "experimental_options" not in cfg


@pytest.mark.parametrize("origin", [2024, 2025, 2026])
def test_confirmation_data_rejected_before_loading(origin):
    with pytest.raises(ValueError, match="development"):
        tune_lgbm._prepare_cv_folds("K", {}, origin)
    with pytest.raises(ValueError, match="development"):
        tune_nn._make_objective("WR", {}, 42, origin=origin)
    with pytest.raises(ValueError, match="development"):
        tune_lgbm._run_comparison("RB", {}, {}, origin=origin)


def test_unpinned_inputs_change_identity_without_holdout_reads(tmp_path, monkeypatch):
    raw = tmp_path / "raw"
    raw.mkdir()
    monkeypatch.setattr(search_protocol, "CACHE_DIR", str(raw))
    monkeypatch.setattr(search_protocol, "SPLITS_DIR", str(tmp_path))
    monkeypatch.delenv("FF_DATA_RELEASE", raising=False)
    train = tmp_path / "train.parquet"
    train.write_bytes(b"first")
    first = search_protocol.dataset_identity()
    (tmp_path / "test.parquet").write_bytes(b"future")
    assert first == search_protocol.dataset_identity()
    train.write_bytes(b"second")
    second = search_protocol.dataset_identity()
    assert second != first
    (raw / "weekly.parquet").write_bytes(b"raw")
    assert search_protocol.dataset_identity() != second
    (raw / ".release.json").write_text(json.dumps({"release_id": "a" * 64}))
    monkeypatch.setenv("FF_DATA_RELEASE", "b" * 64)
    with pytest.raises(ValueError, match="local release"):
        search_protocol.dataset_identity()


def test_study_never_resumes_different_fold_data_objective_or_seed():
    protocol = nn_protocol(2023, "a" * 64, 42, 4)
    assert protocol["validation_seasons"] == [2021]
    assert protocol["checkpoint_season"] == 2022
    assert protocol["seeds"] == [42, 43, 44, 45]
    versions = {
        search_protocol.study_version("profile", p)
        for p in [
            protocol,
            nn_protocol(2022, "a" * 64, 42, 4),
            nn_protocol(2023, "b" * 64, 42, 4),
            nn_protocol(2023, "a" * 64, 123, 4),
            {**protocol, "objective": "weighted_mae"},
            {**protocol, "eligibility": "old"},
        ]
    }
    assert len(versions) == 6


def test_release_marker_does_not_hide_changed_training_data(tmp_path, monkeypatch):
    import hashlib

    from src.data.release import SEAL_NAME, _json_bytes, _record

    raw = tmp_path / "raw"
    raw.mkdir()
    monkeypatch.setattr(search_protocol, "CACHE_DIR", str(raw))
    monkeypatch.setattr(search_protocol, "SPLITS_DIR", str(tmp_path))
    monkeypatch.delenv("FF_DATA_RELEASE", raising=False)
    train = tmp_path / "train.parquet"
    train.write_bytes(b"verified")
    manifest = _json_bytes({"files": {"splits/train.parquet": _record(train)}})
    release = hashlib.sha256(manifest).hexdigest()
    (tmp_path / SEAL_NAME).write_bytes(manifest)
    (raw / ".release.json").write_text(json.dumps({"release_id": release}))
    (raw / "fftoday_projections.parquet").write_bytes(b"unrelated")
    assert search_protocol.dataset_identity() == release
    extra = raw / "weekly_unlisted.parquet"
    extra.write_bytes(b"unlisted")
    with pytest.raises(ValueError, match="differs"):
        search_protocol.dataset_identity()
    extra.unlink()
    train.write_bytes(b"changed")
    with pytest.raises(ValueError, match="differs"):
        search_protocol.dataset_identity()


@pytest.mark.usefixtures("launch_bucket")
@pytest.mark.parametrize("position", ["K", "WR"])
def test_batch_prediction_and_resume_agree_on_split_and_seed(monkeypatch, position):
    release = "c" * 64
    monkeypatch.setenv("FF_DATA_RELEASE", release)
    monkeypatch.delenv("FF_DATASET_ID", raising=False)
    monkeypatch.setenv("FF_TUNE_RUN_ID", "123-2")
    batch = MagicMock()
    batch.submit_job.return_value = {"jobId": "trial"}
    launch_tune.submit_tune_job(position, batch_client=batch, seed=12, origin=2022, stacked_seeds=4)
    env = {
        v["name"]: v["value"]
        for v in batch.submit_job.call_args.kwargs["containerOverrides"]["environment"]
    }
    assert env["FF_TUNE_ORIGIN"] == "2022"
    assert env["FF_TUNE_RUN_ID"] == "123-2"
    width = 4 if position == "WR" else 0
    protocol = nn_protocol(2022, release, 12, width)
    base = resolve_batch_storage_versions([position], stacked_seeds=4)[position]
    assert env["TUNE_NN_STORAGE_VERSION"] == search_protocol.study_version(base, protocol)


def test_aggregate_rejects_mixed_origins(tmp_path, monkeypatch):
    for pos, year in (("QB", 2022), ("WR", 2023)):
        data = {pos: {"search_protocol": nn_protocol(year, "a" * 64, 42, 4)}}
        (tmp_path / f"tune_nn_{pos.lower()}_results.json").write_text(json.dumps(data))
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr("sys.argv", ["aggregate_results", "--no-s3", "--positions", "QB", "WR"])
    with pytest.raises(ValueError, match="origin"):
        aggregate_results.main()
    assert not (tmp_path / "tune_nn_results.json").exists()


def test_reject_image_that_would_ignore_origin(monkeypatch):
    probe = MagicMock(return_value=SimpleNamespace(returncode=1))
    monkeypatch.setattr(launch_tune.subprocess, "run", probe)
    sha = "d" * 40
    with pytest.raises(RuntimeError, match="development-only"):
        launch_tune._check_search_protocol(sha)
    assert probe.call_args.args[0][-1] == f"{sha}:src/tuning/search_protocol.py"


def test_dispatch_collects_its_own_results(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("FF_TUNE_RUN_ID", "101-2")
    s3 = MagicMock()
    monkeypatch.setattr("boto3.client", lambda *a, **k: s3)
    path = tmp_path / "results.json"
    protocol = nn_protocol(2023, "a" * 64, 42, 24)
    version = resolve_batch_storage_versions(["QB"], release="a" * 64)["QB"]
    path.write_text(
        json.dumps(
            {
                "QB": {
                    "storage_version": version,
                    "search_protocol": protocol,
                    "objective_metric": "fantasy_rmse_ppr",
                    "scoring_format": "ppr",
                    "best_validation_rmse": 1.1,
                }
            }
        )
    )
    checkpoint = tune_nn._S3Checkpoint("bucket", "QB", "db", version)
    checkpoint.upload_results(str(path))
    key = s3.upload_file.call_args.args[2]
    assert checkpoint._study_key() == f"tune_nn/{version}/qb/study.db"
    assert key == "tune_nn/runs/101-2/qb/results.json"
    monkeypatch.setattr(
        "sys.argv",
        [
            "aggregate_results",
            "--positions",
            "QB",
            "--bucket",
            "bucket",
            "--batch-cuda-graph",
            "true",
        ],
    )
    s3.download_file.side_effect = lambda bucket, key, target: path.replace(target)
    aggregate_results.main()
    assert s3.download_file.call_args.args[:2] == ("bucket", key)


def test_lgbm_no_automatic_finalist_evaluation(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("S3_BUCKET", raising=False)
    monkeypatch.setattr(search_protocol, "dataset_identity", lambda: "d" * 64)
    monkeypatch.setattr(tune_lgbm, "_prepare_cv_folds", lambda pos, cfg, origin: ([], []))
    monkeypatch.setattr(tune_lgbm, "append_tuning_run", lambda *a, **k: None)
    study = MagicMock()
    study.best_trial = SimpleNamespace(params={"num_leaves": 22}, number=1)
    study.best_value = 1.0
    monkeypatch.setattr(tune_lgbm.optuna, "create_study", lambda **kw: study)
    compare = MagicMock(return_value={})
    monkeypatch.setattr(tune_lgbm, "_run_comparison", compare)
    argv = ["tune_lgbm", "QB", "--origin", "2022", "--n-jobs", "1"]
    monkeypatch.setattr("sys.argv", argv)
    tune_lgbm.main()
    compare.assert_not_called()
    record = json.loads((tmp_path / "tune_lgbm_results.json").read_text())["QB"]
    assert record["comparison"] is None
    assert record["search_protocol"]["validation_seasons"] == [2017, 2018, 2019, 2020]
    assert record["search_protocol"]["inner_stopping_seasons"] == [2016, 2017, 2018, 2019]
    monkeypatch.setattr("sys.argv", [*argv, "--compare-development"])
    tune_lgbm.main()
    assert compare.call_args.kwargs["origin"] == 2022
