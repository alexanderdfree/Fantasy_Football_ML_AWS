"""S3 targets for operator commands must come from the operator."""

from importlib import import_module
from unittest.mock import Mock

import pytest

pytestmark = pytest.mark.unit


@pytest.mark.parametrize(
    ("module", "args"),
    [
        ("scripts.analyze_gpu_profile", ["--s3", "--positions", "QB"]),
        ("scripts.promote", ["--position", "WR", "--list"]),
        ("scripts.register_training_source", ["--sha", "a" * 40]),
        ("scripts.resolve_training_image", ["batch", "--sha", "a" * 40]),
        ("scripts.resolve_training_image", ["batch", "--split"]),
        ("scripts.seed_s3_models", []),
        (
            "analysis.audit_development_report",
            ["--plan", "plan.json", "--cache-dir", "cache", "--output", "report.json"],
        ),
    ],
)
def test_missing_bucket_fails_before_aws_access(module, args, monkeypatch, capsys):
    monkeypatch.delenv("S3_BUCKET", raising=False)
    monkeypatch.setattr("sys.argv", [module, *args])
    monkeypatch.setattr("boto3.client", lambda *a, **kw: pytest.fail("Unexpected AWS access"))
    with pytest.raises(SystemExit) as exc:
        import_module(f"src.{module}").main()
    assert exc.value.code == 2
    assert "S3_BUCKET" in capsys.readouterr().err


@pytest.mark.parametrize("override", [[], ["--s3-bucket", "explicit-bucket"]])
def test_profile_bucket_selection(override, monkeypatch):
    from src.scripts import analyze_gpu_profile

    download = Mock(return_value=[])
    monkeypatch.setattr(analyze_gpu_profile, "_download_from_s3", download)
    monkeypatch.setenv("S3_BUCKET", "env-bucket")
    monkeypatch.setattr("sys.argv", ["profile", "--s3", "--positions", "QB", *override])
    analyze_gpu_profile.main()
    download.assert_called_once_with(["QB"], "explicit-bucket" if override else "env-bucket")


def test_local_profiles_need_no_bucket(tmp_path, monkeypatch, capsys):
    from src.scripts import analyze_gpu_profile

    monkeypatch.delenv("S3_BUCKET", raising=False)
    monkeypatch.setattr("sys.argv", ["profile", "--csv-dir", str(tmp_path)])
    assert analyze_gpu_profile.main() == 1
    assert "No GPU profile CSVs found" in capsys.readouterr().out
