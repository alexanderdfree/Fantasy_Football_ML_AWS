"""Operator entrypoints bind remote image, immutable revision, and compatible data."""

from __future__ import annotations

import importlib
import json
import sys
from io import BytesIO
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from src.data.release import DataReleaseError

pytestmark = [pytest.mark.unit, pytest.mark.usefixtures("launch_bucket")]
IMAGE_A = "a" * 40
CHECKOUT_B = "b" * 40
RELEASE_A = "c" * 64
RELEASE_B = "d" * 64
LAUNCHERS = ("launch_tune", "launch_ablate_scheduler", "launch_ab", "launch_ablate")


def configure(monkeypatch, name, *, verify_screen=False):
    for name_ in ("FF_DATA_RELEASE", "FF_DATASET_ID", "FF_DATA_FORMAT", "FF_DEVELOPMENT_SEASON"):
        monkeypatch.delenv(name_, raising=False)
    module = importlib.import_module(f"src.tuning.{name}")
    if name != "launch_tune" and not verify_screen:
        monkeypatch.setattr(module, "check_screen_protocol", MagicMock())
    batch, s3 = MagicMock(), MagicMock()
    batch.submit_job.return_value = {"jobId": "pinned-job"}
    monkeypatch.setattr("boto3.client", lambda service, **kw: {"batch": batch, "s3": s3}[service])
    argv = [name, "--positions", "RB", "--wait", "false"]
    if name in {"launch_tune", "launch_ablate_scheduler"}:
        if name == "launch_tune":
            monkeypatch.setattr(module, "_check_search_protocol", MagicMock())
        binding = {
            "image_sha": IMAGE_A,
            "gpu_definition": "ff-training-job:14",
            "cpu_definition": "",
        }
        resolver = MagicMock(return_value=binding)
        monkeypatch.setattr(module, "resolve_launch_binding", resolver)
        if name == "launch_tune":
            storage = Path(module.__file__).with_name("tune_nn_storage.py")
            monkeypatch.setattr(
                module,
                "subprocess",
                SimpleNamespace(check_output=MagicMock(return_value=storage.read_bytes())),
            )
        expected_definition = binding["gpu_definition"]
    else:
        argv += ["--image-sha", IMAGE_A, "--skip-image-check", "--seeds", "42"]
        monkeypatch.setattr(module, "_git_head_sha", lambda: CHECKOUT_B)
        monkeypatch.setattr(module, "resolve_job_definition", lambda sha, client: "ff-ab-job:14")
        resolver = MagicMock(return_value={"image_sha": IMAGE_A, "job_definition": "ff-ab-job:14"})
        monkeypatch.setattr(module, "resolve_definition", resolver)
        expected_definition = "ff-ab-job:14"
        if name == "launch_ab":
            argv += ["--spec", "src.tuning.ab_example"]
        else:
            argv += ["--mod", "example.ablation"]
            fake_module = SimpleNamespace(
                ABLATION_NAME="example",
                BASELINE="baseline",
                VARIANTS={"baseline": ()},
                print_summary=lambda *a: True,
            )
            monkeypatch.setattr(module, "load_ablation_module", lambda _: fake_module)
    monkeypatch.setattr(sys, "argv", argv)
    return module, batch, s3, resolver, expected_definition


@pytest.mark.parametrize("scope", ["full", "history"])
def test_v4_worker_only_supports_positions_without_reception_studies(monkeypatch, scope):
    module, batch, _, _, _ = configure(monkeypatch, "launch_tune")
    lookup = module.subprocess.check_output
    lookup.return_value = lookup.return_value.replace(b"_RECEPTION_ROOTS", b"_NO_RECEPTION_ROOTS")
    module._check_image_study_root(IMAGE_A, scope, ["QB"])
    monkeypatch.setattr(
        sys, "argv", ["launch_tune", "--positions", "QB", "RB", "--scope", scope, "--wait", "false"]
    )
    pin = MagicMock()
    monkeypatch.setattr(module, "pin_data_release", pin)
    with pytest.raises(ValueError, match=module.study_root("RB", scope)):
        module.main()
    pin.assert_not_called()
    batch.submit_job.assert_not_called()


@pytest.mark.parametrize("scope", ["full", "history"])
def test_old_worker_cannot_resume_a_previous_torch_study(monkeypatch, scope):
    module, batch, _, _, _ = configure(monkeypatch, "launch_tune")
    monkeypatch.setattr(sys, "argv", [*sys.argv, "--scope", scope])
    lookup = module.subprocess.check_output
    current = module.SCOPE_ROOTS[scope].encode()
    lookup.return_value = lookup.return_value.replace(current, b"previous_study_root")
    pin = MagicMock()
    monkeypatch.setattr(module, "pin_data_release", pin)
    with pytest.raises(ValueError, match=f"expected {scope} study root"):
        module.main()
    lookup.assert_called_once_with(["git", "show", f"{IMAGE_A}:src/tuning/tune_nn_storage.py"])
    pin.assert_not_called()
    batch.submit_job.assert_not_called()


@pytest.mark.parametrize("name", LAUNCHERS)
def test_missing_bucket_fails_before_aws(monkeypatch, name):
    module, *_ = configure(monkeypatch, name)
    monkeypatch.delenv("FF_S3_BUCKET", raising=False)
    monkeypatch.delenv("S3_BUCKET", raising=False)
    monkeypatch.setattr("boto3.client", lambda *a, **kw: pytest.fail("unexpected AWS request"))
    with pytest.raises(RuntimeError, match="FF_S3_BUCKET or S3_BUCKET"):
        module.main()


@pytest.mark.parametrize("name", LAUNCHERS)
def test_actual_image_source_is_checked_then_frozen_binding_is_submitted(monkeypatch, name):
    module, batch, s3, resolver, definition = configure(monkeypatch, name)
    calls = []

    def pin(client, **kwargs):
        assert client is s3
        assert kwargs["source_ref"] == IMAGE_A  # remote A, never the launcher checkout B
        batch.submit_job.assert_not_called()
        calls.append(kwargs)
        monkeypatch.setenv("FF_DATA_RELEASE", RELEASE_A)
        # Another build can advance the mutable globals after compatibility was
        # checked. The already-resolved revision must still reach Batch.
        monkeypatch.setattr(module, "JOB_DEFINITION", "new-latest-job", raising=False)
        monkeypatch.setattr(module, "JOB_DEFINITION_REVISION", "99", raising=False)
        return RELEASE_A

    monkeypatch.setattr(module, "pin_data_release", pin)
    module.main()
    assert len(calls) == 1
    if name != "launch_tune":
        module.check_screen_protocol.assert_called_once_with(IMAGE_A)
    resolver.assert_called_once()
    if name in {"launch_tune", "launch_ablate_scheduler"}:
        assert resolver.call_args.kwargs["gpu_only"] is True
    call = batch.submit_job.call_args.kwargs
    assert call["jobDefinition"] == definition
    env = {e["name"]: e["value"] for e in call["containerOverrides"]["environment"]}
    assert env["S3_BUCKET"] == "test-bucket"
    assert env["FF_TRAIN_GIT_SHA"] == IMAGE_A
    assert env["FF_DATA_RELEASE"] == RELEASE_A
    assert env["FF_DATASET_ID"] == RELEASE_A
    assert env["FF_DATA_FORMAT"] == "data-release-v1"


@pytest.mark.parametrize("name", LAUNCHERS)
def test_incompatible_explicit_data_pin_prevents_every_submission(monkeypatch, name):
    module, batch, _s3, _resolver, _definition = configure(monkeypatch, name)
    monkeypatch.setenv("FF_DATA_RELEASE", RELEASE_B)

    def reject(_client, **kwargs):
        assert kwargs["source_ref"] == IMAGE_A
        raise DataReleaseError("Selected data release is incompatible with remote image A")

    monkeypatch.setattr(module, "pin_data_release", reject)
    with pytest.raises(DataReleaseError, match="incompatible"):
        module.main()
    batch.submit_job.assert_not_called()


@pytest.mark.parametrize("name", ["launch_ab", "launch_ablate", "launch_ablate_scheduler"])
def test_old_worker_cannot_open_confirmation_years(monkeypatch, name):
    module, batch, s3, _, _ = configure(monkeypatch, name, verify_screen=True)
    probe = MagicMock(return_value=SimpleNamespace(returncode=1))
    monkeypatch.setattr("src.tuning.launch_tune.subprocess.run", probe)
    pin = MagicMock()
    monkeypatch.setattr(module, "pin_data_release", pin)
    with pytest.raises(RuntimeError, match="development-only"):
        module.main()
    assert probe.call_args.args[0] == [
        "git",
        "cat-file",
        "-e",
        f"{IMAGE_A}:src/tuning/development.py",
    ]
    pin.assert_not_called()
    batch.submit_job.assert_not_called()
    s3.put_object.assert_not_called()


@pytest.mark.parametrize("name", ["launch_ab", "launch_ablate"])
@pytest.mark.parametrize("case", ["match", "wrong_cell", "conflicting_pin", "historical"])
def test_collect_only_uses_manifest_for_validation_and_report(monkeypatch, capsys, name, case):
    module, batch, s3, _, _ = configure(monkeypatch, name)
    monkeypatch.setattr(sys, "argv", [*sys.argv, "--collect-only", "--run-id", "old"])
    if case == "conflicting_pin":
        monkeypatch.setenv("FF_DEVELOPMENT_SEASON", "2023")
    split = {"role": "development", "season": 2025 if case == "historical" else 2022}
    manifest = {"positions": ["RB"], "seeds": [42], "only": ["baseline"]}
    cell = {"position": "RB", "seed": 42, "variant": "baseline", "ok": True, "metrics": {}}
    actual = {"role": "development", "season": 2023} if case == "wrong_cell" else split
    if name == "launch_ab":
        manifest.update(spec="src.tuning.ab_example", evaluation_splits={"baseline": split})
        cell["evaluation_split"] = actual
    else:
        manifest.update(mod="example.ablation", evaluation_split=split)
        cell["metadata"] = {"evaluation_split": actual}
    monkeypatch.setattr(module, "load_run_manifest", lambda *a, **kw: manifest)
    s3.get_object.return_value = {"Body": BytesIO(json.dumps(cell).encode())}
    if case == "match":
        with pytest.raises(SystemExit) as result:
            module.main()
        assert result.value.code == 0
        assert "2022" in capsys.readouterr().out
        if name == "launch_ab":
            summary = json.loads(s3.put_object.call_args.kwargs["Body"])
            assert summary["evaluation_splits"] == manifest["evaluation_splits"]
    else:
        with pytest.raises(ValueError, match="split|Development season"):
            module.main()
        s3.put_object.assert_not_called()
    module.check_screen_protocol.assert_not_called()
    batch.submit_job.assert_not_called()


@pytest.mark.parametrize("name", ["launch_ab", "launch_ablate"])
def test_ablation_job_definition_must_match_requested_image(monkeypatch, name):
    module, batch, _s3, resolver, _definition = configure(monkeypatch, name)
    resolver.return_value["image_sha"] = CHECKOUT_B
    pin = MagicMock()
    monkeypatch.setattr(module, "pin_data_release", pin)
    with pytest.raises(RuntimeError, match="differs from the requested source SHA"):
        module.main()
    pin.assert_not_called()
    batch.submit_job.assert_not_called()


@pytest.mark.parametrize("name", ["launch_ab", "launch_ablate"])
def test_collect_only_needs_no_image_or_data_preflight(monkeypatch, name):
    module, batch, s3, resolver, _definition = configure(monkeypatch, name)
    monkeypatch.setattr(sys, "argv", [*sys.argv, "--collect-only", "--run-id", "existing-run"])
    client = MagicMock(
        side_effect=lambda service, **kw: s3 if service == "s3" else pytest.fail(service)
    )
    monkeypatch.setattr("boto3.client", client)
    monkeypatch.setattr(module, "load_run_manifest", lambda *a, **kw: None)
    monkeypatch.setattr(module, "collect_results", lambda *a, **kw: [])
    report_name = "_aggregate_and_report" if name == "launch_ab" else "_report"
    monkeypatch.setattr(module, report_name, lambda *a, **kw: 0)
    pin = MagicMock()
    monkeypatch.setattr(module, "pin_data_release", pin)
    with pytest.raises(SystemExit) as result:
        module.main()
    assert result.value.code == 0
    resolver.assert_not_called()
    pin.assert_not_called()
    batch.submit_job.assert_not_called()


@pytest.mark.parametrize("name", ["launch_ab", "launch_ablate"])
def test_ablation_dry_run_stays_offline(monkeypatch, name):
    monkeypatch.delenv("FF_S3_BUCKET", raising=False)
    monkeypatch.delenv("S3_BUCKET", raising=False)
    module, _batch, _s3, resolver, _definition = configure(monkeypatch, name)
    monkeypatch.setattr(sys, "argv", [*sys.argv, "--dry-run"])
    monkeypatch.setattr("boto3.client", lambda *a, **kw: pytest.fail("dry-run contacted AWS"))
    pin = MagicMock()
    monkeypatch.setattr(module, "pin_data_release", pin)
    module.main()
    resolver.assert_not_called()
    pin.assert_not_called()
