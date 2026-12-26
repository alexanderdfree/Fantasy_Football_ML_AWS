import copy
import json
import subprocess
from pathlib import Path
from unittest.mock import Mock

import pytest

from src.tuning import campaign
from src.tuning.campaign_contracts import identity, validate, work_units
from src.tuning.campaign_io import Journal, local_lock

pytestmark = pytest.mark.unit


def spec():
    return validate(
        {
            "version": 1,
            "id": "example",
            "steps": [
                {
                    "id": "ab",
                    "kind": "ab",
                    "spec": "src.tuning.ab_example",
                    "positions": ["RB"],
                    "options": {"seeds": [42], "stacked_seeds": False},
                },
                {
                    "id": "nn",
                    "kind": "nn_tune",
                    "positions": ["RB", "WR"],
                    "options": {"n_trials": 1},
                },
                {
                    "id": "trees",
                    "kind": "lgbm_tune",
                    "positions": ["RB"],
                    "options": {"n_trials": 1},
                },
                {"id": "bench", "kind": "benchmark", "positions": ["WR"]},
            ],
        }
    )


def manifest():
    value = {
        "id": "example",
        "spec": spec(),
        "backend": "batch",
        "bucket": "bucket",
        "image_uri": "registry/image@sha256:" + "a" * 64,
        "units": work_units(spec(), "batch"),
    }
    value["manifest_id"] = identity(value)
    return value


def test_campaign_groups_work_by_position_and_resource_without_extra_allocations():
    units = work_units(spec(), "batch")
    assert [(u["id"], u["steps"]) for u in units] == [
        ("RB-gpu", ["ab", "nn"]),
        ("WR-gpu", ["nn", "bench"]),
        ("RB-cpu", ["trees"]),
    ]
    assert len(work_units(spec(), "local")) == 1


def test_batch_entrypoint_routes_campaign_mode(monkeypatch):
    from src.batch import train

    launch = Mock()
    monkeypatch.setattr(campaign, "run_batch_entry", launch)
    monkeypatch.setattr("sys.argv", ["train", "--mode", "campaign", "--position", "RB"])
    train.main()
    launch.assert_called_once_with("RB")


@pytest.mark.parametrize(
    "change",
    [
        lambda s: s.update(id="../escape"),
        lambda s: s["steps"][1].update(positions=None),
        lambda s: s["steps"][0].update(env={"FF_DEVICE": "unrecognized"}),
        lambda s: s["steps"][0].update(env={"FF_ACCESS_KEY": "private"}),
        lambda s: s["steps"][0].update(options={"command": "anything"}),
        lambda s: s["steps"][0].update(env={"FF_MODEL_S3_PREFIX": "models"}),
        lambda s: s["steps"][0].update(env={"FF_CACHE_DIR": "/unverified/raw"}),
        lambda s: s["steps"][1].update(options={"n_trials": 0}),
        lambda s: s["steps"][0].update(options={"seeds": [42, 42]}),
        lambda s: s["steps"].append(copy.deepcopy(s["steps"][0])),
        lambda s: s.update(data_prefix="mutable/other"),
    ],
)
def test_invalid_campaign_fails_before_submission(change):
    value = spec()
    change(value)
    with pytest.raises(ValueError):
        validate(value)


def test_journal_rejects_identity_changes_and_stale_writers(tmp_path):
    journal = Journal(tmp_path)
    journal.immutable("manifest.json", {"id": "one"})
    journal.immutable("manifest.json", {"id": "one"})
    with pytest.raises(ValueError, match="identity changed"):
        journal.immutable("manifest.json", {"id": "two"})
    token = journal.write("progress.json", {"state": "RUNNING"})
    journal.write("progress.json", {"state": "SUCCEEDED"}, token)
    with pytest.raises(RuntimeError, match="concurrently"):
        journal.write("progress.json", {"state": "FAILED"}, token)


def test_local_campaign_has_one_active_controller(tmp_path):
    with (
        local_lock(tmp_path),
        pytest.raises(RuntimeError, match="already running"),
        local_lock(tmp_path),
    ):
        pytest.fail("lock was acquired twice")


@pytest.mark.parametrize("case", ["missing", "tampered", "wrong-region"])
def test_resume_never_launches_a_new_or_mismatched_campaign(case, tmp_path, monkeypatch):
    path = tmp_path / "request.json"
    path.write_text(json.dumps(spec()))
    clients = {"s3": Mock(), "batch": Mock()}
    monkeypatch.setattr(campaign, "_clients", lambda region: clients)
    frozen = manifest()
    frozen.pop("manifest_id")
    frozen.update(region="us-east-1", fresh=False)
    frozen["manifest_id"] = identity(frozen)
    if case == "tampered":
        frozen["image_uri"] = "changed"
    saved = None if case == "missing" else frozen
    monkeypatch.setattr(Journal, "read", lambda *args: (saved, None))
    freeze, submit = Mock(), Mock()
    monkeypatch.setattr(campaign, "freeze", freeze)
    monkeypatch.setattr(campaign, "submit_units", submit)
    with pytest.raises((ValueError, RuntimeError), match="does not exist|checksum|region"):
        campaign.main(
            [
                "--file",
                str(path),
                "--output-dir",
                str(tmp_path),
                "--backend",
                "batch",
                "--bucket",
                "bucket",
                "--region",
                "us-west-2" if case == "wrong-region" else "us-east-1",
                "--resume",
            ]
        )
    freeze.assert_not_called()
    submit.assert_not_called()


def test_status_can_read_active_campaign_and_detect_lost_local_outputs(tmp_path, capsys):
    path = tmp_path / "request.json"
    value = spec()
    path.write_text(json.dumps(value))
    root = tmp_path / value["id"]
    journal = Journal(root)
    frozen = {"id": value["id"], "backend": "local", "units": work_units(value, "local")}
    frozen["manifest_id"] = identity(frozen)
    journal.immutable("manifest.json", frozen)
    argv = ["--file", str(path), "--output-dir", str(tmp_path), "--status"]
    with local_lock(root):
        assert campaign.main(argv) == 0
        assert json.loads(capsys.readouterr().out)["state"] == "RUNNING"
    steps = {s["id"]: {"state": "SUCCEEDED", "outputs": {}} for s in value["steps"]}
    journal.write("units/local/progress.json", {"steps": steps})
    assert campaign.main(argv) == 0
    assert json.loads(capsys.readouterr().out)["state"] == "FAILED"


def test_batch_cannot_overwrite_a_local_campaign_directory(tmp_path, monkeypatch):
    from botocore.exceptions import ClientError

    path = tmp_path / "request.json"
    path.write_text(json.dumps(spec()))
    local = Journal(tmp_path / "example")
    local.write("manifest.json", {"backend": "local"})
    s3 = Mock()
    monkeypatch.setenv("FF_S3_BUCKET", "campaign-bucket")
    s3.get_object.side_effect = ClientError({"Error": {"Code": "NoSuchKey"}}, "GetObject")
    monkeypatch.setattr(campaign, "_clients", lambda region: {"s3": s3})
    with pytest.raises(ValueError, match="Controller directory"):
        campaign.main(["--file", str(path), "--output-dir", str(tmp_path), "--backend", "batch"])
    assert local.read("manifest.json")[0] == {"backend": "local"}
    s3.put_object.assert_not_called()


def test_status_reads_final_outputs_when_job_finishes_during_poll(tmp_path):
    value = manifest()
    unit = value["units"][0]
    value["units"] = [unit]
    prefix = f"units/{unit['id']}"
    journal = Journal(tmp_path)
    journal.write(f"{prefix}/submission.json", {"job_id": "job-1"})

    def finish(jobs):
        steps = {}
        for name in unit["steps"]:
            path = tmp_path / prefix / "steps" / name
            path.mkdir(parents=True)
            (path / "result.json").write_text("{}")
            steps[name] = {"state": "SUCCEEDED", "outputs": journal.upload_outputs(path, "")}
        journal.write(f"{prefix}/progress.json", {"steps": steps})
        return {"jobs": [{"status": "SUCCEEDED"}]}

    batch = Mock()
    batch.describe_jobs.side_effect = finish
    assert campaign.status(value, journal, batch)["state"] == "SUCCEEDED"


def test_batch_respects_frozen_device_and_explicit_step_override(monkeypatch):
    monkeypatch.setenv("FF_DEVICE", "cpu")
    value = spec()
    value["steps"] = value["steps"][1:]
    value["steps"][-1]["options"]["device"] = "cuda"
    plan = campaign.resolve_workloads(value, "batch")
    assert [unit["id"] for unit in work_units(plan, "batch")] == ["RB-cpu", "WR-cpu", "WR-gpu"]


def test_batch_resume_attaches_active_jobs_and_reuses_pinned_definition(tmp_path, monkeypatch):
    journal = Journal(tmp_path)
    batch = Mock()
    batch.submit_job.side_effect = [{"jobId": f"job-{i}"} for i in range(4)]
    batch.describe_jobs.side_effect = lambda jobs: {
        "jobs": [{"jobId": jobs[0], "status": "RUNNING"}]
    }
    definition = Mock(side_effect=lambda batch, resource, image: f"pinned-{resource}:1")
    monkeypatch.setattr(campaign, "_definition", definition)
    original = campaign.submit_units(manifest(), journal, batch)
    assert len(original) == 3
    assert definition.call_count == 2
    assert campaign.submit_units(manifest(), journal, batch, resume=True) == original
    assert batch.submit_job.call_count == 3
    monkeypatch.setattr(campaign, "_unit_complete", lambda unit, journal: True)
    batch.describe_jobs.side_effect = lambda jobs: {
        "jobs": [{"jobId": jobs[0], "status": "FAILED" if jobs[0] == "job-0" else "SUCCEEDED"}]
    }
    again = campaign.submit_units(manifest(), journal, batch, resume=True)
    assert again["RB-gpu"] == "job-3"
    assert batch.submit_job.call_args.kwargs["jobDefinition"] == "pinned-gpu:1"
    assert definition.call_count == 2


def test_uncertain_submission_is_not_blindly_duplicated(tmp_path, monkeypatch):
    journal = Journal(tmp_path)
    value = manifest()
    journal.write(
        "units/RB-gpu/submission.json",
        {"manifest_id": value["manifest_id"], "attempt": 1, "job_name": "pending", "job_id": None},
    )
    batch = Mock()
    monkeypatch.setattr(campaign, "_find_submitted", lambda *args: None)
    with pytest.raises(RuntimeError, match="uncertain"):
        campaign.submit_units(value, journal, batch, resume=True)
    batch.submit_job.assert_not_called()


@pytest.mark.parametrize("mode", [[], ["--resume"], ["--status"]])
def test_batch_requires_storage_before_any_aws_access(tmp_path, monkeypatch, capsys, mode):
    path = tmp_path / "campaign.json"
    path.write_text(json.dumps(spec()))
    monkeypatch.delenv("FF_S3_BUCKET", raising=False)
    monkeypatch.setenv("S3_BUCKET", "  ")
    monkeypatch.setattr(campaign, "_clients", lambda _: pytest.fail("AWS called"))
    with pytest.raises(SystemExit) as exc:
        campaign.main(["--file", str(path), "--backend", "batch", *mode])
    assert exc.value.code == 2
    assert "S3_BUCKET" in capsys.readouterr().err


@pytest.mark.parametrize(
    ("override", "args", "expected"),
    [
        ("  ", [], "from-ci"),
        (" from-env ", [], "from-env"),
        ("from-env", ["--bucket", " from-cli "], "from-cli"),
    ],
)
def test_batch_status_uses_configured_bucket(tmp_path, monkeypatch, override, args, expected):
    from botocore.exceptions import ClientError

    path = tmp_path / "campaign.json"
    path.write_text(json.dumps(spec()))
    monkeypatch.setenv("S3_BUCKET", "from-ci")
    monkeypatch.setenv("FF_S3_BUCKET", override)
    s3 = Mock()
    s3.get_object.side_effect = ClientError({"Error": {"Code": "NoSuchKey"}}, "GetObject")
    monkeypatch.setattr(campaign, "_clients", lambda _: {"s3": s3})
    with pytest.raises(ValueError, match="does not exist"):
        campaign.main(["--file", str(path), "--backend", "batch", "--status", *args])
    assert s3.get_object.call_args.kwargs["Bucket"] == expected


def test_campaign_worker_requires_the_injected_bucket(monkeypatch):
    monkeypatch.setenv("FF_CAMPAIGN_ID", "example")
    monkeypatch.setenv("FF_CAMPAIGN_UNIT", "RB-gpu")
    monkeypatch.setenv("S3_BUCKET", " ")
    monkeypatch.setattr("boto3.client", lambda *_: pytest.fail("AWS called"))
    with pytest.raises(RuntimeError, match="S3_BUCKET"):
        campaign.run_batch_entry("RB")


def test_dry_run_does_not_create_aws_clients(tmp_path, monkeypatch, capsys):
    monkeypatch.delenv("FF_S3_BUCKET", raising=False)
    monkeypatch.delenv("S3_BUCKET", raising=False)
    path = tmp_path / "campaign.json"
    path.write_text(json.dumps(spec()))
    monkeypatch.setattr(campaign, "resolve_workloads", lambda value, backend: value)
    client = Mock(side_effect=AssertionError("AWS called"))
    monkeypatch.setattr(campaign, "_clients", client)
    assert campaign.main(["--file", str(path), "--backend", "batch", "--dry-run"]) == 0
    assert not json.loads(capsys.readouterr().out)["resolved_image_and_dataset"]
    client.assert_not_called()


def test_campaign_workflow_is_dispatch_only_and_uses_the_shared_runner(tmp_path):
    import yaml

    path = Path(__file__).resolve().parents[2] / ".github/workflows/experiment-campaign.yml"
    workflow = yaml.safe_load(path.read_text())
    assert set(workflow.get("on", workflow.get(True))) == {"workflow_dispatch"}
    assert workflow["permissions"] == {"contents": "read"}
    job = workflow["jobs"]["campaign"]
    assert job["env"]["S3_BUCKET"] == "${{ secrets.S3_BUCKET }}"
    steps = {step.get("name"): step for step in job["steps"]}
    assert list(steps).index("Require artifact bucket") < list(steps).index(
        "Configure AWS credentials"
    )
    check = steps["Require artifact bucket"]["run"]
    for bucket in ("", "  ", "campaign-bucket"):
        result = subprocess.run(
            ["bash", "-ec", check], env={"S3_BUCKET": bucket}, capture_output=True
        )
        assert (result.returncode == 0) == bool(bucket.strip())
    source = tmp_path / ".cache/campaigns/example/manifest.json"
    source.parent.mkdir(parents=True)
    source.write_text(json.dumps(manifest()))
    subprocess.run(
        ["bash", "-ec", steps["Prepare controller evidence"]["run"]], cwd=tmp_path, check=True
    )
    summary = json.loads(source.with_name("manifest-summary.json").read_text())
    assert "bucket" not in summary
    assert summary["manifest_id"] == manifest()["manifest_id"]
    assert json.loads(source.read_text()) == manifest()
    uploaded = steps["Save controller evidence"]["with"]["path"]
    assert "manifest-summary.json" in uploaded
    assert "manifest.json" not in uploaded
    commands = [step["run"] for step in job["steps"] if "run" in step]
    assert any(
        "python -m src.tuning.campaign" in command and "--wait" in command for command in commands
    )
    for command in commands:
        checked = subprocess.run(["bash", "-n"], input=command, text=True, capture_output=True)
        assert checked.returncode == 0, checked.stderr


def test_batch_sdk_does_not_retry_non_idempotent_submit(monkeypatch):
    import boto3

    clients = {}

    def build(name, **kwargs):
        clients[name] = kwargs["config"]
        return Mock()

    monkeypatch.setattr(boto3, "client", build)
    campaign._clients("us-east-1")
    assert clients["batch"].retries["total_max_attempts"] == 1


def test_raw_cache_override_is_not_frozen_from_the_controller(monkeypatch):
    from src.tuning.campaign_contracts import execution_environment

    monkeypatch.setenv("FF_CACHE_DIR", "/unverified/raw")
    monkeypatch.setenv("FF_UNRELATED_SETTING", "private")
    monkeypatch.setenv("FF_NN_FIXED_EPOCHS", "12")
    frozen = execution_environment()
    assert "FF_CACHE_DIR" not in frozen and "FF_UNRELATED_SETTING" not in frozen
    assert frozen["FF_NN_FIXED_EPOCHS"] == "12"
