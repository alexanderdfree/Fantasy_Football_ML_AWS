"""Exercise the bake boundary without launching any AWS resources."""

import copy
import json
import os
import subprocess
from pathlib import Path
from unittest.mock import Mock

import pytest

pytestmark = pytest.mark.unit
ROOT = Path(__file__).resolve().parents[2]


def _cohorts(position):
    from src.evaluation import MODELS
    from src.shared.evaluation_cohorts import REFERENCE_VERSION, build_cohorts

    cohorts = build_cohorts(position, None)
    for name, row in cohorts.items():
        row.pop("reason")
        scores = (
            {"hit_rate": 0.5, "points_captured": 12.0, "lineup_regret": 3.0, "n_weeks": 3}
            if name == "weekly_actual_top24"
            else {"n": 10, "mae": 1.0, "rmse": 2.0, "bias": -0.5}
        )
        row.update(
            status="available",
            cohort_hash="c" * 64,
            n=10,
            models={m: scores.copy() for m in MODELS},
        )
    cohorts["weekly_reference_top24"].update(
        reference_version=REFERENCE_VERSION,
        reference_hash="e" * 64,
        reference_n=10,
        missing_reference_weeks=0,
    )
    return cohorts


def paired_evidence():
    from infra.batch.warm_ami import POSITIONS, TYPES
    from src.shared.registry import position_config

    state = {
        "bake": {
            "source_ami": "ami-stock",
            "candidate_ami": "ami-warm",
            "source_sha": "a" * 40,
            "image_uri": "training@digest",
        },
        "dataset_id": "b" * 64,
        "resources": [],
    }
    for kind in TYPES:
        for pair in range(3):
            for arm in ["cold", "warm"]:
                timing = {
                    "instance_id": f"{kind}-{pair}-{arm}",
                    "instance_type": kind,
                    "ami": "ami-warm" if arm == "warm" else "ami-stock",
                    "pull_seconds": 10 if arm == "warm" else 100,
                    "execution_seconds": 65,
                    "total_seconds": 180 if arm == "warm" else 300,
                }
                metrics = {
                    "gpu_name": "NVIDIA L4" if kind == "g6.xlarge" else "NVIDIA A10G",
                    "git_sha": state["bake"]["source_sha"],
                    "image_id": state["bake"]["image_uri"],
                    "phase_seconds": {"run_pipeline": 56.1},
                    "dataset_id": state["dataset_id"],
                }
                state["resources"].append(
                    {
                        "instance_type": kind,
                        "pair": pair,
                        "arm": arm,
                        "jobs": {
                            pos: {
                                "status": "SUCCEEDED",
                                "lifecycle": copy.deepcopy(timing),
                                "metrics": {
                                    **copy.deepcopy(metrics),
                                    "position": pos,
                                    "cohorts": _cohorts(pos),
                                    **{
                                        f"{name}_metrics": {
                                            key: {"mae": 1.5, "rmse": 2.0}
                                            for key in ["total", *position_config(pos).targets]
                                        }
                                        for name in ("ridge", "lgbm", "nn", "attn_nn")
                                    },
                                },
                            }
                            for pos in POSITIONS
                        },
                    }
                )
    return state


@pytest.mark.parametrize("bad", [float("inf"), float("nan"), None, -0.5, False, "absent"])
def test_matching_invalid_raw_target_errors_block_activation(bad):
    from infra.batch.warm_ami import assess

    state = paired_evidence()
    for arm in state["resources"]:
        errors = arm["jobs"]["RB"]["metrics"]["attn_nn_metrics"]
        if bad == "absent":
            del errors["rushing_yards"]
        else:
            errors["rushing_yards"]["rmse"] = bad
    assert not assess(state)["passed"]


@pytest.mark.parametrize(
    "corrupt",
    [
        lambda rows: rows["elite_top24"].clear(),
        lambda rows: rows["elite_top24"].update(scoring_components=["fantasy_points"]),
        lambda rows: rows["elite_top24"].update(cohort_hash=""),
        lambda rows: rows["elite_top24"]["models"].pop("Attention NN"),
        lambda rows: rows["elite_top24"]["models"]["NN"].update(n=0),
        lambda rows: rows["elite_top24"]["models"]["Ridge"].update(mae=float("nan")),
        lambda rows: rows["weekly_reference_top24"].pop("reference_hash"),
        lambda rows: rows["weekly_actual_top24"]["models"]["LightGBM"].update(hit_rate=None),
        lambda rows: rows["weekly_actual_top24"]["models"]["NN"].update(n_weeks=0),
        lambda rows: rows["seasonal_actual_top24"].update(status="unavailable", n=None, models={}),
    ],
)
def test_matching_but_incomplete_cohorts_cannot_authorize_activation(corrupt):
    from infra.batch.warm_ami import assess

    state = paired_evidence()
    for arm in state["resources"]:
        corrupt(arm["jobs"]["WR"]["metrics"]["cohorts"])
    assert not assess(state)["passed"]


def test_explicitly_unavailable_and_partial_cohorts_preserve_their_status():
    from infra.batch.warm_ami import _valid_cohorts
    from src.shared.evaluation_cohorts import build_cohorts

    data = _cohorts("WR")
    reference = data["weekly_reference_top24"]
    reference.update(status="partial", missing_reference_weeks=1)
    assert _valid_cohorts("WR", data)
    reference.update(missing_reference_weeks=0, short_slates=[[2025, 6]])
    data["weekly_depth_starters"].update(status="partial", unknown_membership=3)
    data["newly_promoted"].update(n=0, n_weeks=0, models={})
    assert _valid_cohorts("WR", data)
    data["newly_promoted"]["n_weeks"] = 1
    assert not _valid_cohorts("WR", data)
    data["newly_promoted"]["n_weeks"] = 0
    reference.update(short_slates=[])
    assert not _valid_cohorts("WR", data)
    reference.update(status="unavailable", reason="reference_artifact_missing", models={}, n=None)
    assert _valid_cohorts("WR", data)
    assert not _valid_cohorts("WR", build_cohorts("WR", None))


def test_live_cohort_builder_handles_empty_subgroups_and_partial_membership():
    import pandas as pd

    from infra.batch.warm_ami import _valid_cohorts
    from src.evaluation import MODEL_COLUMNS
    from src.shared.evaluation_cohorts import REFERENCE_VERSION, build_cohorts

    players = pd.DataFrame(
        {
            "player_id": [f"p{i}" for i in range(30)],
            "position": "WR",
            "season": 2025,
            "week": 1,
            "fantasy_points": range(30),
            "receiving_yards": range(30),
            "receiving_tds": 0,
            "receptions": 0,
            "fumbles_lost": 0,
            "entry_year": 2020,
            "depth_chart_rank": [1, 2, -1] * 10,
            **{name: range(30) for name in MODEL_COLUMNS.values()},
        }
    )
    reference = players.head(16).assign(
        reference_version=REFERENCE_VERSION, reference_rank=range(1, 17)
    )
    rows = build_cohorts("WR", players, reference=reference)
    assert rows["weekly_depth_starters"]["status"] == "partial"
    assert rows["weekly_reference_top24"]["short_slates"] == [[2025, 1]]
    assert rows["rookie"]["n"] == 0
    assert _valid_cohorts("WR", rows)
    rows.pop("weekly_depth_starters")
    assert not _valid_cohorts("WR", rows)


def test_canary_requires_separate_cold_hosts_full_coverage_and_measured_savings():
    from infra.batch.warm_ami import assess

    assert assess(paired_evidence())["passed"]
    missing = paired_evidence()
    missing["resources"].pop()
    assert not assess(missing)["passed"]
    reused = paired_evidence()
    reused["resources"][1]["jobs"]["RB"]["lifecycle"]["instance_id"] = reused["resources"][0][
        "jobs"
    ]["RB"]["lifecycle"]["instance_id"]
    assert any("reused" in error for error in assess(reused)["errors"])


@pytest.mark.parametrize(
    "mutation",
    [
        lambda state: [
            r["jobs"]["RB"]["lifecycle"].update(pull_seconds=80)
            for r in state["resources"]
            if r["arm"] == "warm"
        ],
        lambda state: [
            r["jobs"]["RB"]["lifecycle"].update(total_seconds=500)
            for r in state["resources"]
            if r["arm"] == "warm"
        ],
        lambda state: state["resources"][1]["jobs"]["K"]["metrics"]["nn_metrics"]["total"].update(
            mae=1.6
        ),
        lambda state: state["resources"][1]["jobs"]["DST"]["metrics"]["cohorts"]["elite_top24"][
            "models"
        ]["NN"].update(mae=1.2),
        lambda state: state["resources"][0]["jobs"]["RB"]["lifecycle"].pop("total_seconds"),
        lambda state: state["resources"][0]["jobs"]["RB"]["lifecycle"].pop("execution_seconds"),
        lambda state: state["resources"][0]["jobs"]["RB"]["metrics"].pop("phase_seconds"),
        lambda state: state["resources"][0]["jobs"]["RB"]["metrics"]["phase_seconds"].update(
            run_pipeline=float("nan")
        ),
        lambda state: [r["jobs"].pop("K") for r in state["resources"]],
        lambda state: state["resources"].append(copy.deepcopy(state["resources"][0])),
        lambda state: state["resources"][0]["jobs"]["QB"].update(status="FAILED"),
        lambda state: state["resources"][1]["jobs"]["TE"]["lifecycle"].update(ami="ami-stock"),
        lambda state: state["resources"][1]["jobs"]["K"]["metrics"].update(gpu_name="NVIDIA A10G"),
        lambda state: state["resources"][1]["jobs"]["DST"]["metrics"].update(position="K"),
        lambda state: state["resources"][1]["jobs"]["WR"]["metrics"].update(dataset_id="old"),
        lambda state: state["resources"][1]["jobs"]["TE"]["metrics"].update(git_sha="stale"),
        lambda state: state["resources"][1]["jobs"]["K"]["metrics"].update(image_id="cpu@digest"),
        lambda state: [r["jobs"]["K"]["metrics"].pop("cohorts") for r in state["resources"]],
        lambda state: [
            r["jobs"]["WR"]["metrics"]["cohorts"].pop("weekly_reference_top24")
            for r in state["resources"]
        ],
        lambda state: [r["jobs"]["QB"]["metrics"].pop("nn_metrics") for r in state["resources"]],
    ],
)
def test_failed_canary_gate_is_not_accepted(mutation):
    from infra.batch.warm_ami import assess

    state = paired_evidence()
    mutation(state)
    assert not assess(state)["passed"]


@pytest.mark.parametrize("slower", ["pipeline", "execution"])
def test_image_pull_savings_cannot_hide_cold_execution_regressions(slower):
    from infra.batch.warm_ami import assess

    state = paired_evidence()
    for resource in state["resources"]:
        if resource["arm"] == "warm" and resource["instance_type"] == "g5.xlarge":
            rb = resource["jobs"]["RB"]
            if slower == "pipeline":
                rb["metrics"]["phase_seconds"]["run_pipeline"] += 6
            else:
                rb["lifecycle"]["execution_seconds"] += 6
    result = assess(state)
    assert not result["passed"]
    assert any(f"median {slower}" in message for message in result["errors"])
    times = result["timings"]["g5.xlarge"]
    assert times["paired_pull_savings_seconds"] == [90] * 3
    assert times[f"paired_{slower}_savings_seconds"] == [-6] * 3


def test_branch_canary_uses_explicit_template_but_only_the_verified_gpu_executable(tmp_path):
    from infra.batch.warm_ami import job_definition

    batch, s3 = Mock(), Mock()
    source = {
        "jobDefinitionName": "ff-training-job",
        "revision": 42,
        "status": "ACTIVE",
        "jobDefinitionArn": "arn:ff-training-job:42",
        "containerProperties": {
            "image": "gpu:" + "b" * 40,
            "memory": 15000,
            "environment": [
                {"name": "FF_MODEL_S3_PREFIX", "value": "models"},
                {"name": "S3_BUCKET", "value": "other"},
                {"name": "FF_BUILD_PLAN_ID", "value": "other"},
                {"name": "FF_PUBLICATION_INTENT", "value": "other"},
                {"name": "FF_CUDA_GRAPH", "value": "0"},
                {"name": "FF_AMP_DTYPE", "value": "fp16"},
            ],
        },
    }
    batch.describe_job_definitions.return_value = {"jobDefinitions": [source]}
    batch.register_job_definition.return_value = {"jobDefinitionArn": "arn:ff-ami-test:1"}
    state = {"id": "ff-ami-test", "bucket": "test"}
    bake = paired_evidence()["bake"]
    binding = job_definition(
        {"batch": batch, "s3": s3}, bake, state, tmp_path / "state.json", template_revision=42
    )
    s3.get_object.assert_not_called()
    assert state["template_definition"] == "arn:ff-training-job:42"
    kwargs = batch.register_job_definition.call_args.kwargs
    assert kwargs["jobDefinitionName"] == state["id"]
    assert kwargs["containerProperties"] == {
        "memory": 15000,
        "image": bake["image_uri"],
        "environment": [
            {"name": "FF_CUDA_GRAPH", "value": "0"},
            {"name": "FF_AMP_DTYPE", "value": "fp16"},
        ],
    }
    assert binding["image_sha"] == bake["source_sha"]
    assert binding["gpu_definition"] == "arn:ff-ami-test:1"
    assert binding["gpu_image"] == bake["image_uri"]
    with pytest.raises(ValueError, match="positive"):
        job_definition({}, bake, state, tmp_path / "state.json", template_revision=0)


def test_worker_binding_follows_effective_graph_override_and_rejects_drift(monkeypatch):
    from infra.batch import warm_ami

    monkeypatch.setenv("FF_CUDA_GRAPH", "0")
    monkeypatch.delenv("FF_CUDA_GRAPH_FULL", raising=False)
    monkeypatch.delenv("FF_FEATURE_CACHE_DISABLE", raising=False)
    monkeypatch.delenv("FF_FEATHER_CACHE_DISABLE", raising=False)
    batch, s3 = Mock(), Mock()
    sha = "a" * 40
    s3.get_object.return_value = {"Body": Mock(read=Mock(return_value=b"13"))}
    props = {
        "image": "gpu:" + sha,
        "memory": 15000,
        "environment": [
            {"name": "FF_AMP_DTYPE", "value": "fp16"},
            {"name": "FF_CUDA_GRAPH", "value": "1"},
        ],
    }
    definition = {
        "jobDefinitionName": "ff-training-job",
        "revision": 13,
        "status": "ACTIVE",
        "jobDefinitionArn": "arn:ff-training-job:13",
        "containerProperties": props,
    }
    batch.describe_job_definitions.return_value = {"jobDefinitions": [definition]}
    aws = {"batch": batch, "s3": s3}
    fingerprint = warm_ami._worker_fingerprint(props)
    evidence = {"bucket": "training", "worker_fingerprint": fingerprint}
    warm_ami._verify_worker_settings(aws, evidence, {"image_sha": sha})
    observed = copy.deepcopy(props)
    observed["environment"][1]["value"] = "0"
    observed["environment"].extend(
        [
            {"name": "LOG_EVERY", "value": "1"},
            {"name": "FF_MODEL_S3_PREFIX", "value": "experiments/private"},
        ]
    )
    assert warm_ami._worker_fingerprint(observed, observed=True) == fingerprint
    assert warm_ami._worker_fingerprint(props, observed=True) != fingerprint
    monkeypatch.delenv("FF_CUDA_GRAPH")
    with pytest.raises(ValueError, match="settings differ"):
        warm_ami._verify_worker_settings(aws, evidence, {"image_sha": sha})
    monkeypatch.setenv("FF_CUDA_GRAPH", "0")
    props["environment"][0]["value"] = "bf16"
    with pytest.raises(ValueError, match="settings differ"):
        warm_ami._verify_worker_settings(aws, evidence, {"image_sha": sha})
    with pytest.raises(ValueError, match="No measured"):
        warm_ami._verify_worker_settings(aws, {}, {"image_sha": sha})


def test_canary_rejects_mismatched_worker_fingerprint():
    from infra.batch.warm_ami import assess

    state = paired_evidence()
    state["worker_fingerprint"] = "worker"
    for arm in state["resources"]:
        for job in arm["jobs"].values():
            job["worker_fingerprint"] = "worker"
    assert assess(state)["passed"]
    state["resources"][0]["jobs"]["WR"]["worker_fingerprint"] = "other"
    assert not assess(state)["passed"]


def _mock_activation_preflight(warm_ami, monkeypatch):
    monkeypatch.setattr(warm_ami, "validate_bake", lambda *a: None)
    monkeypatch.setattr(
        warm_ami, "freshness", lambda *a, **kw: {"fresh": True, "current_image": {}}
    )
    monkeypatch.setattr(warm_ami, "_verify_worker_settings", lambda *a: None)


def test_numeric_template_version_preserves_existing_userdata():
    from infra.batch.warm_ami import template

    ec2 = Mock()
    ec2.describe_launch_template_versions.return_value = {
        "LaunchTemplateVersions": [
            {
                "LaunchTemplateId": "lt-one",
                "VersionNumber": 17,
                "LaunchTemplateData": {"UserData": "existing"},
            }
        ]
    }
    selected, data = template(
        ec2, {"launchTemplate": {"launchTemplateName": "current", "version": "$Latest"}}
    )
    assert selected == {"launchTemplateId": "lt-one", "version": "17"}
    assert data == {"UserData": "existing"}


@pytest.mark.parametrize("lost_snapshot", [True, False])
def test_activation_preserves_measured_snapshots_before_changing_the_fleet(
    monkeypatch, tmp_path, lost_snapshot
):
    from infra.batch import warm_ami

    ec2, evidence = Mock(), paired_evidence()
    batch, ecs = Mock(), Mock()
    aws = {"batch": batch, "ec2": ec2, "ecs": ecs, "ecr": Mock(), "ssm": Mock()}
    ecs.list_tasks.return_value = {"taskArns": []}
    original = {"launchTemplateId": "lt-zero", "version": "7"}
    selected = {**original, "version": "8"}
    current = {
        "status": "VALID",
        "state": "ENABLED",
        "ecsClusterArn": "cluster",
        "computeResources": {
            "type": "SPOT",
            "minvCpus": 0,
            "maxvCpus": 64,
            "desiredvCpus": 0,
            "instanceTypes": list(warm_ami.TYPES),
            "subnets": ["subnet"],
            "securityGroupIds": ["sg"],
            "launchTemplate": original,
        },
    }
    deployed = copy.deepcopy(current)
    deployed["computeResources"]["launchTemplate"] = selected
    existing = {"DeviceName": "/dev/sdb", "Ebs": {"SnapshotId": "snap-extra", "VolumeSize": 50}}
    previous_data = {"BlockDeviceMappings": [existing]}
    expected = {
        "ImageId": evidence["bake"]["candidate_ami"],
        "BlockDeviceMappings": [existing],
    }
    evidence["template_identity"] = warm_ami.template_identity(previous_data)
    created = copy.deepcopy(expected)
    if lost_snapshot:
        del created["BlockDeviceMappings"][0]["Ebs"]["SnapshotId"]
    batch.describe_compute_environments.side_effect = [
        {"computeEnvironments": [ce]}
        for ce in (current, current, deployed, deployed, deployed, current)
    ]
    ec2.describe_launch_template_versions.side_effect = lambda LaunchTemplateId, Versions: {
        "LaunchTemplateVersions": [
            {
                "LaunchTemplateId": LaunchTemplateId,
                "VersionNumber": int(Versions[0]),
                "LaunchTemplateData": created if Versions == ["8"] else previous_data,
            }
        ]
    }
    ec2.create_launch_template_version.return_value = {
        "LaunchTemplateVersion": {"LaunchTemplateId": "lt-zero", "VersionNumber": 8}
    }
    _mock_activation_preflight(warm_ami, monkeypatch)
    receipt = tmp_path / "activation.json"
    if lost_snapshot:
        with pytest.raises(RuntimeError, match="Created launch template differs"):
            warm_ami.activate(aws, evidence, receipt)
        batch.update_compute_environment.assert_not_called()
        return
    warm_ami.activate(aws, evidence, receipt)
    ec2.create_launch_template_version.assert_called_once_with(
        LaunchTemplateId="lt-zero", SourceVersion="7", LaunchTemplateData=expected
    )
    saved = json.loads(receipt.read_text())
    assert saved["verified"] and saved["selected_template"] == selected
    warm_ami.activate(aws, saved, tmp_path / "rollback.json", rollback=True)
    assert (
        batch.update_compute_environment.call_args.kwargs["computeResources"]["launchTemplate"]
        == original
    )


@pytest.mark.parametrize("registration_pending", [False, True])
def test_explicit_recovery_deregisters_only_the_final_owned_active_definition(
    tmp_path, monkeypatch, registration_pending
):
    from infra.batch import warm_ami

    batch = Mock()
    aws = {"batch": batch, "ec2": Mock()}
    monkeypatch.setattr(warm_ami, "clients", lambda _: aws)
    state = {"id": "ff-ami-owned", "resources": [], "registration_pending": registration_pending}
    if not registration_pending:
        state["job_definition"] = "arn:ours"
    path = tmp_path / "canary.json"
    path.write_text(json.dumps(state))
    definition = {
        "status": "ACTIVE",
        "jobDefinitionName": state["id"],
        "jobDefinitionArn": "arn:ours",
        "tags": {"ff-warm-ami-run": state["id"], "ff-purpose": "warm-ami-canary"},
    }
    batch.describe_job_definitions.return_value = {"jobDefinitions": [definition]}
    warm_ami.cleanup(aws, state, path)  # intermediate pair
    batch.deregister_job_definition.assert_not_called()
    warm_ami.main(["cleanup", "--input", str(path)])
    batch.deregister_job_definition.assert_called_once_with(jobDefinition="arn:ours")
    if registration_pending:
        batch.describe_job_definitions.assert_called_once_with(
            jobDefinitionName=state["id"], status="ACTIVE"
        )
    else:
        batch.describe_job_definitions.assert_called_once_with(jobDefinitions=["arn:ours"])
    definition["status"] = "INACTIVE"
    warm_ami.main(["cleanup", "--input", str(path)])
    batch.deregister_job_definition.assert_called_once()
    definition.update(status="ACTIVE", tags={})
    with pytest.raises(ValueError, match="unowned canary definition"):
        warm_ami.main(["cleanup", "--input", str(path)])
    batch.deregister_job_definition.assert_called_once()


def test_final_cleanup_attempts_definition_cleanup_after_teardown_failure(tmp_path, monkeypatch):
    from infra.batch import warm_ami

    monkeypatch.setattr(warm_ami, "cleanup", Mock(side_effect=RuntimeError("queue cleanup")))
    monkeypatch.setattr(warm_ami, "deregister_owned_definition", Mock())
    state = {"job_definition": "arn:ours"}
    with pytest.raises(RuntimeError, match="queue cleanup"):
        warm_ami.cleanup_run({"batch": "batch"}, state, tmp_path / "state.json")
    warm_ami.deregister_owned_definition.assert_called_once_with("batch", state)


def test_cleanup_cannot_touch_another_runs_resources(tmp_path):
    from infra.batch.warm_ami import cleanup

    batch, ec2 = Mock(), Mock()
    batch.describe_compute_environments.return_value = {
        "computeEnvironments": [{"tags": {"ff-warm-ami-run": "another-run"}}]
    }
    batch.describe_job_queues.return_value = {"jobQueues": []}
    state = {"id": "our-run", "resources": [{"name": "unrelated", "jobs": {}}]}
    with pytest.raises(ValueError, match="not owned"):
        cleanup({"batch": batch, "ec2": ec2}, state, tmp_path / "state.json")
    batch.delete_compute_environment.assert_not_called()
    batch.terminate_job.assert_not_called()
    ec2.delete_launch_template.assert_not_called()


@pytest.mark.parametrize("queue, name", [("other", "ours-RB"), ("our-queue", "other-job")])
def test_cleanup_checks_job_ownership_before_terminating(tmp_path, queue, name):
    from infra.batch.warm_ami import cleanup

    batch, ec2 = Mock(), Mock()
    batch.describe_compute_environments.return_value = {"computeEnvironments": []}
    batch.describe_job_queues.return_value = {
        "jobQueues": [{"tags": {"ff-warm-ami-run": "ours"}, "jobQueueArn": "our-queue"}]
    }
    ec2.describe_launch_templates.return_value = {"LaunchTemplates": []}
    batch.describe_jobs.return_value = {
        "jobs": [{"jobQueue": queue, "jobName": name, "status": "RUNNING"}]
    }
    job = {"job_name": "ours-RB", "job_id": "wrong-job-id"}
    state = {"id": "ours", "resources": [{"name": "ours", "jobs": {"RB": job}}]}
    with pytest.raises(ValueError, match="outside the owned canary"):
        cleanup({"batch": batch, "ec2": ec2}, state, tmp_path / "state.json")
    batch.terminate_job.assert_not_called()
    batch.update_job_queue.assert_not_called()


def test_canary_pins_its_bucket_for_registration_and_submission(tmp_path, monkeypatch):
    from infra.batch import warm_ami
    from src.batch import launch

    monkeypatch.setenv("FF_S3_BUCKET", "unrelated-launcher-bucket")
    monkeypatch.setenv("S3_BUCKET", "unrelated-worker-bucket")
    monkeypatch.setenv("FF_CUDA_GRAPH", "0")
    monkeypatch.setenv("FF_CUDA_GRAPH_FULL", "0")
    monkeypatch.setenv("FF_BUILD_PLAN_ID", "production")
    monkeypatch.setenv("FF_REQUIRE_BUILD_PLAN", "1")
    monkeypatch.setenv("FF_FEATURE_CACHE_DISABLE", "1")
    source = Mock()
    monkeypatch.setattr("src.artifacts.source.register_source", source)
    aws = {"batch": Mock(), "s3": Mock()}
    aws["batch"].submit_job.return_value = {"jobId": "example"}
    state = {**paired_evidence(), "id": "run", "bucket": "canary-bucket"}
    state["execution"] = {"source_sha": "d" * 40, "image_uri": "training@new-code"}
    owned = {"name": "private-queue", "jobs": {}}
    binding = {
        "image_sha": state["execution"]["source_sha"],
        "gpu_definition": "ff-canary:1",
        "gpu_image": state["execution"]["image_uri"],
        "cpu_definition": "",
    }
    warm_ami.submit(aws, state, tmp_path / "state.json", owned, "RB", binding)
    assert source.call_args.args[1] == "canary-bucket"
    request = aws["batch"].submit_job.call_args.kwargs
    assert request["jobQueue"] == owned["name"]
    env = {v["name"]: v["value"] for v in request["containerOverrides"]["environment"]}
    assert env["S3_BUCKET"] == "canary-bucket"
    assert env["FF_CUDA_GRAPH"] == env["FF_CUDA_GRAPH_FULL"] == "0"
    assert env["FF_FEATURE_CACHE_DISABLE"] == "1"
    assert "FF_BUILD_PLAN_ID" not in env and "FF_REQUIRE_BUILD_PLAN" not in env
    assert os.environ["FF_BUILD_PLAN_ID"] == "production"
    assert env["FF_TRAIN_IMAGE_ID"] == state["execution"]["image_uri"]
    assert env["FF_TRAIN_GIT_SHA"] == source.call_args.args[3] == state["execution"]["source_sha"]
    assert launch.launch_bucket() == "unrelated-launcher-bucket"


def test_operator_workflow_is_manual_and_its_shell_blocks_parse():
    import yaml

    workflow = yaml.safe_load((ROOT / ".github/workflows/warm-ami.yml").read_text())
    assert set(workflow.get("on", workflow.get(True))) == {"workflow_dispatch"}
    assert workflow["permissions"] == {"contents": "read"}
    assert workflow["jobs"]["warm-ami"]["env"]["S3_BUCKET"] == "${{ secrets.S3_BUCKET }}"
    production = yaml.safe_load((ROOT / ".github/workflows/train-batch.yml").read_text())
    submission = next(
        step for step in production["jobs"]["train"]["steps"] if step.get("id") == "train"
    )
    for key in (
        "FF_CUDA_GRAPH",
        "FF_CUDA_GRAPH_FULL",
        "FF_FEATURE_CACHE_DISABLE",
        "FF_FEATHER_CACHE_DISABLE",
    ):
        assert workflow["jobs"]["warm-ami"]["env"][key] == submission["env"][key]
    assert not any(
        "upload-artifact" in step.get("uses", "") for step in workflow["jobs"]["warm-ami"]["steps"]
    )
    for step in workflow["jobs"]["warm-ami"]["steps"]:
        if "run" in step:
            checked = subprocess.run(
                ["bash", "-n"], input=step["run"], text=True, capture_output=True
            )
            assert checked.returncode == 0, checked.stderr
    assert "--checkpoint-prefix" in (ROOT / ".github/workflows/warm-ami.yml").read_text()


def test_manual_canary_forwards_branch_pins_to_the_controller(tmp_path):
    import yaml

    workflow = yaml.safe_load((ROOT / ".github/workflows/warm-ami.yml").read_text())
    job = workflow["jobs"]["warm-ami"]
    assert job["env"]["TEMPLATE_REVISION"] == "${{ inputs.template_revision }}"
    assert job["env"]["IMAGE_SHA"] == "${{ inputs.image_sha }}"
    command = next(
        step["run"] for step in job["steps"] if step.get("name") == "Execute selected operation"
    )
    sha = "a" * 40
    (tmp_path / "warm-ami").mkdir()
    result = subprocess.run(
        ["bash", "-eu", "-c", 'python() { printf "%s\\n" "$@"; }\n' + command],
        env={
            **os.environ,
            "ACTION": "canary",
            "IMAGE_SHA": sha,
            "TEMPLATE_REVISION": "123",
            "RUNNER_TEMP": str(tmp_path),
            "SMOKE": "false",
            "DATA_RELEASE": "b" * 64,
            "AWS_REGION": "us-east-1",
            "S3_BUCKET": "fixture",
            "CONTROL_PREFIX": "experiments/warm-ami/control/1-1",
        },
        text=True,
        capture_output=True,
        check=True,
    )
    assert result.stdout == ""
    args = (tmp_path / "warm-ami/operator.log").read_text().splitlines()
    assert args[args.index("--image-sha") + 1] == sha
    assert args[args.index("--template-revision") + 1] == "123"


@pytest.mark.parametrize("explicit", [False, True])
@pytest.mark.parametrize("wrong", ["fingerprint", "file"])
def test_canary_requires_exact_producer_before_allocation(monkeypatch, tmp_path, explicit, wrong):
    from infra.batch import warm_ami
    from src.data import release
    from src.scripts import wait_data_release

    expected = {"src/data/input.py": "a" * 64}
    bake = paired_evidence()["bake"]
    inventory = {
        "producer": expected.copy(),
        "data_producer_sha256": release.producer_fingerprint(expected),
    }
    if wrong == "fingerprint":
        inventory["data_producer_sha256"] = release.producer_fingerprint(
            {**expected, "extra": "b" * 64}
        )
    else:
        inventory["producer"]["src/data/input.py"] = "c" * 64
    monkeypatch.setattr(warm_ami, "validate_bake", lambda *a: None)
    monkeypatch.setattr(warm_ami, "execution_image", lambda *a: bake)
    monkeypatch.setattr(wait_data_release, "producer_hashes_at_revision", lambda _: expected)
    select = Mock(return_value=("b" * 64, inventory))
    monkeypatch.setattr(
        release, "resolve_release" if explicit else "resolve_compatible_release", select
    )
    batch = Mock()
    batch.describe_compute_environments.return_value = {
        "computeEnvironments": [{"status": "VALID", "computeResources": {"type": "SPOT"}}]
    }
    aws = {"batch": batch, "s3": Mock(), "ec2": Mock()}
    with pytest.raises(ValueError, match="producer"):
        warm_ami.canary(
            aws, bake, tmp_path / "state.json", "fixture", "b" * 64 if explicit else "", 60
        )
    batch.register_job_definition.assert_not_called()
    batch.create_compute_environment.assert_not_called()
    assert not (tmp_path / "state.json").exists()


def test_canary_requires_a_bucket_before_contacting_aws(tmp_path, monkeypatch):
    from infra.batch import warm_ami

    manifest = tmp_path / "bake.json"
    manifest.write_text("{}")
    monkeypatch.delenv("S3_BUCKET", raising=False)
    monkeypatch.setattr(warm_ami, "clients", lambda _: pytest.fail("contacted AWS"))
    with pytest.raises(SystemExit) as error:
        warm_ami.main(["canary", "--input", str(manifest), "--output", str(tmp_path / "out")])
    assert error.value.code == 2


def test_cleanup_deletes_invalid_disabled_environment(tmp_path):
    from infra.batch.warm_ami import cleanup

    batch, ec2 = Mock(), Mock()
    invalid = {"status": "INVALID", "state": "DISABLED", "tags": {"ff-warm-ami-run": "ours"}}
    batch.describe_compute_environments.side_effect = [
        {"computeEnvironments": [invalid]},
        {"computeEnvironments": [invalid]},
        {"computeEnvironments": []},
    ]
    batch.describe_job_queues.return_value = {"jobQueues": []}
    ec2.describe_launch_templates.return_value = {"LaunchTemplates": []}
    state = {"id": "ours", "resources": [{"name": "our-ce", "jobs": {}}]}
    cleanup({"batch": batch, "ec2": ec2}, state, tmp_path / "state.json")
    batch.delete_compute_environment.assert_called_once_with(computeEnvironment="our-ce")
    assert state["resources"][0]["cleaned"]


def test_cleanup_already_deleted_template_does_not_block_other_resources(tmp_path):
    from botocore.exceptions import ClientError

    from infra.batch.warm_ami import cleanup

    batch, ec2 = Mock(), Mock()
    batch.describe_compute_environments.return_value = {"computeEnvironments": []}
    batch.describe_job_queues.return_value = {"jobQueues": []}
    ec2.describe_launch_templates.side_effect = [
        ClientError(
            {"Error": {"Code": "InvalidLaunchTemplateId.NotFoundException"}},
            "DescribeLaunchTemplates",
        ),
        {
            "LaunchTemplates": [
                {
                    "LaunchTemplateId": "lt-two",
                    "Tags": [{"Key": "ff-warm-ami-run", "Value": "ours"}],
                }
            ]
        },
    ]
    ec2.delete_launch_template.side_effect = ClientError(
        {"Error": {"Code": "InvalidLaunchTemplateId.NotFoundException"}}, "DeleteLaunchTemplate"
    )
    state = {
        "id": "ours",
        "resources": [
            {"name": name, "jobs": {}, "launch_template": template}
            for name, template in [("one", "lt-one"), ("two", "lt-two")]
        ],
    }
    cleanup({"batch": batch, "ec2": ec2}, state, tmp_path / "state.json")
    assert all(row["cleaned"] for row in state["resources"])
    ec2.delete_launch_template.assert_called_once_with(LaunchTemplateId="lt-two")


def test_cleanup_verifies_even_a_recorded_templates_live_ownership(tmp_path):
    from infra.batch.warm_ami import cleanup

    batch, ec2 = Mock(), Mock()
    batch.describe_compute_environments.return_value = {"computeEnvironments": []}
    batch.describe_job_queues.return_value = {"jobQueues": []}
    ec2.describe_launch_templates.return_value = {
        "LaunchTemplates": [{"LaunchTemplateId": "lt-other", "Tags": []}]
    }
    state = {
        "id": "ours",
        "resources": [{"name": "gone", "jobs": {}, "launch_template": "lt-other"}],
    }
    with pytest.raises(ValueError, match="unowned launch template"):
        cleanup({"batch": batch, "ec2": ec2}, state, tmp_path / "state.json")
    ec2.delete_launch_template.assert_not_called()


def test_cleanup_checkpoints_other_arms_and_reports_each_failure(tmp_path):
    from infra.batch.warm_ami import cleanup

    batch, ec2 = Mock(), Mock()
    batch.describe_compute_environments.side_effect = [
        TimeoutError("first arm timed out"),
        {"computeEnvironments": []},
        {"computeEnvironments": [{"tags": {"ff-warm-ami-run": "another"}}]},
    ]
    batch.describe_job_queues.return_value = {"jobQueues": []}
    ec2.describe_launch_templates.return_value = {
        "LaunchTemplates": [
            {"LaunchTemplateId": "lt-two", "Tags": [{"Key": "ff-warm-ami-run", "Value": "ours"}]}
        ]
    }
    state = {
        "id": "ours",
        "resources": [{"name": name, "jobs": {}} for name in ("one", "two", "three")],
    }
    path = tmp_path / "state.json"
    with pytest.raises(ExceptionGroup) as result:
        cleanup({"batch": batch, "ec2": ec2}, state, path)
    assert [type(e) for e in result.value.exceptions] == [TimeoutError, ValueError]
    assert [r.get("cleaned", False) for r in json.loads(path.read_text())["resources"]] == [
        False,
        True,
        False,
    ]
    ec2.delete_launch_template.assert_called_once_with(LaunchTemplateId="lt-two")
    batch.delete_compute_environment.assert_not_called()


@pytest.mark.parametrize("original_state", ["ENABLED", "DISABLED"])
def test_invalid_idle_fleet_rollback_recovers_original_template_and_state(tmp_path, original_state):
    from infra.batch.warm_ami import activate

    batch, ec2, ecs = Mock(), Mock(), Mock()
    aws = {"batch": batch, "ec2": ec2, "ecs": ecs}
    target = {"launchTemplateId": "lt-a", "version": "7"}
    selected = {"launchTemplateId": "lt-a", "version": "8"}
    original = {
        "status": "VALID",
        "state": original_state,
        "ecsClusterArn": "cluster",
        "computeEnvironmentArn": "fleet",
        "computeResources": {
            "type": "SPOT",
            "minvCpus": 0,
            "maxvCpus": 64,
            "desiredvCpus": 0,
            "instanceTypes": ["g6.xlarge", "g5.xlarge"],
            "subnets": ["subnet-one"],
            "securityGroupIds": ["sg-one"],
            "launchTemplate": target,
        },
    }
    failed = copy.deepcopy(original)
    failed["status"] = "INVALID"
    failed["computeResources"]["launchTemplate"] = selected
    receipt = {
        "rollback": False,
        "previous_environment": original,
        "previous_template": target,
        "selected_template": selected,
        "candidate_ami": "ami-warm",
    }
    ec2.describe_launch_template_versions.side_effect = lambda LaunchTemplateId, Versions: {
        "LaunchTemplateVersions": [
            {
                "LaunchTemplateId": LaunchTemplateId,
                "VersionNumber": int(Versions[0]),
                "LaunchTemplateData": {"ImageId": "ami-warm" if Versions == ["8"] else "ami-old"},
            }
        ]
    }
    batch.describe_compute_environments.return_value = {"computeEnvironments": [failed]}
    ecs.list_tasks.return_value = {"taskArns": []}
    out = tmp_path / "rollback.json"
    with pytest.raises(RuntimeError, match="valid"):
        activate(aws, paired_evidence(), out)
    with pytest.raises(ValueError, match="original activation receipt"):
        activate(aws, {**receipt, "candidate_ami": "other"}, out, rollback=True)
    with pytest.raises(ValueError, match="active template changed"):
        activate(aws, {**receipt, "selected_template": target}, out, rollback=True)
    ecs.list_tasks.return_value = {"taskArns": ["busy"]}
    with pytest.raises(RuntimeError, match="GPU jobs"):
        activate(aws, receipt, out, rollback=True)
    batch.update_compute_environment.assert_not_called()

    ecs.list_tasks.return_value = {"taskArns": []}
    responses = [failed, failed]
    if original_state == "ENABLED":
        responses.append({**failed, "state": "DISABLED"})
    restored = copy.deepcopy(original)
    restored["state"] = "DISABLED"
    restored["computeResources"]["instanceTypes"].reverse()
    responses.append(restored)
    if original_state == "ENABLED":
        responses.append(original)
    batch.describe_compute_environments.side_effect = [
        {"computeEnvironments": [row]} for row in responses
    ]
    activate(aws, receipt, out, rollback=True)
    changes = [c.kwargs for c in batch.update_compute_environment.call_args_list]
    assert [c.get("state") for c in changes] == (
        ["DISABLED", None, "ENABLED"] if original_state == "ENABLED" else [None]
    )
    update = next(c for c in changes if "computeResources" in c)
    assert update["computeResources"]["launchTemplate"] == target
    assert not update["updatePolicy"]["terminateJobsOnUpdate"]
    assert json.loads(out.read_text())["verified"]


@pytest.mark.parametrize("rollback", [True, False])
@pytest.mark.parametrize("change", ["task", "capacity", "template", "status", "types"])
def test_rollout_rechecks_idle_fleet_after_saving_receipt(rollback, change, tmp_path, monkeypatch):
    from infra.batch import warm_ami

    batch, ec2, ecs = Mock(), Mock(), Mock()
    aws = {"batch": batch, "ec2": ec2, "ecs": ecs, "ecr": Mock(), "ssm": Mock()}
    old = {"launchTemplateId": "lt-old", "version": "7"}
    current = {
        "status": "VALID",
        "state": "ENABLED",
        "ecsClusterArn": "cluster",
        "computeResources": {
            "type": "SPOT",
            "minvCpus": 0,
            "maxvCpus": 64,
            "securityGroupIds": ["sg-test"],
            "subnets": ["subnet-test"],
            "desiredvCpus": 0,
            "instanceTypes": list(warm_ami.TYPES),
            "launchTemplate": old,
        },
    }
    live = copy.deepcopy(current)
    if change == "status":
        live["status"] = "UPDATING"
    if change == "capacity":
        live["computeResources"]["desiredvCpus"] = 4
    if change == "types":
        live["computeResources"]["instanceTypes"].append("other")
    batch.describe_compute_environments.side_effect = [
        {"computeEnvironments": [ce]} for ce in (current, live)
    ]
    ecs.list_tasks.side_effect = [
        {"taskArns": []},
        {"taskArns": ["training"] if change == "task" else []},
    ]
    evidence = paired_evidence()
    evidence.update(
        template_identity=warm_ami.template_identity({}),
        rollback=False,
        selected_template=old,
        previous_template={},
    )
    target = {"launchTemplateId": "lt-old", "version": "8"}
    ec2.create_launch_template_version.return_value = {
        "LaunchTemplateVersion": {"LaunchTemplateId": "lt-old", "VersionNumber": 8}
    }
    resolved = [(old, {})]
    if not rollback:
        resolved.append((target, {"ImageId": "ami-warm"}))
    resolved.append((old, {"UserData": "changed"} if change == "template" else {}))
    monkeypatch.setattr(warm_ami, "template", Mock(side_effect=resolved))
    _mock_activation_preflight(warm_ami, monkeypatch)
    receipt = tmp_path / "receipt.json"
    with pytest.raises(RuntimeError, match="GPU"):
        warm_ami.activate(aws, evidence, receipt, rollback=rollback)
    assert not json.loads(receipt.read_text()).get("verified")
    batch.update_compute_environment.assert_not_called()


def test_stock_rollback_explicitly_removes_template_and_refreshes_ami(tmp_path, monkeypatch):
    from infra.batch import warm_ami

    selected = {"launchTemplateId": "lt-current", "version": "4"}
    resources = {
        "type": "SPOT",
        "minvCpus": 0,
        "maxvCpus": 64,
        "desiredvCpus": 0,
        "instanceTypes": ["g6.xlarge", "g5.xlarge"],
        "subnets": ["subnet-one"],
        "securityGroupIds": ["sg-one"],
    }
    current = {"status": "VALID", "ecsClusterArn": "cluster", "computeResources": resources}
    batch, ec2, ecs = Mock(), Mock(), Mock()
    batch.describe_compute_environments.return_value = {"computeEnvironments": [current]}
    ecs.list_tasks.return_value = {"taskArns": []}
    monkeypatch.setattr(
        warm_ami, "template", Mock(side_effect=[(selected, {}), (selected, {}), ({}, {})])
    )
    monkeypatch.setattr(warm_ami, "wait_until", lambda *args, **kwargs: current)
    evidence = {
        "selected_template": selected,
        "previous_template": {},
        "candidate_ami": "ami-warm",
        "rollback": False,
    }
    warm_ami.activate(
        {"batch": batch, "ec2": ec2, "ecs": ecs},
        evidence,
        tmp_path / "rollback.json",
        rollback=True,
    )
    assert batch.update_compute_environment.call_args.kwargs["computeResources"] == {
        "launchTemplate": {"launchTemplateId": ""},
        "updateToLatestImageVersion": True,
    }
    assert batch.update_compute_environment.call_args.kwargs["updatePolicy"] == {
        "terminateJobsOnUpdate": False,
        "jobExecutionTimeoutMinutes": 30,
    }


def test_policy_is_preserved_or_restored_and_must_be_nonterminating(tmp_path):
    from infra.batch import warm_ami

    batch, ec2, ecs = Mock(), Mock(), Mock()
    aws = {"batch": batch, "ec2": ec2, "ecs": ecs}
    ecs.list_tasks.return_value = {"taskArns": []}
    current = {
        "status": "VALID",
        "ecsClusterArn": "cluster",
        "updatePolicy": {"terminateJobsOnUpdate": True, "jobExecutionTimeoutMinutes": 180},
        "computeResources": {
            "type": "SPOT",
            "minvCpus": 0,
            "maxvCpus": 64,
            "desiredvCpus": 0,
            "instanceTypes": list(warm_ami.TYPES),
            "subnets": ["subnet"],
            "securityGroupIds": ["sg"],
            "launchTemplate": {"launchTemplateId": "lt-selected", "version": "2"},
        },
    }
    batch.describe_compute_environments.return_value = {"computeEnvironments": [current]}
    with pytest.raises(ValueError, match="terminateJobsOnUpdate"):
        warm_ami.activate(aws, {}, tmp_path / "failed.json")
    batch.update_compute_environment.assert_not_called()
    current["updatePolicy"]["terminateJobsOnUpdate"] = False
    previous = copy.deepcopy(current)
    previous["computeResources"].pop("launchTemplate")
    previous["updatePolicy"]["jobExecutionTimeoutMinutes"] = 75
    ec2.describe_launch_template_versions.return_value = {
        "LaunchTemplateVersions": [
            {
                "LaunchTemplateId": "lt-selected",
                "VersionNumber": 2,
                "LaunchTemplateData": {"ImageId": "ami-warm"},
            }
        ]
    }
    receipt = {
        "rollback": False,
        "previous_environment": previous,
        "candidate_ami": "ami-warm",
        "previous_template": {},
        "selected_template": current["computeResources"]["launchTemplate"],
    }
    batch.describe_compute_environments.side_effect = [
        {"computeEnvironments": [ce]} for ce in (current, current, previous)
    ]
    warm_ami.activate(aws, receipt, tmp_path / "rollback.json", rollback=True)
    assert (
        batch.update_compute_environment.call_args.kwargs["updatePolicy"]
        == previous["updatePolicy"]
    )
    with pytest.raises(RuntimeError, match="update policy"):
        warm_ami._check_fleet_resources(previous, current)


def test_bake_requires_matching_candidate_tags(monkeypatch):
    from infra.batch.warm_ami import validate_bake
    from src.scripts import resolve_training_image

    ec2 = Mock()
    bake = {**paired_evidence()["bake"], "eligible": True, "image_uri": "training@digest"}
    resolved = {"image_uri": "training@digest"}
    monkeypatch.setattr(resolve_training_image, "resolve_ec2", lambda *_: resolved)
    common = {"State": "available", "Architecture": "x86_64"}
    source = {**common, "ImageId": "ami-stock", "Name": "al2023-ecs-gpu"}
    candidate = {
        **common,
        "ImageId": "ami-warm",
        "Tags": [
            {"Key": "ff-purpose", "Value": "warm-ami"},
            {"Key": "ff-source-ami", "Value": "ami-stock"},
            {"Key": "ff-baked-image", "Value": "training@digest"},
        ],
    }
    ec2.describe_images.return_value = {"Images": [source, candidate]}
    aws = {"ec2": ec2, "ecr": Mock()}
    validate_bake(bake, aws)
    with pytest.raises(ValueError, match="GPU training image"):
        validate_bake({**bake, "image_uri": "training-cpu@digest"}, aws)
    candidate["Tags"][-1]["Value"] = "different"
    with pytest.raises(ValueError, match="bake manifest"):
        validate_bake(bake, aws)


def test_check_rejects_deleted_candidate_even_if_the_recipe_is_current(tmp_path, monkeypatch):
    from infra.batch import warm_ami
    from src.scripts import resolve_training_image

    bake = {**paired_evidence()["bake"], "eligible": True}
    path = tmp_path / "bake.json"
    path.write_text(json.dumps(bake))
    ec2 = Mock()
    ec2.describe_images.return_value = {"Images": [{"ImageId": "ami-stock"}]}
    monkeypatch.setattr(warm_ami, "clients", lambda _: {"ec2": ec2, "ecr": Mock(), "ssm": Mock()})
    monkeypatch.setattr(resolve_training_image, "resolve_ec2", lambda *_: bake)
    monkeypatch.setattr(warm_ami, "freshness", Mock(return_value={"fresh": True}))
    with pytest.raises(ValueError, match="unavailable"):
        warm_ami.main(["check", "--input", str(path)])
    warm_ami.freshness.assert_not_called()


def test_activation_never_advances_live_latest_before_recording_receipt(tmp_path, monkeypatch):
    from infra.batch import warm_ami

    batch, ec2, ecs = Mock(), Mock(), Mock()
    aws = {"batch": batch, "ec2": ec2, "ecs": ecs, "ecr": Mock(), "ssm": Mock()}
    current = {
        "status": "VALID",
        "ecsClusterArn": "cluster",
        "computeResources": {
            "type": "SPOT",
            "minvCpus": 0,
            "maxvCpus": 64,
            "desiredvCpus": 0,
            "instanceTypes": ["g6.xlarge", "g5.xlarge"],
            "subnets": ["subnet-one"],
            "securityGroupIds": ["sg-one"],
            "launchTemplate": {"launchTemplateId": "lt-old", "version": "$Latest"},
        },
    }
    batch.describe_compute_environments.return_value = {"computeEnvironments": [current]}
    ecs.list_tasks.return_value = {"taskArns": []}
    ec2.describe_launch_template_versions.return_value = {
        "LaunchTemplateVersions": [
            {
                "LaunchTemplateId": "lt-old",
                "VersionNumber": 8,
                "LaunchTemplateData": {"UserData": "kept"},
            }
        ]
    }
    ec2.create_launch_template.return_value = {
        "LaunchTemplate": {
            "LaunchTemplateId": "lt-new",
            "LatestVersionNumber": 1,
        }
    }
    _mock_activation_preflight(warm_ami, monkeypatch)
    receipt = tmp_path / "activation.json"
    evidence = paired_evidence()
    current["computeResources"]["instanceTypes"].append("g7e.xlarge")
    with pytest.raises(ValueError, match="without paired canary"):
        warm_ami.activate(aws, evidence, receipt)
    batch.update_compute_environment.assert_not_called()
    ec2.create_launch_template.assert_not_called()
    current["computeResources"]["instanceTypes"].pop()
    evidence["template_identity"] = warm_ami.template_identity({"UserData": "changed"})
    with pytest.raises(ValueError, match="differ from the measured canary"):
        warm_ami.activate(aws, evidence, receipt)
    ec2.create_launch_template.assert_not_called()
    evidence["template_identity"] = warm_ami.template_identity(
        {"UserData": "kept", "ImageId": "ami-ignored"}
    )
    ec2.describe_launch_template_versions.side_effect = [
        ec2.describe_launch_template_versions.return_value,
        {
            "LaunchTemplateVersions": [
                {
                    "LaunchTemplateId": "lt-new",
                    "VersionNumber": 1,
                    "LaunchTemplateData": {"UserData": "kept", "ImageId": "ami-warm"},
                }
            ]
        },
        ec2.describe_launch_template_versions.return_value,
        ec2.describe_launch_template_versions.return_value,
    ]
    batch.update_compute_environment.side_effect = RuntimeError("stopped before update")
    with pytest.raises(RuntimeError, match="before update"):
        warm_ami.activate(aws, evidence, receipt)
    ec2.create_launch_template_version.assert_not_called()
    assert ec2.create_launch_template.call_args.kwargs["LaunchTemplateData"] == {
        "UserData": "kept",
        "ImageId": "ami-warm",
    }
    saved = json.loads(receipt.read_text())
    assert saved["previous_template"] == {"launchTemplateId": "lt-old", "version": "8"}
    assert saved["selected_template"] == {"launchTemplateId": "lt-new", "version": "1"}
    with pytest.raises(ValueError, match="original activation receipt"):
        warm_ami.activate(
            aws, {**saved, "rollback": True}, tmp_path / "rollback.json", rollback=True
        )


@pytest.mark.parametrize(
    "override",
    [{"imageId": "ami-conflict"}, {"ec2Configuration": [{"imageIdOverride": "ami-conflict"}]}],
)
@pytest.mark.parametrize("before", [True, False])
def test_ami_overrides_block_activation_and_final_verification(
    tmp_path, monkeypatch, override, before
):
    from infra.batch import warm_ami

    resources = {
        "type": "SPOT",
        "minvCpus": 0,
        "maxvCpus": 64,
        "desiredvCpus": 0,
        "instanceTypes": list(warm_ami.TYPES),
        "subnets": ["subnet-one"],
        "securityGroupIds": ["sg-one"],
    }
    initial = {"status": "VALID", "ecsClusterArn": "cluster", "computeResources": resources}
    final = copy.deepcopy(initial)
    (initial if before else final)["computeResources"].update(override)
    batch, ec2, ecs = Mock(), Mock(), Mock()
    aws = {"batch": batch, "ec2": ec2, "ecs": ecs, "ssm": Mock(), "ecr": Mock()}
    batch.describe_compute_environments.return_value = {"computeEnvironments": [initial]}
    ecs.list_tasks.return_value = {"taskArns": []}
    ec2.create_launch_template.return_value = {
        "LaunchTemplate": {"LaunchTemplateId": "lt-new", "LatestVersionNumber": 1}
    }
    ec2.describe_launch_template_versions.return_value = {
        "LaunchTemplateVersions": [
            {
                "LaunchTemplateId": "lt-new",
                "VersionNumber": 1,
                "LaunchTemplateData": {"ImageId": "ami-warm"},
            }
        ]
    }
    monkeypatch.setattr(warm_ami, "wait_until", lambda *a, **kw: final)
    _mock_activation_preflight(warm_ami, monkeypatch)
    evidence = {**paired_evidence(), "template_identity": warm_ami.template_identity({})}
    out = tmp_path / "activation.json"
    with pytest.raises(ValueError, match="override"):
        warm_ami.activate(aws, evidence, out)
    if before:
        batch.update_compute_environment.assert_not_called()
    else:
        batch.update_compute_environment.assert_called_once()
        assert not json.loads(out.read_text()).get("verified")


def test_setup_refuses_ungated_ami_before_aws_access(tmp_path):
    shim = tmp_path / "aws"
    shim.write_text("#!/bin/sh\necho unexpected AWS call >&2\nexit 1\n")
    shim.chmod(0o755)
    result = subprocess.run(
        ["bash", "infra/batch/setup.sh"],
        cwd=ROOT,
        env={
            **os.environ,
            "PATH": str(tmp_path) + os.pathsep + os.environ["PATH"],
            "FF_BATCH_AMI_ID": "ami-unverified",
        },
        capture_output=True,
        text=True,
        timeout=10,
    )
    assert result.returncode == 2
    assert "warm_ami.py activate" in result.stderr
    assert "unexpected AWS call" not in result.stderr


def test_one_pair_smoke_requires_metric_parity_but_cannot_pass_full_gate():
    from infra.batch.warm_ami import assess, smoke_assessment

    state = paired_evidence()
    state["resources"] = [
        r for r in state["resources"] if r["instance_type"] == "g5.xlarge" and r["pair"] == 0
    ]
    for resource in state["resources"]:
        resource["jobs"] = {"RB": resource["jobs"]["RB"]}
    assert smoke_assessment(state, "g5.xlarge")["passed"]
    assert not assess(state)["passed"]
    state["resources"][1]["jobs"]["RB"]["metrics"]["nn_metrics"]["total"]["mae"] += 0.2
    assert not smoke_assessment(state, "g5.xlarge")["passed"]


def test_freshness_catches_base_ami_updates_even_when_dependency_layers_match(monkeypatch):
    from infra.batch import warm_ami
    from src.scripts import resolve_training_image

    monkeypatch.setattr(
        resolve_training_image,
        "resolve_ec2",
        lambda *args: {"image_uri": "image", "image_sha": "sha"},
    )
    monkeypatch.setattr(warm_ami, "recipe", lambda sha: "recipe")
    monkeypatch.setattr(warm_ami, "layers", lambda *args: ["base", "deps", "application", "stamp"])
    bake = {
        "eligible": True,
        "source_ami": "ami-old",
        "source_sha": "baked",
        "dependency_recipe": "recipe",
        "image_uri": "image",
    }
    ssm = Mock()
    ssm.get_parameter.return_value = {"Parameter": {"Value": "ami-old"}}
    assert warm_ami.freshness(bake, Mock(), ssm=ssm)["fresh"]
    ssm.get_parameter.return_value = {"Parameter": {"Value": "ami-new"}}
    result = warm_ami.freshness(bake, Mock(), ssm=ssm)
    assert result["dependencies_current"]
    assert not result["base_ami_current"] and not result["fresh"]


def test_execution_accepts_only_application_layer_changes_and_binds_the_measured_image(monkeypatch):
    from infra.batch import warm_ami
    from src.scripts import resolve_training_image

    state = paired_evidence()
    bake = state["bake"]
    bake.update(eligible=True, dependency_recipe="recipe")
    original = copy.deepcopy(bake)
    sha = "d" * 40
    pinned = "training@new-code"
    aws = {"ecr": Mock(), "ssm": Mock()}
    aws["ssm"].get_parameter.return_value = {"Parameter": {"Value": bake["source_ami"]}}
    monkeypatch.setattr(
        resolve_training_image,
        "resolve_ec2",
        lambda ecr, key: {"image_uri": pinned, "image_sha": key},
    )
    layers = {uri: ["base", "deps", uri, "stamp"] for uri in (pinned, bake["image_uri"])}
    monkeypatch.setattr(warm_ami, "layers", lambda ecr, uri: layers[uri])
    monkeypatch.setattr(warm_ami, "recipe", lambda key: "recipe")
    state["execution"] = warm_ami.execution_image(bake, aws, sha)
    assert state["execution"] == {"source_sha": sha, "image_uri": pinned}
    assert bake == original
    assert not warm_ami.assess(state)["passed"]
    for arm in state["resources"]:
        for job in arm["jobs"].values():
            job["metrics"].update(git_sha=sha, image_id=pinned)
    assert warm_ami.assess(state)["passed"]
    layers[pinned][1] = "new-deps"
    with pytest.raises(ValueError, match="Rebuild"):
        warm_ami.execution_image(bake, aws, sha)
    layers[pinned][1] = "deps"
    monkeypatch.setattr(warm_ami, "recipe", lambda key: "different" if key == sha else "recipe")
    with pytest.raises(ValueError, match="Rebuild"):
        warm_ami.execution_image(bake, aws, sha)


def test_ecr_digest_can_have_multiple_tags_but_one_manifest():
    from infra.batch.warm_ami import layers

    digest = "sha256:" + "a" * 64
    manifest = json.dumps({"layers": [{"digest": d} for d in ("dependency", "code", "stamp")]})
    client = Mock()
    client.batch_get_image.return_value = {
        "images": [
            {"imageId": {"imageDigest": digest, "imageTag": tag}, "imageManifest": manifest}
            for tag in ["latest", "b" * 40]
        ]
    }
    assert layers(client, "registry/repository@" + digest) == ["dependency", "code", "stamp"]
    client.batch_get_image.return_value["images"][1]["imageManifest"] = json.dumps({"layers": []})
    with pytest.raises(ValueError, match="inconsistent"):
        layers(client, "registry/repository@" + digest)


def test_gpu_recipe_uses_real_split_manifests_and_excludes_cpu_torch(monkeypatch):
    from infra.batch import warm_ami

    files = {
        name: (ROOT / "src/batch" / name).read_bytes()
        for name in (
            "Dockerfile.train",
            "requirements-torch-gpu.txt",
            "requirements-torch-cpu.txt",
            "requirements-common.txt",
        )
    }
    monkeypatch.setattr(
        warm_ami.subprocess, "check_output", lambda cmd: files[cmd[-1].split("/")[-1]]
    )
    original = warm_ami.recipe("abc")
    files["requirements-torch-cpu.txt"] += b"cpu"
    assert warm_ami.recipe("abc") == original
    files["requirements-torch-gpu.txt"] += b"gpu"
    changed = warm_ami.recipe("abc")
    assert changed != original
    files["requirements-common.txt"] += b"common"
    assert warm_ami.recipe("abc") != changed
    files["Dockerfile.train"] += b"\nRUN true\n"
    with pytest.raises(ValueError, match="layout changed"):
        warm_ami.recipe("abc")


@pytest.mark.parametrize("failure", ["", "image", "tags"])
def test_builder_preserves_ssm_newlines_pins_inputs_and_cleans_up(tmp_path, failure):
    from infra.batch.warm_ami import recipe

    shim = tmp_path / "aws"
    shim.write_text(
        "#!/usr/bin/env python3\n"
        "import json, os, pathlib, sys\n"
        "args=sys.argv[1:]; service, operation=args[:2]\n"
        "def arg(flag): return args[args.index(flag)+1]\n"
        "with open(os.environ['WARM_TEST_CALLS'], 'a') as f: f.write(json.dumps(args)+'\\n')\n"
        "if operation == 'get-parameters': print('ami-0123456789abcdef0')\n"
        "elif operation == 'describe-images' and service == 'ec2':\n"
        "    state='failed' if os.environ['WARM_TEST_FAILURE']=='image' else 'available'\n"
        "    print('al2023-ami-ecs-gpu-x86_64' if 'Name' in arg('--query') else state)\n"
        "elif operation == 'describe-repositories': print('123456789012.dkr.ecr.us-east-1.amazonaws.com/ff-training')\n"
        "elif operation == 'describe-images':\n"
        "    print(json.dumps([os.environ['WARM_TEST_SHA']]) if 'imageTags' in arg('--query') else 'sha256:'+'a'*64)\n"
        "elif operation == 'describe-security-groups': print('sg-0123')\n"
        "elif operation == 'run-instances': print('i-0123')\n"
        "elif operation == 'describe-instance-information': print('Online')\n"
        "elif operation == 'send-command':\n"
        "    source=arg('--parameters'); assert source.startswith('file://')\n"
        "    commands=json.loads(pathlib.Path(source[7:]).read_text())['commands']\n"
        "    assert len(commands)==1 and commands[0].splitlines()[0]=='set -euo pipefail'\n"
        "    assert '\\ndocker pull --quiet ' in commands[0]\n"
        "    assert '\\ndocker logout ' in commands[0]\n"
        "    assert '\\ncloud-init clean --logs\\n' in commands[0]\n"
        "    assert '--machine-id' not in commands[0]\n"
        "    assert '/etc/machine-id' in commands[0]\n"
        "    print('command-id')\n"
        "elif operation == 'get-command-invocation':\n"
        "    print('Success' if arg('--query')=='Status' else json.dumps(['sha256:'+str(i)*64 for i in range(5)]))\n"
        "elif operation == 'create-image': print('ami-0aaaaaaaaaaaaaaaa')\n"
        "elif operation == 'create-tags' and os.environ['WARM_TEST_FAILURE']=='tags': sys.exit(1)\n"
        "elif operation in {'wait','stop-instances','terminate-instances','create-tags'}: pass\n"
        "else: raise AssertionError(args)\n"
    )
    shim.chmod(0o755)
    sha = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    manifest = tmp_path / "manifest.json"
    calls = tmp_path / "calls.jsonl"
    env = {
        **os.environ,
        "PATH": str(tmp_path) + os.pathsep + os.environ["PATH"],
        "WARM_TEST_CALLS": str(calls),
        "WARM_TEST_SHA": sha,
        "WARM_TEST_FAILURE": failure,
        "FF_WARM_AMI_SOURCE_AMI": "ami-0123456789abcdef0",
        "FF_WARM_AMI_MANIFEST": str(manifest),
    }
    result = subprocess.run(
        [
            "bash",
            "infra/batch/build-warm-ami.sh",
            "123456789012.dkr.ecr.us-east-1.amazonaws.com/ff-training:latest",
        ],
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert (result.returncode != 0) == bool(failure), result.stdout + result.stderr
    baked = json.loads(manifest.read_text())
    assert baked["candidate_ami"] == "ami-0aaaaaaaaaaaaaaaa"
    if not failure:
        assert result.stdout.splitlines()[-1] == baked["candidate_ami"]
    assert baked["eligible"] is (not failure)
    assert baked["source_sha"] == sha
    assert baked["dependency_recipe"] == recipe(sha)
    assert baked["image_uri"].endswith("@sha256:" + "a" * 64)
    assert len(baked["dependency_layers"]) == 3
    operations = [json.loads(line) for line in calls.read_text().splitlines()]
    assert operations[-1][:2] == ["ec2", "terminate-instances"]
    assert "i-0123" in operations[-1]
    assert not any(args[:2] == ["batch", "update-compute-environment"] for args in operations)


@pytest.mark.parametrize(
    "repository, flag, reason",
    [
        ("ff-training-cpu", "--dry-run", "only the ff-training GPU image"),
        ("ff-training", "--dry-run", "configured training account and region"),
        ("ff-training", "--dryrun", "usage:"),
    ],
)
def test_invalid_bake_requests_never_launch_a_builder(tmp_path, repository, flag, reason):
    shim = tmp_path / "aws"
    shim.write_text(
        '#!/bin/sh\nif [ "$2" = describe-images ]; then echo al2023-gpu; '
        'elif [ "$2" = describe-repositories ]; then echo 123456789012.dkr.ecr.us-west-2.amazonaws.com/ff-training; '
        "else echo 'unexpected AWS call' >&2; exit 1; fi\n"
    )
    shim.chmod(0o755)
    result = subprocess.run(
        [
            "bash",
            "infra/batch/build-warm-ami.sh",
            f"123456789012.dkr.ecr.us-east-1.amazonaws.com/{repository}:latest",
            flag,
        ],
        cwd=ROOT,
        env={
            **os.environ,
            "PATH": str(tmp_path) + os.pathsep + os.environ["PATH"],
            "FF_WARM_AMI_SOURCE_AMI": "ami-0123456789abcdef0",
        },
        capture_output=True,
        text=True,
        timeout=10,
    )
    assert result.returncode != 0
    assert reason in result.stderr
    assert "unexpected AWS call" not in result.stderr
