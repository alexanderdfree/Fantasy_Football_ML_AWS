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


def paired_evidence():
    from infra.batch.warm_ami import POSITIONS, TYPES

    state = {
        "bake": {"source_ami": "ami-stock", "candidate_ami": "ami-warm", "source_sha": "a" * 40},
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
                    "total_seconds": 180 if arm == "warm" else 300,
                }
                metrics = {
                    "gpu_name": "NVIDIA L4" if kind == "g6.xlarge" else "NVIDIA A10G",
                    "git_sha": state["bake"]["source_sha"],
                    "dataset_id": state["dataset_id"],
                    **{
                        f"{name}_metrics": {"total": {"mae": 1.5, "rmse": 2.0}}
                        for name in ("ridge", "lgbm", "nn", "attn_nn")
                    },
                    "cohorts": {
                        key: {"status": "available", "models": {"NN": {"mae": 1.0}}}
                        for key in (
                            "seasonal_actual_top24",
                            "weekly_actual_top24",
                            "elite_top24",
                            "weekly_reference_top24",
                        )
                    },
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
                                "metrics": {**copy.deepcopy(metrics), "position": pos},
                            }
                            for pos in POSITIONS
                        },
                    }
                )
    return state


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
        lambda state: [r["jobs"].pop("K") for r in state["resources"]],
        lambda state: state["resources"].append(copy.deepcopy(state["resources"][0])),
        lambda state: state["resources"][0]["jobs"]["QB"].update(status="FAILED"),
        lambda state: state["resources"][1]["jobs"]["TE"]["lifecycle"].update(ami="ami-stock"),
        lambda state: state["resources"][1]["jobs"]["K"]["metrics"].update(gpu_name="NVIDIA A10G"),
        lambda state: state["resources"][1]["jobs"]["DST"]["metrics"].update(position="K"),
        lambda state: state["resources"][1]["jobs"]["WR"]["metrics"].update(dataset_id="old"),
        lambda state: state["resources"][1]["jobs"]["TE"]["metrics"].update(git_sha="stale"),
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


def test_operator_workflow_is_manual_and_its_shell_blocks_parse():
    import yaml

    workflow = yaml.safe_load((ROOT / ".github/workflows/warm-ami.yml").read_text())
    assert set(workflow.get("on", workflow.get(True))) == {"workflow_dispatch"}
    assert workflow["permissions"] == {"contents": "read"}
    for step in workflow["jobs"]["warm-ami"]["steps"]:
        if "run" in step:
            checked = subprocess.run(
                ["bash", "-n"], input=step["run"], text=True, capture_output=True
            )
            assert checked.returncode == 0, checked.stderr
    assert "--checkpoint-prefix" in (ROOT / ".github/workflows/warm-ami.yml").read_text()


def test_workflow_uses_the_configured_bucket_for_inputs_and_evidence(tmp_path):
    import yaml

    workflow = yaml.safe_load((ROOT / ".github/workflows/warm-ami.yml").read_text())
    job = workflow["jobs"]["warm-ami"]
    assert job["env"]["S3_BUCKET"] == "${{ secrets.S3_BUCKET }}"
    steps = {step["name"]: step["run"] for step in job["steps"] if "run" in step}
    assert '--bucket "$S3_BUCKET"' in steps["Execute selected operation"]
    assert "s3://$S3_BUCKET/$CONTROL_PREFIX/" in steps["Preserve evidence"]
    shell = (
        'aws() { printf "%s" "$3"; }\n'
        + steps["Require artifact bucket"]
        + "\n"
        + steps["Resolve operator inputs"]
    )
    key = "experiments/warm-ami/control/42-1/manifest.json"
    for bucket, value, accepted in [
        ("test-bucket", key, True),
        ("test-bucket", f"s3://test-bucket/{key}", True),
        ("test-bucket", f"s3://other/{key}", False),
        ("test-bucket", "experiments/warm-ami/control/../manifest.json", False),
        ("test-bucket", "other/manifest.json", False),
        ("", key, False),
        ("test-bucket/prefix", key, False),
    ]:
        result = subprocess.run(
            ["bash", "-eu", "-c", shell],
            env={
                "S3_BUCKET": bucket,
                "ACTION": "canary",
                "INPUT_URI": value,
                "RUNNER_TEMP": str(tmp_path),
            },
            capture_output=True,
            text=True,
        )
        assert (result.returncode == 0) == accepted
        assert result.stdout == (f"s3://test-bucket/{key}" if accepted else "")


def test_actions_artifact_only_indexes_private_receipts(tmp_path):
    import yaml

    workflow = yaml.safe_load((ROOT / ".github/workflows/warm-ami.yml").read_text())
    steps = workflow["jobs"]["warm-ami"]["steps"]
    runs = {step["name"]: step["run"] for step in steps if "run" in step}
    uploads = [s["with"] for s in steps if s.get("uses", "").startswith("actions/upload-artifact@")]
    assert len(uploads) == 1
    assert uploads[0]["name"] == "warm-ami-${{ github.run_id }}"
    assert uploads[0]["path"] == "${{ runner.temp }}/warm-ami-summary.json"
    private = tmp_path / "warm-ami"
    private.mkdir()
    prefix = "experiments/warm-ami/control/42-1"
    payload = json.dumps({"bucket": "private-bucket", "baseline": {"subnets": ["private-network"]}})
    for name in ("input.json", "canary.json", "private-extra.json"):
        (private / name).write_text(payload)
    shell = (
        'aws() { test "$4" = "s3://$S3_BUCKET/$CONTROL_PREFIX/"; cp -R "$3" "$RUNNER_TEMP/store"; }\n'
        + runs["Preserve evidence"]
        + "\n"
        + runs["Index private evidence"]
    )
    subprocess.run(
        ["bash", "-eu", "-c", shell],
        env={
            "PATH": os.environ["PATH"],
            "S3_BUCKET": "private-bucket",
            "CONTROL_PREFIX": prefix,
            "RUNNER_TEMP": str(tmp_path),
        },
        check=True,
    )
    assert (tmp_path / "store/canary.json").read_text() == payload
    assert (tmp_path / "store/input.json").read_text() == payload
    assert json.loads((tmp_path / "warm-ami-summary.json").read_text()) == {
        "control_prefix": prefix,
        "receipt_keys": [f"{prefix}/canary.json"],
    }


@pytest.mark.parametrize(
    "args", [["canary"], ["check", "--checkpoint-prefix", "experiments/warm-ami/test"]]
)
def test_remote_controller_requires_bucket_before_clients(tmp_path, monkeypatch, args):
    from infra.batch import warm_ami

    monkeypatch.delenv("FF_S3_BUCKET", raising=False)
    monkeypatch.delenv("S3_BUCKET", raising=False)
    monkeypatch.setattr(warm_ami, "clients", lambda *_: pytest.fail("AWS access"))
    source = tmp_path / "input.json"
    source.write_text("{}")
    with pytest.raises(SystemExit) as error:
        warm_ami.main([*args, "--input", str(source), "--output", str(tmp_path / "out.json")])
    assert error.value.code == 2
    monkeypatch.setattr(warm_ami, "assess", lambda *_: {"passed": True})
    assert warm_ami.main(["assess", "--input", str(source)]) == 0


@pytest.mark.parametrize(
    "override, expected", [(None, "operator-bucket"), ("cli-bucket", "cli-bucket")]
)
def test_canary_uses_one_bucket_for_source_worker_and_evidence(
    tmp_path, monkeypatch, override, expected
):
    from infra.batch import warm_ami
    from src.artifacts import source

    monkeypatch.setenv("FF_S3_BUCKET", "operator-bucket")
    monkeypatch.setenv("S3_BUCKET", "environment-bucket")
    monkeypatch.setattr(warm_ami, "_UPLOAD_STATE", None)
    store, batch, register = Mock(), Mock(), Mock()
    batch.submit_job.return_value = {"jobId": "test-job"}
    monkeypatch.setattr(warm_ami, "clients", lambda region: {"batch": batch, "s3": store})
    monkeypatch.setattr(source, "register_source", register)
    sha = "a" * 40

    def canary(aws, bake, path, bucket, *_):
        owned = {"name": "test-queue", "jobs": {}}
        state = {
            "id": "test-run",
            "bucket": bucket,
            "bake": bake,
            "dataset_id": "b" * 64,
            "resources": [owned],
        }
        binding = {"image_sha": sha, "gpu_definition": "test:1", "cpu_definition": ""}
        warm_ami.submit(aws, state, path, owned, "RB", binding)
        return 0

    monkeypatch.setattr(warm_ami, "canary", canary)
    input_path = tmp_path / "bake.json"
    input_path.write_text(json.dumps({"source_sha": sha}))
    argv = [
        "canary",
        "--input",
        str(input_path),
        "--output",
        str(tmp_path / "out.json"),
        "--checkpoint-prefix",
        "experiments/warm-ami/control/test",
    ]
    if override:
        argv.extend(["--bucket", override])
    assert warm_ami.main(argv) == 0
    prefix = "experiments/warm-ami/test-run/test-queue/models"
    register.assert_called_once_with(store, expected, prefix, sha, str(ROOT))
    request = batch.submit_job.call_args.kwargs
    env = {item["name"]: item["value"] for item in request["containerOverrides"]["environment"]}
    assert env["S3_BUCKET"] == expected and env["FF_MODEL_S3_PREFIX"] == prefix
    assert {call.kwargs["Bucket"] for call in store.put_object.call_args_list} == {expected}
    assert os.environ["FF_S3_BUCKET"] == "operator-bucket"
    assert os.environ["S3_BUCKET"] == "environment-bucket"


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
    monkeypatch.setattr(warm_ami, "template", Mock(side_effect=[(selected, {}), ({}, {})]))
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


def test_bake_requires_matching_candidate_tags():
    from infra.batch.warm_ami import validate_bake

    ec2 = Mock()
    bake = {**paired_evidence()["bake"], "eligible": True, "image_uri": "training@digest"}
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
    validate_bake(bake, {"ec2": ec2})
    with pytest.raises(ValueError, match="bake manifest"):
        validate_bake({**bake, "image_uri": "different"}, {"ec2": ec2})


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
    monkeypatch.setattr(warm_ami, "freshness", lambda *a, **kw: {"fresh": True})
    monkeypatch.setattr(warm_ami, "validate_bake", lambda *a: None)
    receipt = tmp_path / "activation.json"
    batch.update_compute_environment.side_effect = RuntimeError("stopped before update")
    with pytest.raises(RuntimeError, match="before update"):
        warm_ami.activate(aws, paired_evidence(), receipt)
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


def test_ecr_digest_can_have_multiple_tags_but_one_manifest():
    from infra.batch.warm_ami import layers

    digest = "sha256:" + "a" * 64
    manifest = json.dumps({"layers": [{"digest": "dependency"}, {"digest": "code"}]})
    client = Mock()
    client.batch_get_image.return_value = {
        "images": [
            {"imageId": {"imageDigest": digest, "imageTag": tag}, "imageManifest": manifest}
            for tag in ["latest", "b" * 40]
        ]
    }
    assert layers(client, "registry/repository@" + digest) == ["dependency", "code"]
    client.batch_get_image.return_value["images"][1]["imageManifest"] = json.dumps({"layers": []})
    with pytest.raises(ValueError, match="inconsistent"):
        layers(client, "registry/repository@" + digest)


def test_builder_preserves_ssm_newlines_pins_inputs_and_cleans_up(tmp_path):
    shim = tmp_path / "aws"
    shim.write_text(
        "#!/usr/bin/env python3\n"
        "import json, os, pathlib, sys\n"
        "args=sys.argv[1:]; service, operation=args[:2]\n"
        "def arg(flag): return args[args.index(flag)+1]\n"
        "with open(os.environ['WARM_TEST_CALLS'], 'a') as f: f.write(json.dumps(args)+'\\n')\n"
        "if operation == 'get-parameters': print('ami-0123456789abcdef0')\n"
        "elif operation == 'describe-images' and service == 'ec2':\n"
        "    print('al2023-ami-ecs-gpu-x86_64' if 'Name' in arg('--query') else 'available')\n"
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
    assert result.returncode == 0, result.stdout + result.stderr
    baked = json.loads(manifest.read_text())
    assert result.stdout.splitlines()[-1] == baked["candidate_ami"]
    assert baked["eligible"]
    assert baked["source_sha"] == sha
    assert baked["image_uri"].endswith("@sha256:" + "a" * 64)
    assert len(baked["dependency_layers"]) == 3
    operations = [json.loads(line) for line in calls.read_text().splitlines()]
    assert operations[-1][:2] == ["ec2", "terminate-instances"]
    assert "i-0123" in operations[-1]
    assert not any(args[:2] == ["batch", "update-compute-environment"] for args in operations)
