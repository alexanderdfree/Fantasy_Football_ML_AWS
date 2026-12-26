"""Infrastructure wiring, standalone packaging, and CI handoff contracts."""

import copy
import json
import subprocess
import sys
import zipfile
from pathlib import Path

import pytest
import yaml

from src.maintenance import package, update_runtime

pytestmark = pytest.mark.unit
ROOT = Path(__file__).resolve().parents[2]


def template():
    return yaml.safe_load((ROOT / "infra/maintenance/template.yaml").read_text())


def test_shadow_operations_are_manual_main_only_and_never_update_the_stack():
    workflow = yaml.safe_load((ROOT / ".github/workflows/maintenance-image.yml").read_text())
    # PyYAML parses the unquoted Actions "on" key as a boolean.
    operation = workflow[True]["workflow_dispatch"]["inputs"]["operation"]
    assert operation["default"] == "build"
    assert operation["options"] == ["build", "install-shadow", "rehearse-shadow"]
    job = workflow["jobs"]["build"]
    assert "github.ref == 'refs/heads/main'" in job["if"]
    update, manual = job["steps"][-2:]
    assert update["if"] == "github.event_name == 'workflow_run' || inputs.operation == 'build'"
    assert manual["if"] == "github.event_name == 'workflow_dispatch' && inputs.operation != 'build'"
    assert '"$SOURCE_SHA" == "$GITHUB_SHA"' in manual["run"]
    assert "src.maintenance.shadow" in manual["run"]
    assert "src.maintenance.update_runtime" not in manual["run"]


def test_two_small_workflows_wait_for_workers_and_verify_publication():
    resources = template()["Resources"]
    machines = [r for r in resources.values() if r["Type"] == "AWS::StepFunctions::StateMachine"]
    assert len(machines) == 2
    for machine in machines:
        props = machine["Properties"]
        assert props["StateMachineType"] == "STANDARD"
        states = props["Definition"]["States"]
        assert states["Infer"]["Resource"].endswith("ecs:runTask.sync")
        assert states["Infer"]["Next"] == "Publish"
        assert states["Publish"]["Next"] == "Verify"
        assert states["Verify"]["Parameters"]["Payload"]["action"] == "verify"
        for state in states.values():
            if state["Type"] == "Task":
                assert state["Resource"] != "arn:aws:states:::ecs:runTask"
    weekly = resources["WeeklyWorkflow"]["Properties"]["Definition"]["States"]
    assert weekly["VerifyActivation"]["Next"] == "PrepareInference"
    assert weekly["PrepareInference"]["Next"] == "BeginInference"
    assert weekly["PrepareInference"]["ResultPath"] == "$.inference_request"
    request = weekly["PrepareInference"]["Parameters"]
    assert request["expected_mode.$"] == "$.activation.value.mode"
    assert weekly["Prepare"]["Next"] == "Activate"
    assert weekly["Activate"]["Next"] == "VerifyActivation"
    assert weekly["Activate"]["Catch"][0]["Next"] == "Rollback"
    assert any("States.TaskFailed" in r["ErrorEquals"] for r in weekly["Activate"]["Retry"])
    assert weekly["VerifyActivation"]["Catch"][0]["Next"] == "Rollback"
    assert request["expected_data_release.$"] == "$.activation.value.data_release"


def test_default_stack_is_shadow_and_schedules_are_disabled():
    doc = template()
    assert doc["Parameters"]["Mode"]["Default"] == "shadow"
    assert doc["Parameters"]["EnableSchedules"]["Default"] == "false"
    resources = doc["Resources"]
    for value in resources.values():
        if value["Type"] == "AWS::Scheduler::Schedule":
            assert value["Properties"]["State"]["Fn::If"][-1] == "DISABLED"
    assert (
        resources["DailySchedule"]["Properties"]["ScheduleExpressionTimezone"] == "America/New_York"
    )
    assert resources["WeeklySchedule"]["Properties"]["ScheduleExpression"] == "cron(15 7 ? * THU *)"
    # Only the control role can change production pointers/service; workers stage outputs.
    for role in ["InferenceRole", "PreparationRole"]:
        policies = json.dumps(resources[role]["Properties"]["Policies"])
        assert "ecs:UpdateService" not in policies
        assert "models/predictions_cache" not in policies
        assert "data/manifest.json" not in policies


def test_only_active_control_can_conditionally_create_forecast_archive_entries():
    role = template()["Resources"]["ControlRole"]["Properties"]
    statements = role["Policies"][0]["PolicyDocument"]["Statement"]
    (statement,) = [rule for rule in statements if "/forecast_archive/" in json.dumps(rule)]
    condition, allow, fallback = statement["Fn::If"]
    assert condition == "Active" and fallback == {"Ref": "AWS::NoValue"}
    assert allow["Action"] == ["s3:PutObject"]
    assert allow["Condition"]["StringEquals"] == {"s3:if-none-match": "*"}


def test_roster_branch_runs_before_inference_and_promotion_is_controller_only():
    doc = template()
    resources = doc["Resources"]
    assert doc["Parameters"]["RosterMode"]["Default"] == "off"
    assert doc["Parameters"]["EnableGameDayRosters"]["Default"] == "false"
    assert doc["Conditions"]["RosterPublishing"]["Fn::And"] == [
        {"Condition": "Active"},
        {"Fn::Equals": [{"Ref": "RosterMode"}, "active"]},
    ]
    assert resources["Control"]["Properties"]["Environment"]["Variables"]["FF_ROSTER_MODE"] == {
        "Ref": "RosterMode"
    }
    schedule = resources["GameDayRosterSchedule"]["Properties"]
    assert schedule["State"]["Fn::If"][0] == "ExtraRosterRuns"
    assert doc["Conditions"]["ExtraRosterRuns"]["Fn::And"] == [
        {"Condition": "Enabled"},
        {"Condition": "RosterPublishing"},
        {"Fn::Equals": [{"Ref": "EnableGameDayRosters"}, "true"]},
    ]
    assert json.loads(schedule["Target"]["Input"])["roster_only"] is True
    assert json.loads(schedule["Target"]["Input"])["game_day"] is True
    for workflow, next_step in [
        ("InferenceWorkflow", "Begin"),
        ("WeeklyWorkflow", "BeginInference"),
    ]:
        states = resources[workflow]["Properties"]["Definition"]["States"]
        assert states["Verify"]["Next"] == "Continue"
        assert states["Continue"]["Choices"][0]["Next"] == "ResumeRoster"
        assert states["ResumeRoster"]["Parameters"] == {"resume_run_id.$": "$.run.value.run_id"}
        assert states["ResumeRoster"]["ResultPath"] == "$.inference_request"
        assert states["ResumeRoster"]["Next"] == next_step
        assert states[next_step]["Parameters"]["Payload"]["request.$"] == "$.inference_request"
        assert states["Continue"]["Default"] == "Done"
    inference = resources["InferenceWorkflow"]["Properties"]["Definition"]["States"]
    assert (
        inference["PrepareInference"]["Parameters"]["inference_request.$"] == "$$.Execution.Input"
    )
    assert inference["PrepareInference"]["Next"] == "Begin"
    assert inference["Begin"]["Next"] == "CheckWindow"
    assert inference["CheckWindow"]["Default"] == "Infer"
    assert inference["CheckWindow"]["Choices"][0]["Next"] == "Done"
    assert inference["Continue"]["Choices"][0]["And"][1]["BooleanEquals"] is False
    for role in ("InferenceRole", "ControlRole"):
        policies = resources[role]["Properties"]["Policies"][0]["PolicyDocument"]["Statement"]
        guarded = next(
            s["Fn::If"] for s in policies if s.get("Fn::If", [None])[0] == "RosterPublishing"
        )
        assert guarded[1]["Action"] == ["s3:PutObject"]
        assert ("football/current.json" in json.dumps(policies)) == (role == "ControlRole")
        if role == "InferenceRole":
            assert "football/releases/*" in json.dumps(guarded)
            assert guarded[1]["Condition"]["StringEquals"]["s3:if-none-match"] == "*"


def test_activation_has_time_and_permissions_for_the_canonical_rollout():
    resources = template()["Resources"]
    states = resources["WeeklyWorkflow"]["Properties"]["Definition"]["States"]
    assert resources["Control"]["Properties"]["Timeout"] == 900
    assert states["Activate"]["TimeoutSeconds"] > 900
    assert states["Rollback"]["TimeoutSeconds"] > 900
    policy = json.dumps(resources["ControlRole"]["Properties"]["Policies"])
    for value in (
        "current.json",
        "generations/*",
        "elasticloadbalancing:ModifyTargetGroup",
        "elasticloadbalancing:DescribeTargetGroups",
        "ecs:DescribeTasks",
    ):
        assert value in policy
    assert "cache.tar.gz" not in policy


def test_receipt_probes_have_bucket_permission_to_distinguish_absence_from_denial():
    resources = template()["Resources"]
    for role in ("InferenceRole", "PreparationRole", "ControlRole"):
        statements = resources[role]["Properties"]["Policies"][0]["PolicyDocument"]["Statement"]
        listing = next(s for s in statements if s.get("Action") == ["s3:ListBucket"])
        assert listing["Resource"] == {"Fn::Sub": "arn:${AWS::Partition}:s3:::${ArtifactBucket}"}
        assert "Condition" not in listing  # GetObject does not supply a ListObjects prefix.


def test_maintenance_image_keeps_cpu_runtime_without_development_tools():
    manifest = "requirements-maintenance.txt"
    dockerfile = (ROOT / "infra/maintenance/Dockerfile").read_text()
    ignore = (ROOT / "infra/maintenance/Dockerfile.dockerignore").read_text().splitlines()
    assert f"COPY requirements.txt {manifest}" in dockerfile
    assert f"-r {manifest}" in dockerfile and f"!{manifest}" in ignore
    assert "requirements-dev.txt" not in dockerfile
    requirements = (ROOT / manifest).read_text().splitlines()
    cpu = (ROOT / "src/batch/requirements-torch-cpu.txt").read_text().splitlines()
    assert "-r requirements.txt" in requirements
    assert [line for line in requirements if line.startswith(("torch==", "--extra-index-url"))] == [
        line for line in cpu if line.startswith(("torch==", "--extra-index-url"))
    ]
    assert not any(line.startswith(("pytest", "ruff", "optuna")) for line in requirements)


def test_lambda_zip_imports_in_an_isolated_process_without_ml_dependencies(tmp_path):
    output = tmp_path / "control.zip"
    package.package("a" * 40, output, root=ROOT)
    with zipfile.ZipFile(output) as archive:
        archive.extractall(tmp_path / "runtime")
        metadata = json.loads(archive.read("maintenance-image.json"))
    assert "src/data/build.py" in metadata["producer"]
    assert ".github/workflows/refresh-splits.yml" in metadata["producer"]
    script = """
import sys
sys.path.insert(0, sys.argv[1])
from src.maintenance.control import handler
from src.artifacts.forecast_archive import archive_publication
from src.artifacts.roster_release import current_manifest, promote
from src.scripts.advance_data_release import advance_release
assert not any(n in sys.modules for n in ('torch','pandas','pyarrow','nflreadpy'))
print('control import OK')
"""
    result = subprocess.run(
        [sys.executable, "-I", "-c", script, str(tmp_path / "runtime")],
        capture_output=True,
        text=True,
        check=True,
    )
    assert result.stdout.strip() == "control import OK"


def test_legacy_forecast_cron_does_not_duplicate_aws_schedule():
    doc = yaml.safe_load((ROOT / ".github/workflows/refresh-upcoming-week.yml").read_text())
    assert "AWS_MAINTENANCE_ACTIVE != 'true'" in doc["jobs"]["refresh"]["if"]
    condition = doc["jobs"]["aws_refresh"]["if"]
    assert "AWS_MAINTENANCE_ACTIVE == 'true'" in condition
    assert "github.event_name != 'schedule'" in condition


@pytest.mark.parametrize(
    "name,job",
    [("deploy", "deploy"), ("refresh-splits", "refresh"), ("_rollout", "rollout")],
)
def test_existing_rollouts_participate_in_the_shared_publication_lease(name, job):
    doc = yaml.safe_load((ROOT / f".github/workflows/{name}.yml").read_text())
    assert "FF_MAINTENANCE_LOCK_TABLE" in doc["env"]
    steps = doc["jobs"][job]["steps"]
    acquired = next(
        i for i, s in enumerate(steps) if "src.maintenance.coordination acquire" in s.get("run", "")
    )
    released = next(
        i for i, s in enumerate(steps) if "src.maintenance.coordination release" in s.get("run", "")
    )
    assert acquired < released
    assert "always()" in steps[released]["if"]
    if name == "_rollout":
        for command in ("src.scripts.advance_data_release", "src.artifacts.deployment restore"):
            assert any(command in s.get("run", "") for s in steps[acquired + 1 : released])


def test_runtime_update_preserves_mode_schedules_and_network_and_rejects_old_deploy():
    parameters = {
        "ClusterName": "cluster",
        "ServiceName": "service",
        "WorkerImage": "old",
        "LambdaCodeKey": "old.zip",
        "Mode": "shadow",
        "EnableSchedules": "false",
        "Subnets": "subnet-one",
    }
    calls = []
    deployed = ["b" * 40]

    def call(service, op, args):
        calls.append((op, copy.deepcopy(args)))
        if op == "list-stacks":
            return {"StackSummaries": [{"StackName": "stack", "StackStatus": "CREATE_COMPLETE"}]}
        if op == "describe-stacks":
            return {
                "Stacks": [
                    {
                        "Parameters": [
                            {"ParameterKey": k, "ParameterValue": v} for k, v in parameters.items()
                        ]
                    }
                ]
            }
        if op == "describe-services":
            return {"services": [{"taskDefinition": "task"}]}
        if op == "describe-task-definition":
            return {
                "taskDefinition": {
                    "containerDefinitions": [
                        {"name": "fantasy-predictor", "image": "registry/app:" + deployed[0]}
                    ]
                }
            }
        return {}

    assert not update_runtime.update("stack", "image", "a" * 40, call=call)["updated"]
    deployed[0] = "a" * 40
    assert update_runtime.update("stack", "image", "a" * 40, call=call)["updated"]
    changed = next(args for op, args in calls if op == "update-stack")
    preserved = {x["ParameterKey"] for x in changed["Parameters"] if x.get("UsePreviousValue")}
    assert {"Mode", "EnableSchedules", "Subnets"} <= preserved
