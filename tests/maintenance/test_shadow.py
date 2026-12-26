"""Operator safety checks for a manual, isolated maintenance rehearsal."""

import json

import pytest

from src.maintenance import control, shadow

pytestmark = pytest.mark.unit

SHA = "a" * 40
REGISTRY = "123456789012.dkr.ecr.us-east-1.amazonaws.com"
IMAGE = f"{REGISTRY}/ff-maintenance:{SHA}"
BUCKET = "test-artifacts"
ORIGIN = "https://forecast.test"
SHADOW_REQUEST = {"expected_mode": "shadow", "check_sources": True}
PARAMETERS = {
    "WorkerImage": IMAGE,
    "LambdaCodeKey": f"maintenance/images/{SHA}/control.zip",
    "ArtifactBucket": BUCKET,
    "Mode": "shadow",
    "EnableSchedules": "false",
}


@pytest.fixture
def serving():
    service = {
        "status": "ACTIVE",
        "taskDefinition": "fantasy-predictor:17",
        "runningCount": 2,
        "desiredCount": 2,
        "deployments": [{"status": "PRIMARY", "rolloutState": "COMPLETED"}],
        "networkConfiguration": {
            "awsvpcConfiguration": {
                "subnets": ["subnet-1", "subnet-2"],
                "securityGroups": ["sg-1", "sg-2"],
                "assignPublicIp": "ENABLED",
            }
        },
    }
    task = {
        "family": "fantasy-predictor",
        "taskRoleArn": "arn:aws:iam::123456789012:role/serving",
        "executionRoleArn": "arn:aws:iam::123456789012:role/execution",
        "containerDefinitions": [
            {"name": "sidecar", "image": "sidecar:latest"},
            {"name": "fantasy-predictor", "image": f"{REGISTRY}/fantasy-predictor:{SHA}"},
        ],
    }
    creates = []

    def call(api, op, args):
        if (api, op) == ("ecs", "describe-services"):
            assert args == {"cluster": "fantasy-cluster", "services": ["fantasy-service"]}
            return {"services": [service]}
        if (api, op) == ("ecs", "describe-task-definition"):
            assert args["taskDefinition"] == service["taskDefinition"]
            return {"taskDefinition": task}
        assert (api, op) == ("cloudformation", "create-stack")
        creates.append(args)
        return {"StackId": "test-stack"}

    return call, service, task, creates


def test_create_only_shadow_stack_for_deployed_revision(serving):
    call, _, task, creates = serving
    shadow.install(BUCKET, IMAGE, SHA, ORIGIN, call=call)
    (create,) = creates
    assert create["StackName"] == "ff-maintenance"
    assert create["Capabilities"] == ["CAPABILITY_IAM"]
    parameters = {p["ParameterKey"]: p["ParameterValue"] for p in create["Parameters"]}
    assert parameters == {
        **PARAMETERS,
        "ClusterName": "fantasy-cluster",
        "ServiceName": "fantasy-service",
        "ServiceUrl": ORIGIN,
        "Subnets": "subnet-1,subnet-2",
        "SecurityGroups": "sg-1,sg-2",
        "ServingTaskRoleArn": task["taskRoleArn"],
        "ServingExecutionRoleArn": task["executionRoleArn"],
    }


@pytest.mark.parametrize(
    "url",
    [
        "https://fantasy.example.com",
        "https://fantasy.example.com.",
        "http://forecast.test",
        "https://forecast.test/other",
    ],
)
def test_install_rejects_placeholder_or_non_https_origin(url):
    with pytest.raises(ValueError, match="SERVICE_URL"):
        shadow.install(
            BUCKET, IMAGE, SHA, url, call=lambda *args: pytest.fail("unexpected AWS call")
        )


@pytest.mark.parametrize(
    "sha,image",
    [(SHA[:8], IMAGE.replace(SHA, SHA[:8])), (SHA, IMAGE.replace(SHA, "b" * 40))],
)
def test_install_requires_worker_image_pinned_to_full_source(sha, image):
    with pytest.raises(ValueError, match="maintenance image"):
        shadow.install(
            BUCKET, image, sha, ORIGIN, call=lambda *args: pytest.fail("unexpected AWS call")
        )


@pytest.mark.parametrize("problem", ["image", "pending", "unhealthy", "offline", "private"])
def test_install_rejects_unsafe_configuration_before_creation(serving, problem):
    call, service, task, creates = serving
    if problem == "image":
        task["containerDefinitions"][1]["image"] = f"{REGISTRY}/fantasy-predictor:{'b' * 40}"
    elif problem == "pending":
        service["deployments"][0]["rolloutState"] = "IN_PROGRESS"
    elif problem == "unhealthy":
        service["runningCount"] = 1
    elif problem == "offline":
        service["runningCount"] = service["desiredCount"] = 0
    else:
        service["networkConfiguration"]["awsvpcConfiguration"]["assignPublicIp"] = "DISABLED"
    with pytest.raises(ValueError):
        shadow.install(BUCKET, IMAGE, SHA, ORIGIN, call=call)
    assert not creates


@pytest.fixture
def rehearsal():
    parameters = PARAMETERS.copy()
    outputs = []
    for kind, release in (("inference", "1" * 64), ("weekly", "2" * 64)):
        run_id = "3" * 64 if kind == "inference" else "4" * 64
        receipt = {
            "mode": "shadow",
            "kind": "inference",
            "run_id": run_id,
            "data_release": release,
            "verified_at": "2026-12-26T06:00:00+00:00",
        }
        output = {"run": {"value": {"run_id": run_id}}, "control": {"value": receipt}}
        if kind == "weekly":
            output["activation"] = {
                "value": {
                    "mode": "shadow",
                    "kind": kind,
                    "run_id": "5" * 64,
                    "data_release": release,
                }
            }
        outputs.append(output)
    starts = []
    checked = []

    def call(api, op, args):
        if (api, op) == ("cloudformation", "describe-stacks"):
            assert args["StackName"] == "ff-maintenance"
            stack = {
                "StackStatus": "CREATE_COMPLETE",
                "Parameters": [
                    {"ParameterKey": k, "ParameterValue": v} for k, v in parameters.items()
                ],
                "Outputs": [
                    {"OutputKey": f"{key}WorkflowArn", "OutputValue": key}
                    for key in ("Inference", "Weekly")
                ],
            }
            return {"Stacks": [stack]}
        assert api == "stepfunctions"
        if op == "start-execution":
            assert len(starts) == len(checked)
            starts.append((args["stateMachineArn"], json.loads(args["input"])))
            return {"executionArn": f"run-{len(starts)}"}
        assert op == "describe-execution"
        assert args["executionArn"] == f"run-{len(starts)}"
        checked.append(args["executionArn"])
        return {"status": "SUCCEEDED", "output": json.dumps(outputs[len(starts) - 1])}

    return call, parameters, outputs, starts, checked


@pytest.mark.parametrize("kind", ["weekly", "inference"])
def test_delayed_shadow_request_cannot_start_after_activation(kind):
    event = {"kind": kind, "request": SHADOW_REQUEST}
    with pytest.raises(ValueError, match="mode changed"):
        control.begin(None, None, {"mode": "active"}, event, {})


def test_rehearsal_verifies_inference_before_running_weekly(rehearsal):
    call, _, _, starts, checked = rehearsal
    shadow.rehearse(BUCKET, IMAGE, SHA, call=call)
    assert starts == [("Inference", SHADOW_REQUEST), ("Weekly", SHADOW_REQUEST)]
    assert checked == ["run-1", "run-2"]


@pytest.mark.parametrize(
    "key,value",
    [
        ("Mode", "active"),
        ("EnableSchedules", "true"),
        ("WorkerImage", IMAGE.replace(SHA, "b" * 40)),
        ("LambdaCodeKey", "other/control.zip"),
        ("ArtifactBucket", "other-bucket"),
    ],
)
def test_rehearsal_refuses_wrong_stack_before_start(rehearsal, key, value):
    call, parameters, _, starts, _ = rehearsal
    parameters[key] = value
    with pytest.raises(ValueError, match="shadow stack"):
        shadow.rehearse(BUCKET, IMAGE, SHA, call=call)
    assert not starts


def test_rehearsal_rechecks_stack_mode_before_weekly(rehearsal):
    call, parameters, _, starts, _ = rehearsal

    def cutover(api, op, args):
        result = call(api, op, args)
        if op == "describe-execution":
            parameters["Mode"] = "active"
        return result

    with pytest.raises(ValueError, match="shadow stack"):
        shadow.rehearse(BUCKET, IMAGE, SHA, call=cutover)
    assert starts == [("Inference", SHADOW_REQUEST)]


def test_failed_inference_stops_before_weekly(rehearsal):
    call, _, _, starts, _ = rehearsal

    def failure(api, op, args):
        if op == "describe-execution":
            return {"status": "FAILED"}
        return call(api, op, args)

    with pytest.raises(ValueError, match="Inference rehearsal failed"):
        shadow.rehearse(BUCKET, IMAGE, SHA, call=failure)
    assert starts == [("Inference", SHADOW_REQUEST)]


def test_matching_empty_forecast_ids_cannot_verify_inference(rehearsal):
    call, _, outputs, starts, _ = rehearsal
    outputs[0]["control"]["value"]["run_id"] = outputs[0]["run"]["value"]["run_id"] = ""
    with pytest.raises(ValueError):
        shadow.rehearse(BUCKET, IMAGE, SHA, call=call)
    assert starts == [("Inference", SHADOW_REQUEST)]


def test_weekly_receipt_requires_its_own_run_id(rehearsal):
    call, _, outputs, _, _ = rehearsal
    del outputs[1]["activation"]["value"]["run_id"]
    with pytest.raises(ValueError):
        shadow.rehearse(BUCKET, IMAGE, SHA, call=call)


@pytest.mark.parametrize(
    "index,stage,change",
    [
        (0, "control", {"verified_at": None}),
        (0, "control", {"run_id": "6" * 64}),
        (0, "control", {"mode": "active"}),
        (1, "activation", {"data_release": "1" * 64}),
        (1, "activation", {"mode": "active"}),
        (1, "activation", {"run_id": ""}),
        (1, "activation", {"run_id": "4" * 64}),  # Cannot recycle the inference receipt.
    ],
)
def test_success_status_cannot_replace_matching_receipts(rehearsal, index, stage, change):
    call, _, outputs, starts, _ = rehearsal
    outputs[index][stage]["value"].update(change)
    with pytest.raises(ValueError):
        shadow.rehearse(BUCKET, IMAGE, SHA, call=call)
    assert len(starts) == index + 1
