"""Explicit first installation and rehearsals. Never update a stack or enable schedules."""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import time
from pathlib import Path
from urllib.parse import urlsplit

from src.maintenance.update_runtime import aws

STACK = "ff-maintenance"
TEMPLATE = Path(__file__).resolve().parents[2] / "infra/maintenance/template.yaml"


def _parameters(bucket, image, source_sha):
    if not re.fullmatch(r"[0-9a-f]{40}", source_sha) or not image.endswith(
        f"/ff-maintenance:{source_sha}"
    ):
        raise ValueError("Expected the maintenance image for the checked out source")
    return {
        "ArtifactBucket": bucket,
        "WorkerImage": image,
        "LambdaCodeKey": f"maintenance/images/{source_sha}/control.zip",
        "Mode": "shadow",
        "EnableSchedules": "false",
    }


def install(bucket, image, source_sha, service_url, *, call=aws):
    """Use the stable service's network and task roles. CreateStack rejects repeat installs."""
    params = _parameters(bucket, image, source_sha)
    url = urlsplit(service_url)
    host = (url.hostname or "").rstrip(".")
    if (
        url.scheme != "https"
        or not host
        or host == "example.com"
        or host.endswith(".example.com")
        or url.username is not None
        or url.path not in ("", "/")
        or url.query
        or url.fragment
    ):
        raise ValueError("Set SERVICE_URL to the public HTTPS origin of the serving application")
    cluster, service = "fantasy-cluster", "fantasy-service"
    response = call("ecs", "describe-services", {"cluster": cluster, "services": [service]})
    (live,) = response["services"]
    deployments = live["deployments"]
    network = live["networkConfiguration"]["awsvpcConfiguration"]
    if (
        len(deployments) != 1
        or deployments[0]["status"] != "PRIMARY"
        or deployments[0].get("rolloutState") != "COMPLETED"
        or not live["desiredCount"]
        or live["runningCount"] != live["desiredCount"]
        or network.get("assignPublicIp") != "ENABLED"
        or not network["subnets"]
        or not network["securityGroups"]
    ):
        raise ValueError("Expected a stable serving deployment in public subnets")
    task = call("ecs", "describe-task-definition", {"taskDefinition": live["taskDefinition"]})[
        "taskDefinition"
    ]
    (container,) = (c for c in task["containerDefinitions"] if c["name"] == "fantasy-predictor")
    if not container["image"].endswith(f":{source_sha}"):
        raise ValueError("Wait for a matching serving revision before creating the shadow stack")
    params.update(
        ClusterName=cluster,
        ServiceName=service,
        ServiceUrl=service_url.rstrip("/"),
        Subnets=",".join(network["subnets"]),
        SecurityGroups=",".join(network["securityGroups"]),
        ServingTaskRoleArn=task["taskRoleArn"],
        ServingExecutionRoleArn=task["executionRoleArn"],
    )
    call(
        "cloudformation",
        "create-stack",
        {
            "StackName": STACK,
            "TemplateBody": TEMPLATE.read_text(),
            "Capabilities": ["CAPABILITY_IAM"],
            "Parameters": [{"ParameterKey": k, "ParameterValue": v} for k, v in params.items()],
        },
    )


def _check_receipts(output, weekly):
    receipt = output["control"]["value"]
    if (
        receipt["mode"] != "shadow"
        or receipt["kind"] != "inference"
        or not receipt.get("verified_at")
        or not receipt.get("run_id")
        or receipt["run_id"] != output["run"]["value"]["run_id"]
        or not receipt.get("data_release")
    ):
        raise ValueError("Expected a verified shadow forecast")
    if weekly:
        activation = output["activation"]["value"]
        if (
            activation["mode"] != "shadow"
            or activation["kind"] != "weekly"
            or not activation.get("run_id")
            or activation["run_id"] == receipt["run_id"]
            or activation["data_release"] != receipt["data_release"]
        ):
            raise ValueError("Weekly rehearsal did not use its staged release")


def rehearse(bucket, image, source_sha, *, call=aws):
    expected = _parameters(bucket, image, source_sha)
    for name in ("Inference", "Weekly"):
        request = {"expected_mode": "shadow", "check_sources": True}
        # Recheck before each execution. Never rehearse against an active deployment.
        (stack,) = call("cloudformation", "describe-stacks", {"StackName": STACK})["Stacks"]
        params = {p["ParameterKey"]: p["ParameterValue"] for p in stack["Parameters"]}
        if stack["StackStatus"] not in {"CREATE_COMPLETE", "UPDATE_COMPLETE"} or any(
            params.get(k) != v for k, v in expected.items()
        ):
            raise ValueError("Expected the matching shadow stack with schedules disabled")
        outputs = {p["OutputKey"]: p["OutputValue"] for p in stack["Outputs"]}
        start = time.monotonic()
        execution = call(
            "stepfunctions",
            "start-execution",
            {"stateMachineArn": outputs[f"{name}WorkflowArn"], "input": json.dumps(request)},
        )
        while True:
            state = call(
                "stepfunctions", "describe-execution", {"executionArn": execution["executionArn"]}
            )
            if state["status"] != "RUNNING":
                break
            time.sleep(20)
        if state["status"] != "SUCCEEDED":
            raise ValueError(f"{name} rehearsal failed. Inspect the Step Functions history.")
        _check_receipts(json.loads(state["output"]), name == "Weekly")
        print(f"{name} shadow rehearsal verified in {time.monotonic() - start:.1f}s", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("operation", choices=["install-shadow", "rehearse-shadow"])
    args = parser.parse_args()
    bucket, image, sha = (os.environ[k] for k in ("S3_BUCKET", "IMAGE_URI", "SOURCE_SHA"))
    if args.operation == "install-shadow":
        install(bucket, image, sha, os.environ["SERVICE_URL"])
        subprocess.run(
            ["aws", "cloudformation", "wait", "stack-create-complete", "--stack-name", STACK],
            check=True,
        )
    else:
        rehearse(bucket, image, sha)


if __name__ == "__main__":
    main()
