"""AWS Batch resource and retry policy shared by setup, image CI and launch.

Run directly with Python 3 on the bootstrap host or image runner. Use only
the standard library here. CI supplies the active revision on stdin.
"""

import argparse
import json
import sys

RETRY_STRATEGY = {
    "attempts": 3,
    "evaluateOnExit": [
        {"onStatusReason": "Host EC2*", "action": "RETRY"},
        {"onReason": "CannotPullContainerError*", "action": "RETRY"},
        {"onReason": "*", "action": "EXIT"},
    ],
}

# Joblib owns the parallelism. Nested BLAS workers can wedge Ridge on 4 vCPUs.
THREAD_LIMITS = {
    "OMP_NUM_THREADS": "1",
    "MKL_NUM_THREADS": "1",
    "OPENBLAS_NUM_THREADS": "1",
    "NUMEXPR_NUM_THREADS": "1",
}


def cpu_branch_environment(cores: int):
    return {
        "FF_CPU_BRANCH_CORES": str(cores),
        "FF_DEVICE": "cpu",
        "LGBM_N_JOBS": "1",
        "LOKY_MAX_CPU_COUNT": str(cores),
        **THREAD_LIMITS,
    }


def seed_definition(name, role, execution_role, log_group, region):
    """Base container for first installation, before an active revision exists."""
    return {
        "jobDefinitionName": name,
        "type": "container",
        "platformCapabilities": ["EC2"],
        "containerProperties": {
            "vcpus": 4,
            "memory": 15000,
            "jobRoleArn": role,
            "executionRoleArn": execution_role,
            "resourceRequirements": [{"type": "GPU", "value": "1"}],
            "logConfiguration": {
                "logDriver": "awslogs",
                "options": {
                    "awslogs-group": log_group,
                    "awslogs-region": region,
                    "awslogs-stream-prefix": "ff-training",
                },
            },
        },
    }


def job_definition(family, image, current):
    """Preserve operator fields, dropping read-only revision metadata."""
    container = {**current["containerProperties"], "image": image}
    if family == "cpu":
        container.update(vcpus=4, memory=7500)
        container.pop("resourceRequirements", None)
        managed = {"REQUIRE_GPU": "0", **cpu_branch_environment(4)}
    else:
        managed = THREAD_LIMITS
    container["environment"] = [
        item
        for item in container.get("environment") or []
        if item["name"] not in managed and item["name"] != "NN_DATALOADER_NUM_WORKERS"
    ] + [{"name": key, "value": value} for key, value in managed.items()]
    result = {
        "jobDefinitionName": current["jobDefinitionName"],
        "type": current["type"],
        "containerProperties": container,
        "retryStrategy": RETRY_STRATEGY,
        "timeout": {"attemptDurationSeconds": 1800},
        "tags": current.get("tags") or {},
        "propagateTags": current.get("propagateTags") or False,
    }
    if current.get("platformCapabilities"):
        result["platformCapabilities"] = current["platformCapabilities"]
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("family", choices=("gpu", "cpu"))
    parser.add_argument("image")
    parser.add_argument(
        "--seed", nargs=5, metavar=("NAME", "ROLE", "EXECUTION_ROLE", "LOG_GROUP", "REGION")
    )
    args = parser.parse_args()
    base = seed_definition(*args.seed) if args.seed else json.load(sys.stdin)["jobDefinitions"][0]
    json.dump(job_definition(args.family, args.image, base), sys.stdout)
