"""EventBridge Scheduler hard-deadline terminator for paid EC2 builder hosts.

Arms an independent AWS-side one-time schedule invoking ``ec2:terminateInstances``
through ``ff-watched-deadline`` so a crashed local script or CI runner cannot leak
a paid GPU builder host. Disarms the schedule only after confirmed termination.
"""

from __future__ import annotations

import argparse
import json
import os
import re
from datetime import UTC, datetime
from typing import Any

import boto3
from botocore.exceptions import ClientError

_INSTANCE_ID_RE = re.compile(r"^i-[0-9a-f]{8,17}$")
_ROLE_ARN_RE = re.compile(r"^arn:aws:iam::[0-9]{12}:role/ff-watched-deadline$")
_SCHEDULE_NAME_RE = re.compile(r"^[0-9A-Za-z._-]{1,64}$")


def schedule_expression_at(expires_utc: str) -> str:
    """Format an ISO-8601 UTC deadline into EventBridge Scheduler ``at(...)`` syntax."""
    parsed = datetime.fromisoformat(expires_utc.strip().replace("Z", "+00:00"))
    if parsed.tzinfo is None or parsed.utcoffset() is None:
        raise ValueError("expires_utc must include a timezone offset")
    utc_dt = parsed.astimezone(UTC)
    return f"at({utc_dt.strftime('%Y-%m-%dT%H:%M:%S')})"


def arm_termination_deadline(
    *,
    schedule_name: str,
    instance_id: str,
    expires_utc: str,
    role_arn: str,
    region: str = "us-east-1",
    scheduler_client: Any = None,
) -> dict[str, str]:
    """Create a one-time EventBridge schedule to terminate ``instance_id`` at expiry."""
    if not _SCHEDULE_NAME_RE.fullmatch(schedule_name):
        raise ValueError(f"invalid schedule name: {schedule_name!r}")
    if not _INSTANCE_ID_RE.fullmatch(instance_id):
        raise ValueError(f"invalid EC2 instance ID: {instance_id!r}")
    if not _ROLE_ARN_RE.fullmatch(role_arn):
        raise ValueError(f"role_arn must be ff-watched-deadline: {role_arn!r}")
    expr = schedule_expression_at(expires_utc)
    client = (
        scheduler_client
        if scheduler_client is not None
        else boto3.client("scheduler", region_name=region)
    )
    response = client.create_schedule(
        Name=schedule_name,
        ScheduleExpression=expr,
        ScheduleExpressionTimezone="UTC",
        FlexibleTimeWindow={"Mode": "OFF"},
        ActionAfterCompletion="DELETE",
        Target={
            "Arn": "arn:aws:scheduler:::aws-sdk:ec2:terminateInstances",
            "RoleArn": role_arn,
            "Input": json.dumps({"InstanceIds": [instance_id]}),
        },
    )
    return {
        "schedule_name": schedule_name,
        "schedule_arn": str(response.get("ScheduleArn", "")),
        "instance_id": instance_id,
        "schedule_expression": expr,
    }


def disarm_termination_deadline(
    *,
    schedule_name: str,
    instance_id: str,
    region: str = "us-east-1",
    ec2_client: Any = None,
    scheduler_client: Any = None,
) -> dict[str, str]:
    """Remove the termination deadline only after verifying the EC2 host is terminated."""
    if not _INSTANCE_ID_RE.fullmatch(instance_id):
        raise ValueError(f"invalid EC2 instance ID: {instance_id!r}")
    ec2 = ec2_client if ec2_client is not None else boto3.client("ec2", region_name=region)
    reservations = ec2.describe_instances(InstanceIds=[instance_id]).get("Reservations", [])
    states = [
        inst.get("State", {}).get("Name", "")
        for res in reservations
        for inst in res.get("Instances", [])
    ]
    if states and any(state != "terminated" for state in states):
        raise RuntimeError(
            f"refusing to remove deadline while {instance_id} is not terminated (states={states})"
        )
    scheduler = (
        scheduler_client
        if scheduler_client is not None
        else boto3.client("scheduler", region_name=region)
    )
    try:
        scheduler.delete_schedule(Name=schedule_name)
        status = "DELETED"
    except ClientError as exc:
        if exc.response["Error"]["Code"] == "ResourceNotFoundException":
            status = "ALREADY_ABSENT"
        else:
            raise
    return {"schedule_name": schedule_name, "instance_id": instance_id, "status": status}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--region", default=os.environ.get("AWS_REGION", "us-east-1"))
    sub = parser.add_subparsers(dest="command", required=True)

    p_arm = sub.add_parser("arm", help="Arm one-time EventBridge EC2 termination schedule")
    p_arm.add_argument("--schedule-name", required=True)
    p_arm.add_argument("--instance-id", required=True)
    p_arm.add_argument("--expires-utc", required=True)
    p_arm.add_argument("--role-arn", required=True)

    p_disarm = sub.add_parser("disarm", help="Delete schedule after confirmed host termination")
    p_disarm.add_argument("--schedule-name", required=True)
    p_disarm.add_argument("--instance-id", required=True)

    args = parser.parse_args(argv)
    if args.command == "arm":
        result = arm_termination_deadline(
            schedule_name=args.schedule_name,
            instance_id=args.instance_id,
            expires_utc=args.expires_utc,
            role_arn=args.role_arn,
            region=args.region,
        )
    else:
        result = disarm_termination_deadline(
            schedule_name=args.schedule_name,
            instance_id=args.instance_id,
            region=args.region,
        )
    print(json.dumps(result, sort_keys=True, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
