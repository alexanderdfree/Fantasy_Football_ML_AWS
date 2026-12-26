"""Unit tests for warm GPU AMI offline plans and EventBridge hard-deadline controls."""

from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path
from typing import Any

import pytest
from botocore.exceptions import ClientError

from infra.warm_ami import deadline, plan

pytestmark = pytest.mark.unit
_VALID_URI = "111122223333.dkr.ecr.us-east-1.amazonaws.com/ff-training:abc1234"
_ROLE_ARN = "arn:aws:iam::111122223333:role/ff-watched-deadline"


def test_build_plan_enforces_cost_ceiling_and_utc_deadline(tmp_path: Path):
    now = 1_800_000_000.0
    built = plan.build_plan(
        image_uri=_VALID_URI,
        region="us-east-1",
        instance_type="g6.xlarge",
        max_usd=2.0,
        expires_utc="2027-01-15T09:00:00Z",
        now_epoch=1_799_999_900.0,
    )
    plan.require_self_hash(built)
    assert built["estimated_ceiling_usd"] <= 2.0
    assert built["required_tags"]["Project"] == "fantasy-football"

    # Tampering fails self-hash validation.
    tampered = {**built, "max_usd": 99.0}
    with pytest.raises(ValueError, match="differs from reviewed plan content"):
        plan.require_self_hash(tampered)

    # Cost ceiling exceeded fails closed.
    with pytest.raises(ValueError, match="exceeds --max-usd"):
        plan.build_plan(
            image_uri=_VALID_URI,
            region="us-east-1",
            instance_type="g6.xlarge",
            max_usd=0.10,
            expires_utc="2027-01-15T10:00:00Z",
            now_epoch=now,
        )

    # Naive or past timestamp rejected.
    with pytest.raises(ValueError, match="timezone offset"):
        plan.parse_utc_deadline("2027-01-15T10:00:00", now_epoch=now)
    with pytest.raises(ValueError, match="strictly in the future"):
        plan.parse_utc_deadline("2026-01-01T00:00:00Z", now_epoch=now)

    # Write-once publishing refuses overwrite.
    out = tmp_path / "warm-ami-plan.json"
    plan.publish_json_once(built, out)
    assert json.loads(out.read_text(encoding="utf-8")) == built
    with pytest.raises(ValueError, match="write-once path already exists"):
        plan.publish_json_once(built, out)


def test_deadline_arm_and_disarm_safety_gates():
    assert deadline.schedule_expression_at("2027-01-15T09:30:00Z") == "at(2027-01-15T09:30:00)"

    created: list[dict[str, Any]] = []
    deleted: list[str] = []

    class FakeScheduler:
        def create_schedule(self, **kwargs: Any) -> dict[str, Any]:
            created.append(kwargs)
            return {
                "ScheduleArn": f"arn:aws:scheduler:us-east-1:111122223333:schedule/{kwargs['Name']}"
            }

        def delete_schedule(self, *, Name: str) -> dict[str, Any]:
            if Name == "missing-sched":
                raise ClientError(
                    {"Error": {"Code": "ResourceNotFoundException", "Message": "gone"}},
                    "DeleteSchedule",
                )
            deleted.append(Name)
            return {}

    class FakeEC2:
        def __init__(self, state: str) -> None:
            self.state = state

        def describe_instances(self, *, InstanceIds: list[str]) -> dict[str, Any]:
            return {
                "Reservations": [
                    {"Instances": [{"InstanceId": InstanceIds[0], "State": {"Name": self.state}}]}
                ]
            }

    armed = deadline.arm_termination_deadline(
        schedule_name="ff-warm-ami-1",
        instance_id="i-0123456789abcdef0",
        expires_utc="2027-01-15T09:30:00Z",
        role_arn=_ROLE_ARN,
        scheduler_client=FakeScheduler(),
    )
    assert armed["schedule_expression"] == "at(2027-01-15T09:30:00)"
    assert created[0]["Target"]["Arn"] == "arn:aws:scheduler:::aws-sdk:ec2:terminateInstances"

    # Must refuse to disarm while instance is still running.
    with pytest.raises(RuntimeError, match="refusing to remove deadline"):
        deadline.disarm_termination_deadline(
            schedule_name="ff-warm-ami-1",
            instance_id="i-0123456789abcdef0",
            ec2_client=FakeEC2("running"),
            scheduler_client=FakeScheduler(),
        )
    assert deleted == []

    # Succeeds once terminated.
    disarmed = deadline.disarm_termination_deadline(
        schedule_name="ff-warm-ami-1",
        instance_id="i-0123456789abcdef0",
        ec2_client=FakeEC2("terminated"),
        scheduler_client=FakeScheduler(),
    )
    assert disarmed["status"] == "DELETED"
    assert deleted == ["ff-warm-ami-1"]

    # Already-deleted schedule is idempotent.
    absent = deadline.disarm_termination_deadline(
        schedule_name="missing-sched",
        instance_id="i-0123456789abcdef0",
        ec2_client=FakeEC2("terminated"),
        scheduler_client=FakeScheduler(),
    )
    assert absent["status"] == "ALREADY_ABSENT"


def test_m7a_large_ceiling_and_bounded_lease_requires_deadline_role(tmp_path: Path):
    assert plan.per_build_ceiling_usd("m7a.large", 3600) == pytest.approx(0.20)
    repo_root = Path(__file__).resolve().parents[2]
    shim = tmp_path / "aws"
    shim.write_text("#!/bin/sh\necho unexpected-aws-call >&2\nexit 1\n", encoding="utf-8")
    shim.chmod(0o755)
    env = {
        k: v
        for k, v in os.environ.items()
        if k
        not in {"FF_WARM_AMI_DEADLINE_ROLE_ARN", "FF_WARM_AMI_MAX_USD", "FF_WARM_AMI_EXPIRES_UTC"}
    }
    env["PATH"] = f"{tmp_path}{os.pathsep}{env.get('PATH', '')}"
    result = subprocess.run(
        [
            "bash",
            str(repo_root / "infra/batch/build-warm-ami.sh"),
            _VALID_URI,
            "--max-usd",
            "2.00",
            "--expires-utc",
            "2099-01-01T00:00:00Z",
        ],
        cwd=repo_root,
        env=env,
        capture_output=True,
        text=True,
        timeout=10,
    )
    assert result.returncode == 2
    assert "require --deadline-role-arn" in result.stderr
    assert "unexpected-aws-call" not in result.stderr
