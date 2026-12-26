"""Offline structural tests for the declarative AWS foundation CloudFormation templates."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import pytest

from infra.foundation import manage, templates

pytestmark = pytest.mark.unit


def test_access_template_declares_scoped_oidc_roles_and_deadline_role(monkeypatch):
    monkeypatch.delenv("FF_ARTIFACT_BUCKET", raising=False)
    monkeypatch.delenv("S3_BUCKET", raising=False)
    doc = templates.build_access_template()
    resources = doc["Resources"]

    assert doc["Parameters"]["ArtifactBucket"]["Default"] == templates.PLACEHOLDER_BUCKET
    assert resources["GitHubOidcProvider"]["Type"] == "AWS::IAM::OIDCProvider"
    assert resources["GitHubOidcProvider"]["Properties"]["ClientIdList"] == ["sts.amazonaws.com"]

    role_names = {
        res["Properties"]["RoleName"]
        for res in resources.values()
        if res["Type"] == "AWS::IAM::Role"
    }
    assert set(templates.OIDC_ROLES) <= role_names
    assert "ff-watched-deadline" in role_names
    assert "ff-foundation-service" in role_names

    # Every GitHub OIDC role must trust only the GitHubOidcProvider with main-branch sub condition.
    for res in resources.values():
        if res["Type"] != "AWS::IAM::Role":
            continue
        name = res["Properties"]["RoleName"]
        if name not in templates.OIDC_ROLES:
            continue
        stmt = res["Properties"]["AssumeRolePolicyDocument"]["Statement"][0]
        assert stmt["Action"] == "sts:AssumeRoleWithWebIdentity"
        cond = stmt["Condition"]["StringEquals"]
        assert cond["token.actions.githubusercontent.com:aud"] == "sts.amazonaws.com"
        assert cond["token.actions.githubusercontent.com:sub"] == {"Ref": "GitHubOidcSub"}

    # Image publisher explicitly denies deletion of pinned runtime images.
    img_stmts = resources["GitHubImagePublisherRole"]["Properties"]["Policies"][0][
        "PolicyDocument"
    ]["Statement"]
    deny = next(s for s in img_stmts if s["Sid"] == "DenyPinnedImageDeletion")
    assert deny["Effect"] == "Deny"
    assert "ecr:BatchDeleteImage" in deny["Action"]

    # Serving deploy role can pass ECS execution and task roles to ecs-tasks only.
    serving_stmts = resources["GitHubServingDeployRole"]["Properties"]["Policies"][0][
        "PolicyDocument"
    ]["Statement"]
    pass_stmt = next(s for s in serving_stmts if s["Sid"] == "PassServingTaskRoles")
    assert pass_stmt["Action"] == "iam:PassRole"
    assert (
        pass_stmt["Condition"]["StringEquals"]["iam:PassedToService"] == "ecs-tasks.amazonaws.com"
    )
    passed_targets = [entry["Fn::Sub"] for entry in pass_stmt["Resource"]]
    assert any("role/ecsTaskExecutionRole" in target for target in passed_targets)
    assert any("role/fantasyTaskRole" in target for target in passed_targets)

    # Watched deadline role can only terminate project-tagged builder/canary instances.
    deadline_stmts = resources["WatchedDeadlineRole"]["Properties"]["Policies"][0][
        "PolicyDocument"
    ]["Statement"]
    term = deadline_stmts[0]
    assert term["Action"] == ["ec2:TerminateInstances"]
    assert (
        term["Condition"]["StringEquals"]["aws:ResourceTag/Project"] == templates.PROJECT_TAG_VALUE
    )


def test_foundation_template_hardens_ecr_cloudtrail_budget_and_logs():
    doc = templates.build_foundation_template()
    resources = doc["Resources"]

    # Pinned runtime and maintenance repositories are immutable and retained; CPU repo protects all tags except latest.
    cpu_repo = resources["CpuTrainingRepository"]
    assert cpu_repo["Properties"]["RepositoryName"] == "ff-training-cpu"
    assert cpu_repo["DeletionPolicy"] == "Retain"
    assert cpu_repo["Properties"]["ImageTagMutability"] == "IMMUTABLE_WITH_EXCLUSION"
    assert cpu_repo["Properties"]["ImageTagMutabilityExclusionFilters"] == [
        {
            "ImageTagMutabilityExclusionFilterType": "WILDCARD",
            "ImageTagMutabilityExclusionFilterValue": "latest",
        }
    ]
    for logical in ("PinnedTrainingRepository", "MaintenanceRepository"):
        repo = resources[logical]
        assert repo["DeletionPolicy"] == "Retain"
        assert repo["Properties"]["ImageTagMutability"] == "IMMUTABLE"

    # CloudTrail bucket is versioned, encrypted, private, and denies assumed-role deletion.
    bucket = resources["CloudTrailBucket"]
    assert bucket["DeletionPolicy"] == "Retain"
    assert bucket["Properties"]["VersioningConfiguration"]["Status"] == "Enabled"
    assert bucket["Properties"]["PublicAccessBlockConfiguration"]["BlockPublicAcls"] is True
    policy_stmts = resources["CloudTrailBucketPolicy"]["Properties"]["PolicyDocument"]["Statement"]
    deny_audit = next(s for s in policy_stmts if s["Sid"] == "DenyAuditDeletionByAssumedRoles")
    assert deny_audit["Effect"] == "Deny"
    principals = [
        entry["Fn::Sub"] for entry in deny_audit["Condition"]["ArnLike"]["aws:PrincipalArn"]
    ]
    assert any(":iam::${AWS::AccountId}:role/*" in pattern for pattern in principals)
    assert any(":sts::${AWS::AccountId}:assumed-role/*" in pattern for pattern in principals)

    trail = resources["AuditTrail"]["Properties"]
    assert trail["IsMultiRegionTrail"] is True
    assert trail["EnableLogFileValidation"] is True
    assert resources["MonthlyCostBudget"]["Type"] == "AWS::Budgets::Budget"
    assert resources["BatchJobLogGroup"]["Properties"]["RetentionInDays"] == 30


def test_render_all_is_deterministic_and_contains_no_real_identifiers(tmp_path: Path, monkeypatch):
    monkeypatch.delenv("FF_AWS_ACCOUNT_ID", raising=False)
    monkeypatch.delenv("FF_ALERT_EMAIL", raising=False)
    monkeypatch.delenv("FF_GITHUB_OIDC_SUB", raising=False)
    monkeypatch.delenv("FF_DOCKERHUB_CREDENTIAL_ARN", raising=False)

    first = templates.render_all(tmp_path)
    second = templates.render_all(tmp_path)
    assert first == second
    assert set(first) == {"access.json", "foundation.json"}

    for filename in first:
        raw = (tmp_path / filename).read_text(encoding="utf-8")
        json.loads(raw)
        # Only placeholder 111122223333 may appear as a 12-digit account ID.
        accounts = set(re.findall(r"\b[0-9]{12}\b", raw))
        assert accounts <= {templates.PLACEHOLDER_ACCOUNT}


class _FakeSTS:
    def __init__(self, account: str = templates.PLACEHOLDER_ACCOUNT) -> None:
        self.account = account

    def get_caller_identity(self) -> dict[str, str]:
        return {"Account": self.account}


def test_plan_stack_enforces_bucket_role_arn_and_polls_change_set(monkeypatch):
    monkeypatch.setenv("FF_AWS_ACCOUNT_ID", templates.PLACEHOLDER_ACCOUNT)
    monkeypatch.delenv("FF_ARTIFACT_BUCKET", raising=False)
    monkeypatch.delenv("S3_BUCKET", raising=False)

    # Planning access stack must fail closed without a real artifact bucket.
    with pytest.raises(ValueError, match="real artifact bucket"):
        manage.plan_stack("access", sts_client=_FakeSTS(), sleep_fn=lambda _: None)

    created_calls: list[dict[str, Any]] = []
    poll_states = [
        {"Status": "CREATE_PENDING", "Changes": []},
        {"Status": "CREATE_IN_PROGRESS", "Changes": []},
        {
            "Status": "CREATE_COMPLETE",
            "Changes": [
                {
                    "ResourceChange": {
                        "Action": "Add",
                        "LogicalResourceId": "GitHubOidcProvider",
                        "ResourceType": "AWS::IAM::OIDCProvider",
                    }
                }
            ],
        },
    ]

    class FakeCFN:
        def __init__(self, states: list[dict[str, Any]]) -> None:
            self._states = list(states)

        def describe_stacks(self, *, StackName: str) -> dict[str, Any]:
            return {"Stacks": [{"StackName": StackName, "StackStatus": "UPDATE_COMPLETE"}]}

        def create_change_set(self, **kwargs: Any) -> dict[str, str]:
            created_calls.append(kwargs)
            return {"Id": "arn:aws:cloudformation:us-east-1:111122223333:changeSet/test/1"}

        def describe_change_set(self, *, ChangeSetName: str) -> dict[str, Any]:
            assert ChangeSetName.endswith("/test/1")
            return self._states.pop(0)

    monkeypatch.setenv("FF_ARTIFACT_BUCKET", "fantasy-football-artifacts-prod")
    sleeps: list[float] = []
    receipt = manage.plan_stack(
        "access",
        cfn_client=FakeCFN(poll_states),
        sts_client=_FakeSTS(),
        sleep_fn=sleeps.append,
    )
    assert receipt["status"] == "PLANNED"
    assert receipt["change_count"] == 1
    assert len(sleeps) == 2
    params = {p["ParameterKey"]: p["ParameterValue"] for p in created_calls[0]["Parameters"]}
    assert params["ArtifactBucket"] == "fantasy-football-artifacts-prod"
    assert "RoleARN" not in created_calls[0]

    # Planning foundation passes the explicit CloudFormation service role ARN.
    created_calls.clear()
    manage.plan_stack(
        "foundation",
        cfn_client=FakeCFN([{"Status": "CREATE_COMPLETE", "Changes": []}]),
        sts_client=_FakeSTS(),
        sleep_fn=lambda _: None,
    )
    assert (
        created_calls[0]["RoleARN"]
        == f"arn:aws:iam::{templates.PLACEHOLDER_ACCOUNT}:role/ff-foundation-service"
    )

    # Failed change set raises RuntimeError with AWS status reason.
    with pytest.raises(RuntimeError, match="validation error"):
        manage.plan_stack(
            "foundation",
            cfn_client=FakeCFN([{"Status": "FAILED", "StatusReason": "validation error"}]),
            sts_client=_FakeSTS(),
            sleep_fn=lambda _: None,
        )


def test_apply_change_set_handles_parsed_dict_template_body(monkeypatch):
    monkeypatch.setenv("FF_AWS_ACCOUNT_ID", templates.PLACEHOLDER_ACCOUNT)
    raw_body = manage.load_stack_template("foundation")
    expected_sha = manage.template_digest(raw_body)
    parsed_dict = json.loads(raw_body)
    assert manage.template_digest(parsed_dict) == expected_sha

    executed: list[dict[str, str]] = []

    class FakeCFN:
        def describe_change_set(self, *, ChangeSetName: str) -> dict[str, Any]:
            assert ChangeSetName == "cs-123"
            return {"StackName": "ff-foundation", "Changes": []}

        def get_template(self, *, ChangeSetName: str) -> dict[str, Any]:
            assert ChangeSetName == "cs-123"
            # boto3 returns JSON templates as a parsed Python dict containing regex backslashes.
            return {"TemplateBody": parsed_dict}

        def execute_change_set(self, *, ChangeSetName: str, StackName: str) -> None:
            executed.append({"ChangeSetName": ChangeSetName, "StackName": StackName})

    receipt = manage.apply_change_set(
        "foundation",
        change_set_id="cs-123",
        expected_template_sha256=expected_sha,
        cfn_client=FakeCFN(),
        sts_client=_FakeSTS(),
    )
    assert receipt["status"] == "APPLIED"
    assert executed == [{"ChangeSetName": "cs-123", "StackName": "ff-foundation"}]
