"""Explicit CloudFormation foundation lifecycle, drift, access, and image promotion tool.

Read-only subcommands (``verify``, ``simulate-access``, ``drift``) inspect live
state without mutations. Mutating subcommands (``plan``, ``apply-foundation``,
``apply-maintenance``, ``promote``) require ``FF_AWS_ACCOUNT_ID`` matching STS
caller identity and enforce reviewed change-set SHA-256 + removal guards.
"""

from __future__ import annotations

if not __package__:
    import sys as _sys
    from pathlib import Path as _Path

    _infra_root = str(_Path(__file__).resolve().parents[1])
    if _infra_root not in _sys.path:
        _sys.path.insert(0, _infra_root)
    __import__("foundation")
    __package__ = "foundation"

import argparse
import hashlib
import json
import os
import re
import subprocess
import time
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

import boto3
import yaml
from botocore.exceptions import ClientError

from . import templates

REPO_ROOT = Path(__file__).resolve().parents[2]
MAINTENANCE_TEMPLATE_PATH = REPO_ROOT / "infra/maintenance/template.yaml"
STACK_NAMES = {
    "access": "ff-access",
    "foundation": "ff-foundation",
    "maintenance": "ff-maintenance",
}
COMPLETE_STACK_STATUSES = {"CREATE_COMPLETE", "UPDATE_COMPLETE", "IMPORT_COMPLETE"}
STATEFUL_RESOURCE_TYPES = frozenset(
    {
        "AWS::S3::Bucket",
        "AWS::DynamoDB::Table",
        "AWS::ECR::Repository",
    }
)
_DIGEST_RE = re.compile(r"^sha256:[0-9a-f]{64}$")
_TAG_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")


def canonical_json(value: object) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def template_digest(template_body: str | Mapping[str, Any]) -> str:
    """Compute a normalized SHA-256 digest over a JSON/YAML string or parsed mapping."""
    parsed = (
        dict(template_body) if isinstance(template_body, Mapping) else yaml.safe_load(template_body)
    )
    return hashlib.sha256(canonical_json(parsed).encode("utf-8")).hexdigest()


def policy_equivalent(first: dict[str, Any], second: dict[str, Any]) -> bool:
    """Compare IAM policies ignoring AWS singleton-to-list normalization and ordering."""

    def normalize(doc: dict[str, Any]) -> dict[str, Any]:
        result = json.loads(canonical_json(doc))
        stmts = result.get("Statement", [])
        if isinstance(stmts, dict):
            stmts = [stmts]
        for stmt in stmts:
            for field in ("Action", "NotAction", "Resource", "NotResource"):
                if field in stmt:
                    vals = stmt[field] if isinstance(stmt[field], list) else [stmt[field]]
                    stmt[field] = sorted(vals, key=canonical_json)
        result["Statement"] = sorted(stmts, key=canonical_json)
        return result

    return normalize(first) == normalize(second)


def emit_json(value: object, output_path: str | None = None) -> None:
    text = json.dumps(value, indent=2, sort_keys=True, default=str) + "\n"
    if output_path:
        target = Path(output_path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(text, encoding="utf-8")
    print(text, end="")


def require_live_account(sts_client: Any = None) -> str:
    """Refuse live operations unless ``FF_AWS_ACCOUNT_ID`` matches STS identity."""
    expected = os.environ.get("FF_AWS_ACCOUNT_ID", "").strip()
    if not re.fullmatch(r"[0-9]{12}", expected):
        raise RuntimeError(
            "FF_AWS_ACCOUNT_ID must be set to a 12-digit AWS account ID for live operations"
        )
    client = sts_client if sts_client is not None else boto3.client("sts")
    actual = str(client.get_caller_identity()["Account"])
    if actual != expected:
        raise RuntimeError(
            f"STS caller account {actual} differs from expected FF_AWS_ACCOUNT_ID {expected}"
        )
    return actual


def load_stack_template(stack_key: str) -> str:
    if stack_key == "access":
        return json.dumps(templates.build_access_template(), sort_keys=True, indent=2) + "\n"
    if stack_key == "foundation":
        return json.dumps(templates.build_foundation_template(), sort_keys=True, indent=2) + "\n"
    if stack_key == "maintenance":
        return MAINTENANCE_TEMPLATE_PATH.read_text(encoding="utf-8")
    raise ValueError(f"unknown stack: {stack_key!r}")


def _extract_removals(changes: list[dict[str, Any]]) -> list[dict[str, str]]:
    removals: list[dict[str, str]] = []
    for entry in changes:
        rc = entry.get("ResourceChange", {})
        action = rc.get("Action")
        replacement = rc.get("Replacement")
        if action == "Remove" or replacement == "True":
            removals.append(
                {
                    "logical_id": str(rc.get("LogicalResourceId", "")),
                    "resource_type": str(rc.get("ResourceType", "")),
                    "action": str(action or ""),
                    "replacement": str(replacement or ""),
                }
            )
    return removals


def plan_stack(
    stack_key: str,
    *,
    region: str = templates.ACCESS_REGION,
    cfn_client: Any = None,
    sts_client: Any = None,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> dict[str, Any]:
    """Create an unapplied CloudFormation change set and return a reviewable receipt."""
    account = require_live_account(sts_client)
    stack_name = STACK_NAMES[stack_key]
    parameters: list[dict[str, str]] = []
    if stack_key == "access":
        bucket = templates.artifact_bucket()
        if bucket == templates.PLACEHOLDER_BUCKET:
            raise ValueError(
                "FF_ARTIFACT_BUCKET or S3_BUCKET must be set to the real artifact bucket "
                "when planning the access stack"
            )
        parameters = [
            {"ParameterKey": "ArtifactBucket", "ParameterValue": bucket},
            {"ParameterKey": "GitHubOidcSub", "ParameterValue": templates.github_oidc_sub()},
        ]
    body = load_stack_template(stack_key)
    sha = template_digest(body)
    cfn = (
        cfn_client if cfn_client is not None else boto3.client("cloudformation", region_name=region)
    )

    exists = True
    try:
        cfn.describe_stacks(StackName=stack_name)
    except ClientError as exc:
        if "does not exist" in str(exc):
            exists = False
        else:
            raise

    cs_name = f"{stack_name}-plan-{int(time.time())}"
    kwargs: dict[str, Any] = {
        "StackName": stack_name,
        "ChangeSetName": cs_name,
        "ChangeSetType": "UPDATE" if exists else "CREATE",
        "TemplateBody": body,
        "Capabilities": ["CAPABILITY_NAMED_IAM"],
    }
    if parameters:
        kwargs["Parameters"] = parameters
    if stack_key == "foundation":
        kwargs["RoleARN"] = f"arn:aws:iam::{account}:role/ff-foundation-service"
    created = cfn.create_change_set(**kwargs)
    cs_id = str(created["Id"])

    described: dict[str, Any] = {}
    for _ in range(60):
        described = cfn.describe_change_set(ChangeSetName=cs_id)
        status = str(described.get("Status") or "")
        if status not in {"CREATE_PENDING", "CREATE_IN_PROGRESS"}:
            break
        sleep_fn(2.0)
    status = str(described.get("Status") or "")
    if status in {"CREATE_PENDING", "CREATE_IN_PROGRESS"}:
        raise RuntimeError(f"change set {cs_id} did not finish creating (status={status})")
    if status == "FAILED":
        reason = str(described.get("StatusReason") or "")
        raise RuntimeError(f"change set {cs_id} failed: {reason}")
    changes = list(described.get("Changes", []))
    return {
        "status": "PLANNED",
        "account_id": account,
        "region": region,
        "stack": stack_name,
        "change_set_id": cs_id,
        "template_sha256": sha,
        "change_count": len(changes),
        "removals": _extract_removals(changes),
    }


def apply_change_set(
    stack_key: str,
    *,
    change_set_id: str,
    expected_template_sha256: str,
    allow_remove: set[str] | None = None,
    region: str = templates.ACCESS_REGION,
    cfn_client: Any = None,
    sts_client: Any = None,
) -> dict[str, Any]:
    """Verify template SHA-256 and removal policy before executing a reviewed change set."""
    account = require_live_account(sts_client)
    stack_name = STACK_NAMES[stack_key]
    cfn = (
        cfn_client if cfn_client is not None else boto3.client("cloudformation", region_name=region)
    )
    described = cfn.describe_change_set(ChangeSetName=change_set_id)
    if described.get("StackName") != stack_name:
        raise ValueError(
            f"change set belongs to stack {described.get('StackName')!r}, expected {stack_name!r}"
        )
    template_response = cfn.get_template(ChangeSetName=change_set_id)
    actual_sha = template_digest(template_response["TemplateBody"])
    if actual_sha != expected_template_sha256:
        raise ValueError(
            f"change-set template SHA-256 {actual_sha} differs from reviewed "
            f"{expected_template_sha256}"
        )
    allowed = allow_remove or set()
    removals = _extract_removals(list(described.get("Changes", [])))
    for item in removals:
        if item["resource_type"] in STATEFUL_RESOURCE_TYPES:
            raise ValueError(
                f"refusing removal/replacement of stateful resource "
                f"{item['logical_id']} ({item['resource_type']})"
            )
        if item["logical_id"] not in allowed:
            raise ValueError(
                f"unapproved resource removal/replacement: {item['logical_id']} "
                "(pass --allow-remove to explicitly approve non-stateful removals)"
            )
    cfn.execute_change_set(ChangeSetName=change_set_id, StackName=stack_name)
    return {
        "status": "APPLIED",
        "account_id": account,
        "region": region,
        "stack": stack_name,
        "change_set_id": change_set_id,
        "template_sha256": actual_sha,
        "approved_removals": sorted(allowed),
    }


def verify_foundation(
    *,
    region: str = templates.ACCESS_REGION,
    cfn_client: Any = None,
    ecr_client: Any = None,
    s3_client: Any = None,
    cloudtrail_client: Any = None,
    sns_client: Any = None,
    sts_client: Any = None,
) -> dict[str, Any]:
    """Verify live stack statuses, ECR immutability, CloudTrail validation, and SNS alerts."""
    account = require_live_account(sts_client)
    cfn = cfn_client or boto3.client("cloudformation", region_name=region)
    ecr = ecr_client or boto3.client("ecr", region_name=region)
    s3 = s3_client or boto3.client("s3", region_name=region)
    ct = cloudtrail_client or boto3.client("cloudtrail", region_name=region)
    sns = sns_client or boto3.client("sns", region_name=region)

    failures: list[str] = []
    for stack_name in (STACK_NAMES["access"], STACK_NAMES["foundation"]):
        try:
            status = cfn.describe_stacks(StackName=stack_name)["Stacks"][0]["StackStatus"]
            if status not in COMPLETE_STACK_STATUSES:
                failures.append(f"{stack_name}: unexpected stack status {status}")
        except ClientError as exc:
            failures.append(f"{stack_name}: {exc.response['Error']['Code']}")

    try:
        repos = ecr.describe_repositories(repositoryNames=[templates.PINNED_REPOSITORY])[
            "repositories"
        ]
        if not repos or repos[0].get("imageTagMutability") != "IMMUTABLE":
            failures.append(f"{templates.PINNED_REPOSITORY}: imageTagMutability is not IMMUTABLE")
    except ClientError as exc:
        failures.append(f"ecr:{templates.PINNED_REPOSITORY}: {exc.response['Error']['Code']}")

    trail_bucket = f"ff-cloudtrail-{account}-{region}"
    try:
        versioning = s3.get_bucket_versioning(Bucket=trail_bucket).get("Status")
        if versioning != "Enabled":
            failures.append(f"{trail_bucket}: versioning is {versioning!r}, expected 'Enabled'")
    except ClientError as exc:
        failures.append(f"s3:{trail_bucket}: {exc.response['Error']['Code']}")

    try:
        trails = ct.describe_trails(trailNameList=[templates.TRAIL_NAME]).get("trailList", [])
        if not trails or not trails[0].get("LogFileValidationEnabled"):
            failures.append(f"cloudtrail:{templates.TRAIL_NAME}: log file validation disabled")
    except ClientError as exc:
        failures.append(f"cloudtrail:{templates.TRAIL_NAME}: {exc.response['Error']['Code']}")

    try:
        topic_arn = f"arn:aws:sns:{region}:{account}:ff-operations"
        subs = sns.list_subscriptions_by_topic(TopicArn=topic_arn).get("Subscriptions", [])
        confirmed = [
            s
            for s in subs
            if s.get("SubscriptionArn") and s["SubscriptionArn"] != "PendingConfirmation"
        ]
        if not confirmed:
            failures.append("sns:ff-operations: no confirmed alert subscription")
    except ClientError as exc:
        failures.append(f"sns:ff-operations: {exc.response['Error']['Code']}")

    return {
        "status": "VERIFIED_CONFIGURATION" if not failures else "VERIFICATION_FAILED",
        "account_id": account,
        "region": region,
        "failures": failures,
    }


def simulate_access(
    *,
    region: str = templates.ACCESS_REGION,
    iam_client: Any = None,
    sts_client: Any = None,
) -> dict[str, Any]:
    """Check key IAM boundary invariants via ``iam:SimulatePrincipalPolicy``."""
    account = require_live_account(sts_client)
    iam = iam_client or boto3.client("iam", region_name=region)
    checks = [
        (
            f"arn:aws:iam::{account}:role/ff-github-image-publisher",
            "ecr:BatchDeleteImage",
            f"arn:aws:ecr:{region}:{account}:repository/{templates.PINNED_REPOSITORY}",
            "explicitDeny",
        ),
        (
            f"arn:aws:iam::{account}:role/ff-watched-deadline",
            "ec2:TerminateInstances",
            f"arn:aws:ec2:{region}:{account}:instance/i-00000000000000000",
            "implicitDeny",
        ),
    ]
    results: list[dict[str, str]] = []
    passed = True
    for role_arn, action, resource_arn, expected_decision in checks:
        evals = iam.simulate_principal_policy(
            PolicySourceArn=role_arn,
            ActionNames=[action],
            ResourceArns=[resource_arn],
        ).get("EvaluationResults", [])
        actual = str(evals[0].get("EvalDecision", "")) if evals else "missing"
        ok = actual == expected_decision
        passed = passed and ok
        results.append(
            {
                "role": role_arn,
                "action": action,
                "resource": resource_arn,
                "expected": expected_decision,
                "actual": actual,
                "status": "PASS" if ok else "FAIL",
            }
        )
    return {
        "status": "PASSED" if passed else "FAILED",
        "account_id": account,
        "checks": results,
    }


def check_drift(
    stacks: tuple[str, ...] = ("access", "foundation"),
    *,
    region: str = templates.ACCESS_REGION,
    cfn_client: Any = None,
    sts_client: Any = None,
) -> dict[str, Any]:
    """Run CloudFormation drift detection across declared stacks."""
    account = require_live_account(sts_client)
    cfn = cfn_client or boto3.client("cloudformation", region_name=region)
    statuses: dict[str, str] = {}
    all_in_sync = True
    for key in stacks:
        name = STACK_NAMES[key]
        detection_id = cfn.detect_stack_drift(StackName=name)["StackDriftDetectionId"]
        detail = cfn.describe_stack_drift_detection_status(StackDriftDetectionId=detection_id)
        drift_status = str(detail.get("StackDriftStatus", "UNKNOWN"))
        statuses[name] = drift_status
        if drift_status != "IN_SYNC":
            all_in_sync = False
    return {
        "status": "IN_SYNC" if all_in_sync else "DRIFTED",
        "account_id": account,
        "region": region,
        "stacks": statuses,
    }


def promote_image(
    *,
    digest: str,
    tag: str,
    source_repository: str = "ff-training",
    target_repository: str = templates.PINNED_REPOSITORY,
    region: str = templates.ACCESS_REGION,
    ecr_client: Any = None,
    sts_client: Any = None,
    runner: Callable[..., subprocess.CompletedProcess[str]] = subprocess.run,
) -> dict[str, Any]:
    """Copy a verified digest from rolling ECR repo to immutable pinned repo via skopeo."""
    if not _DIGEST_RE.fullmatch(digest):
        raise ValueError(f"digest must match sha256:<64 hex>, got {digest!r}")
    if not _TAG_RE.fullmatch(tag):
        raise ValueError(f"invalid permanent tag: {tag!r}")
    account = require_live_account(sts_client)
    ecr = ecr_client or boto3.client("ecr", region_name=region)
    registry = f"{account}.dkr.ecr.{region}.amazonaws.com"
    source_ref = f"docker://{registry}/{source_repository}@{digest}"
    target_ref = f"docker://{registry}/{target_repository}:{tag}"
    runner(
        ["skopeo", "copy", "--all", "--preserve-digests", source_ref, target_ref],
        check=True,
        capture_output=True,
        text=True,
    )
    images = ecr.describe_images(
        repositoryName=target_repository, imageIds=[{"imageTag": tag}]
    ).get("imageDetails", [])
    if not images or images[0].get("imageDigest") != digest:
        raise RuntimeError(f"promoted tag {target_repository}:{tag} digest mismatch: {images!r}")
    return {
        "status": "PROMOTED",
        "account_id": account,
        "region": region,
        "source": f"{source_repository}@{digest}",
        "target": f"{target_repository}:{tag}",
        "image_digest": digest,
        "image_uri": f"{target_repository}@{digest}",
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--region", default=os.environ.get("AWS_REGION", templates.ACCESS_REGION))
    parser.add_argument("--output", help="Write JSON receipt to this path")
    sub = parser.add_subparsers(dest="command", required=True)

    p_plan = sub.add_parser("plan", help="Create an unapplied CloudFormation change set")
    p_plan.add_argument("stack", choices=("access", "foundation", "maintenance"))

    for cmd in ("apply-access", "apply-foundation", "apply-maintenance"):
        p_apply = sub.add_parser(cmd, help="Execute a reviewed change set verified by template SHA")
        p_apply.add_argument("--change-set-id", required=True)
        p_apply.add_argument("--template-sha256", required=True)
        p_apply.add_argument("--allow-remove", default="")

    sub.add_parser("verify", help="Verify deployed foundation configuration")
    sub.add_parser("simulate-access", help="Simulate IAM boundary invariants")
    sub.add_parser("drift", help="Check CloudFormation stack drift")

    p_promote = sub.add_parser("promote", help="Copy and verify a pinned image digest via skopeo")
    p_promote.add_argument("--digest", required=True)
    p_promote.add_argument("--tag", required=True)
    p_promote.add_argument("--source-repository", default="ff-training")
    p_promote.add_argument("--target-repository", default=templates.PINNED_REPOSITORY)

    args = parser.parse_args(argv)
    if args.command == "plan":
        receipt = plan_stack(args.stack, region=args.region)
    elif args.command in ("apply-access", "apply-foundation", "apply-maintenance"):
        stack_key = args.command.removeprefix("apply-")
        allowed = {item.strip() for item in args.allow_remove.split(",") if item.strip()}
        receipt = apply_change_set(
            stack_key,
            change_set_id=args.change_set_id,
            expected_template_sha256=args.template_sha256,
            allow_remove=allowed,
            region=args.region,
        )
    elif args.command == "verify":
        receipt = verify_foundation(region=args.region)
    elif args.command == "simulate-access":
        receipt = simulate_access(region=args.region)
    elif args.command == "drift":
        receipt = check_drift(region=args.region)
    else:
        receipt = promote_image(
            digest=args.digest,
            tag=args.tag,
            source_repository=args.source_repository,
            target_repository=args.target_repository,
            region=args.region,
        )
    emit_json(receipt, args.output)
    return 0 if receipt.get("status") not in {"VERIFICATION_FAILED", "FAILED", "DRIFTED"} else 1


if __name__ == "__main__":
    raise SystemExit(main())
