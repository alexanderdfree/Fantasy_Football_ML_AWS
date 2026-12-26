"""Render standalone CloudFormation JSON templates from one offline source of truth.

This module only writes local JSON templates under ``infra/.local/templates/``
and never calls AWS. Tracked files hold zero real AWS account IDs or personal
email addresses: offline renders substitute valid placeholders when environment
variables are unset, while live operations in ``infra/foundation/manage.py``
require explicit ``FF_AWS_ACCOUNT_ID`` matching STS caller identity.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUT_DIR = REPO_ROOT / "infra/.local/templates"
PLACEHOLDER_ACCOUNT = "111122223333"
ACCESS_REGION = "us-east-1"
PULL_THROUGH_PREFIX = "dockerhub"
PULL_THROUGH_UPSTREAM_REGISTRY = "docker-hub"
PULL_THROUGH_UPSTREAM_URL = "registry-1.docker.io"
TRAIL_NAME = "ff-audit-trail"
PROJECT_TAG_VALUE = "fantasy-football"
TAGS = [{"Key": "Project", "Value": PROJECT_TAG_VALUE}]

OIDC_ROLES: tuple[str, ...] = (
    "ff-github-infra-deploy",
    "ff-github-image-publisher",
    "ff-github-serving-deploy",
    "ff-github-batch-operator",
    "ff-github-data-maintenance",
)
PINNED_REPOSITORY = "ff-training-pinned"
REPOSITORIES: tuple[str, ...] = (
    "ff-training",
    "ff-training-cpu",
    PINNED_REPOSITORY,
    "fantasy-predictor",
    "ff-maintenance",
)
PLACEHOLDER_BUCKET = "ff-artifacts-placeholder"


def _operator_value(name: str, pattern: str, placeholder: str) -> str:
    value = os.environ.get(name, "").strip() or placeholder
    if not re.fullmatch(pattern, value):
        raise ValueError(f"{name} has an invalid format: {value!r}")
    return value


def operator_account() -> str:
    return _operator_value("FF_AWS_ACCOUNT_ID", r"[0-9]{12}", PLACEHOLDER_ACCOUNT)


def alert_email() -> str:
    return _operator_value("FF_ALERT_EMAIL", r"[^@\s]+@[^@\s]+\.[^@\s]+", "alerts@example.invalid")


def github_oidc_sub() -> str:
    return _operator_value(
        "FF_GITHUB_OIDC_SUB",
        r"repo:[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+:ref:refs/heads/main",
        "repo:example/fantasy-football-ml:ref:refs/heads/main",
    )


def artifact_bucket() -> str:
    raw = (
        os.environ.get("FF_ARTIFACT_BUCKET", "").strip()
        or os.environ.get("S3_BUCKET", "").strip()
        or PLACEHOLDER_BUCKET
    )
    if not re.fullmatch(r"[a-z0-9][a-z0-9.-]{1,61}[a-z0-9]", raw):
        raise ValueError(f"FF_ARTIFACT_BUCKET/S3_BUCKET has an invalid format: {raw!r}")
    return raw


def dockerhub_credential_arn() -> str:
    account = operator_account()
    return _operator_value(
        "FF_DOCKERHUB_CREDENTIAL_ARN",
        r"arn:aws:secretsmanager:[a-z0-9-]+:[0-9]{12}:secret:ecr-pullthroughcache/[A-Za-z0-9/_+=.@-]+",
        f"arn:aws:secretsmanager:{ACCESS_REGION}:{account}:secret:ecr-pullthroughcache/dockerhub-EXAMPLE",
    )


def _sub(value: str) -> dict[str, str]:
    return {"Fn::Sub": value}


def _ref(value: str) -> dict[str, str]:
    return {"Ref": value}


def _getatt(logical_id: str, attr: str = "Arn") -> dict[str, list[str]]:
    return {"Fn::GetAtt": [logical_id, attr]}


def _oidc_trust_policy() -> dict[str, Any]:
    return {
        "Version": "2012-10-17",
        "Statement": [
            {
                "Effect": "Allow",
                "Principal": {"Federated": _getatt("GitHubOidcProvider", "Arn")},
                "Action": "sts:AssumeRoleWithWebIdentity",
                "Condition": {
                    "StringEquals": {
                        "token.actions.githubusercontent.com:aud": "sts.amazonaws.com",
                        "token.actions.githubusercontent.com:sub": _ref("GitHubOidcSub"),
                    }
                },
            }
        ],
    }


def build_access_template() -> dict[str, Any]:
    """Build the ``ff-access`` CloudFormation template (OIDC provider + scoped roles)."""
    resources: dict[str, Any] = {
        "GitHubOidcProvider": {
            "Type": "AWS::IAM::OIDCProvider",
            "Properties": {
                "Url": "https://token.actions.githubusercontent.com",
                "ClientIdList": ["sts.amazonaws.com"],
                "Tags": TAGS,
            },
        },
        "FoundationServiceRole": {
            "Type": "AWS::IAM::Role",
            "Properties": {
                "RoleName": "ff-foundation-service",
                "AssumeRolePolicyDocument": {
                    "Version": "2012-10-17",
                    "Statement": [
                        {
                            "Effect": "Allow",
                            "Principal": {"Service": "cloudformation.amazonaws.com"},
                            "Action": "sts:AssumeRole",
                        }
                    ],
                },
                "Policies": [
                    {
                        "PolicyName": "FoundationResourceManagement",
                        "PolicyDocument": {
                            "Version": "2012-10-17",
                            "Statement": [
                                {
                                    "Sid": "ManageFoundationResources",
                                    "Effect": "Allow",
                                    "Action": [
                                        "ecr:*",
                                        "s3:CreateBucket",
                                        "s3:PutBucketVersioning",
                                        "s3:PutEncryptionConfiguration",
                                        "s3:PutBucketPublicAccessBlock",
                                        "s3:PutBucketPolicy",
                                        "s3:PutLifecycleConfiguration",
                                        "s3:Get*",
                                        "s3:ListBucket",
                                        "cloudtrail:*",
                                        "logs:CreateLogGroup",
                                        "logs:PutRetentionPolicy",
                                        "logs:DescribeLogGroups",
                                        "sns:CreateTopic",
                                        "sns:Subscribe",
                                        "sns:GetTopicAttributes",
                                        "sns:SetTopicAttributes",
                                        "budgets:*",
                                    ],
                                    "Resource": "*",
                                }
                            ],
                        },
                    }
                ],
                "Tags": TAGS,
            },
        },
        "GitHubInfraDeployRole": {
            "Type": "AWS::IAM::Role",
            "Properties": {
                "RoleName": "ff-github-infra-deploy",
                "AssumeRolePolicyDocument": _oidc_trust_policy(),
                "Policies": [
                    {
                        "PolicyName": "ManageFoundationAndMaintenanceStacks",
                        "PolicyDocument": {
                            "Version": "2012-10-17",
                            "Statement": [
                                {
                                    "Sid": "CloudFormationStackOps",
                                    "Effect": "Allow",
                                    "Action": [
                                        "cloudformation:CreateChangeSet",
                                        "cloudformation:DescribeChangeSet",
                                        "cloudformation:ExecuteChangeSet",
                                        "cloudformation:DeleteChangeSet",
                                        "cloudformation:DescribeStacks",
                                        "cloudformation:DescribeStackEvents",
                                        "cloudformation:GetTemplate",
                                        "cloudformation:DetectStackDrift",
                                        "cloudformation:DescribeStackDriftDetectionStatus",
                                        "cloudformation:DescribeStackResourceDrifts",
                                    ],
                                    "Resource": [
                                        _sub(
                                            "arn:${AWS::Partition}:cloudformation:${AWS::Region}:${AWS::AccountId}:stack/ff-foundation/*"
                                        ),
                                        _sub(
                                            "arn:${AWS::Partition}:cloudformation:${AWS::Region}:${AWS::AccountId}:stack/ff-maintenance/*"
                                        ),
                                    ],
                                },
                                {
                                    "Sid": "PassFoundationServiceRole",
                                    "Effect": "Allow",
                                    "Action": "iam:PassRole",
                                    "Resource": _getatt("FoundationServiceRole", "Arn"),
                                    "Condition": {
                                        "StringEquals": {
                                            "iam:PassedToService": "cloudformation.amazonaws.com"
                                        }
                                    },
                                },
                            ],
                        },
                    }
                ],
                "Tags": TAGS,
            },
        },
        "GitHubImagePublisherRole": {
            "Type": "AWS::IAM::Role",
            "Properties": {
                "RoleName": "ff-github-image-publisher",
                "AssumeRolePolicyDocument": _oidc_trust_policy(),
                "Policies": [
                    {
                        "PolicyName": "EcrPublishAndBatchRegister",
                        "PolicyDocument": {
                            "Version": "2012-10-17",
                            "Statement": [
                                {
                                    "Sid": "EcrAuthToken",
                                    "Effect": "Allow",
                                    "Action": ["ecr:GetAuthorizationToken"],
                                    "Resource": "*",
                                },
                                {
                                    "Sid": "EcrPublishAndPromote",
                                    "Effect": "Allow",
                                    "Action": [
                                        "ecr:BatchCheckLayerAvailability",
                                        "ecr:BatchGetImage",
                                        "ecr:CompleteLayerUpload",
                                        "ecr:DescribeImages",
                                        "ecr:DescribeRepositories",
                                        "ecr:GetDownloadUrlForLayer",
                                        "ecr:InitiateLayerUpload",
                                        "ecr:PutImage",
                                        "ecr:UploadLayerPart",
                                        "ecr:DescribePullThroughCacheRules",
                                    ],
                                    "Resource": [
                                        _sub(
                                            f"arn:${{AWS::Partition}}:ecr:${{AWS::Region}}:${{AWS::AccountId}}:repository/{repo}"
                                        )
                                        for repo in REPOSITORIES
                                    ],
                                },
                                {
                                    "Sid": "DenyPinnedImageDeletion",
                                    "Effect": "Deny",
                                    "Action": ["ecr:BatchDeleteImage", "ecr:DeleteRepository"],
                                    "Resource": _sub(
                                        f"arn:${{AWS::Partition}}:ecr:${{AWS::Region}}:${{AWS::AccountId}}:repository/{PINNED_REPOSITORY}"
                                    ),
                                },
                                {
                                    "Sid": "RegisterTrainingJobDefinitions",
                                    "Effect": "Allow",
                                    "Action": [
                                        "batch:DescribeJobDefinitions",
                                        "batch:RegisterJobDefinition",
                                    ],
                                    "Resource": "*",
                                },
                                {
                                    "Sid": "ArtifactBucketRevisionMarkers",
                                    "Effect": "Allow",
                                    "Action": ["s3:ListBucket"],
                                    "Resource": _sub(
                                        "arn:${AWS::Partition}:s3:::${ArtifactBucket}"
                                    ),
                                },
                                {
                                    "Sid": "ArtifactBucketRevisionObjects",
                                    "Effect": "Allow",
                                    "Action": ["s3:GetObject", "s3:PutObject"],
                                    "Resource": [
                                        _sub(
                                            "arn:${AWS::Partition}:s3:::${ArtifactBucket}/job-def-revisions/*"
                                        ),
                                        _sub(
                                            "arn:${AWS::Partition}:s3:::${ArtifactBucket}/maintenance/images/*"
                                        ),
                                        _sub(
                                            "arn:${AWS::Partition}:s3:::${ArtifactBucket}/runtime-bundles/*"
                                        ),
                                    ],
                                },
                            ],
                        },
                    }
                ],
                "Tags": TAGS,
            },
        },
        "GitHubServingDeployRole": {
            "Type": "AWS::IAM::Role",
            "Properties": {
                "RoleName": "ff-github-serving-deploy",
                "AssumeRolePolicyDocument": _oidc_trust_policy(),
                "Policies": [
                    {
                        "PolicyName": "EcsServingRollout",
                        "PolicyDocument": {
                            "Version": "2012-10-17",
                            "Statement": [
                                {
                                    "Sid": "EcrAuthAndServingPush",
                                    "Effect": "Allow",
                                    "Action": ["ecr:GetAuthorizationToken"],
                                    "Resource": "*",
                                },
                                {
                                    "Sid": "ServingEcrRepo",
                                    "Effect": "Allow",
                                    "Action": [
                                        "ecr:BatchCheckLayerAvailability",
                                        "ecr:BatchGetImage",
                                        "ecr:CompleteLayerUpload",
                                        "ecr:DescribeImages",
                                        "ecr:DescribeRepositories",
                                        "ecr:GetDownloadUrlForLayer",
                                        "ecr:InitiateLayerUpload",
                                        "ecr:PutImage",
                                        "ecr:UploadLayerPart",
                                    ],
                                    "Resource": _sub(
                                        "arn:${AWS::Partition}:ecr:${AWS::Region}:${AWS::AccountId}:repository/fantasy-predictor"
                                    ),
                                },
                                {
                                    "Sid": "EcsAndAlbRollout",
                                    "Effect": "Allow",
                                    "Action": [
                                        "ecs:DescribeServices",
                                        "ecs:DescribeTaskDefinition",
                                        "ecs:DescribeTasks",
                                        "ecs:ListTasks",
                                        "ecs:RegisterTaskDefinition",
                                        "ecs:UpdateService",
                                        "elasticloadbalancing:DescribeTargetGroups",
                                        "elasticloadbalancing:DescribeTargetHealth",
                                        "elasticloadbalancing:ModifyTargetGroup",
                                    ],
                                    "Resource": "*",
                                },
                                {
                                    "Sid": "PassServingTaskRoles",
                                    "Effect": "Allow",
                                    "Action": "iam:PassRole",
                                    "Resource": [
                                        _sub(
                                            "arn:${AWS::Partition}:iam::${AWS::AccountId}:role/ecsTaskExecutionRole"
                                        ),
                                        _sub(
                                            "arn:${AWS::Partition}:iam::${AWS::AccountId}:role/fantasyTaskRole"
                                        ),
                                    ],
                                    "Condition": {
                                        "StringEquals": {
                                            "iam:PassedToService": "ecs-tasks.amazonaws.com"
                                        }
                                    },
                                },
                                {
                                    "Sid": "ServingSnapshotRead",
                                    "Effect": "Allow",
                                    "Action": ["s3:GetObject", "s3:ListBucket"],
                                    "Resource": [
                                        _sub("arn:${AWS::Partition}:s3:::${ArtifactBucket}"),
                                        _sub(
                                            "arn:${AWS::Partition}:s3:::${ArtifactBucket}/models/*"
                                        ),
                                    ],
                                },
                            ],
                        },
                    }
                ],
                "Tags": TAGS,
            },
        },
        "GitHubBatchOperatorRole": {
            "Type": "AWS::IAM::Role",
            "Properties": {
                "RoleName": "ff-github-batch-operator",
                "AssumeRolePolicyDocument": _oidc_trust_policy(),
                "Policies": [
                    {
                        "PolicyName": "BatchTrainingAndExperimentOps",
                        "PolicyDocument": {
                            "Version": "2012-10-17",
                            "Statement": [
                                {
                                    "Sid": "BatchSubmitAndInspect",
                                    "Effect": "Allow",
                                    "Action": [
                                        "batch:DescribeComputeEnvironments",
                                        "batch:DescribeJobDefinitions",
                                        "batch:DescribeJobQueues",
                                        "batch:DescribeJobs",
                                        "batch:ListJobs",
                                        "batch:SubmitJob",
                                        "batch:TerminateJob",
                                        "logs:GetLogEvents",
                                        "ssm:SendCommand",
                                        "ssm:GetCommandInvocation",
                                    ],
                                    "Resource": "*",
                                },
                                {
                                    "Sid": "ArtifactBucketBatchReadWrite",
                                    "Effect": "Allow",
                                    "Action": ["s3:GetObject", "s3:PutObject", "s3:ListBucket"],
                                    "Resource": [
                                        _sub("arn:${AWS::Partition}:s3:::${ArtifactBucket}"),
                                        _sub("arn:${AWS::Partition}:s3:::${ArtifactBucket}/*"),
                                    ],
                                },
                            ],
                        },
                    }
                ],
                "Tags": TAGS,
            },
        },
        "GitHubDataMaintenanceRole": {
            "Type": "AWS::IAM::Role",
            "Properties": {
                "RoleName": "ff-github-data-maintenance",
                "AssumeRolePolicyDocument": _oidc_trust_policy(),
                "Policies": [
                    {
                        "PolicyName": "DataRefreshAndMaintenance",
                        "PolicyDocument": {
                            "Version": "2012-10-17",
                            "Statement": [
                                {
                                    "Sid": "DataReleaseArtifacts",
                                    "Effect": "Allow",
                                    "Action": ["s3:GetObject", "s3:PutObject", "s3:ListBucket"],
                                    "Resource": [
                                        _sub("arn:${AWS::Partition}:s3:::${ArtifactBucket}"),
                                        _sub("arn:${AWS::Partition}:s3:::${ArtifactBucket}/*"),
                                    ],
                                },
                                {
                                    "Sid": "StepFunctionsDispatch",
                                    "Effect": "Allow",
                                    "Action": [
                                        "states:StartExecution",
                                        "states:DescribeExecution",
                                    ],
                                    "Resource": _sub(
                                        "arn:${AWS::Partition}:states:${AWS::Region}:${AWS::AccountId}:stateMachine:ff-*"
                                    ),
                                },
                            ],
                        },
                    }
                ],
                "Tags": TAGS,
            },
        },
        "WatchedDeadlineRole": {
            "Type": "AWS::IAM::Role",
            "Properties": {
                "RoleName": "ff-watched-deadline",
                "AssumeRolePolicyDocument": {
                    "Version": "2012-10-17",
                    "Statement": [
                        {
                            "Effect": "Allow",
                            "Principal": {"Service": "scheduler.amazonaws.com"},
                            "Action": "sts:AssumeRole",
                            "Condition": {
                                "StringEquals": {"aws:SourceAccount": _ref("AWS::AccountId")}
                            },
                        }
                    ],
                },
                "Policies": [
                    {
                        "PolicyName": "TerminateTaggedBuildersOnly",
                        "PolicyDocument": {
                            "Version": "2012-10-17",
                            "Statement": [
                                {
                                    "Sid": "TerminateProjectTaggedHosts",
                                    "Effect": "Allow",
                                    "Action": ["ec2:TerminateInstances"],
                                    "Resource": _sub(
                                        "arn:${AWS::Partition}:ec2:*:${AWS::AccountId}:instance/*"
                                    ),
                                    "Condition": {
                                        "StringEquals": {
                                            "aws:ResourceTag/Project": PROJECT_TAG_VALUE,
                                            "aws:ResourceTag/ff-purpose": [
                                                "warm-ami-build",
                                                "canary",
                                            ],
                                        }
                                    },
                                }
                            ],
                        },
                    }
                ],
                "Tags": TAGS,
            },
        },
    }
    return {
        "AWSTemplateFormatVersion": "2010-09-09",
        "Description": (
            "Fantasy Football ML access foundation: GitHub OIDC provider, least-privilege "
            "CI/CD roles locked to main, and EventBridge hard-deadline host terminator."
        ),
        "Parameters": {
            "GitHubOidcSub": {
                "Type": "String",
                "Default": github_oidc_sub(),
                "AllowedPattern": r"repo:[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+:ref:refs/heads/main",
            },
            "ArtifactBucket": {
                "Type": "String",
                "Default": artifact_bucket(),
                "AllowedPattern": r"[a-z0-9][a-z0-9.-]{1,61}[a-z0-9]",
            },
        },
        "Resources": resources,
        "Outputs": {
            "GitHubInfraDeployRoleArn": {"Value": _getatt("GitHubInfraDeployRole", "Arn")},
            "GitHubImagePublisherRoleArn": {"Value": _getatt("GitHubImagePublisherRole", "Arn")},
            "GitHubServingDeployRoleArn": {"Value": _getatt("GitHubServingDeployRole", "Arn")},
            "GitHubBatchOperatorRoleArn": {"Value": _getatt("GitHubBatchOperatorRole", "Arn")},
            "GitHubDataMaintenanceRoleArn": {"Value": _getatt("GitHubDataMaintenanceRole", "Arn")},
            "WatchedDeadlineRoleArn": {"Value": _getatt("WatchedDeadlineRole", "Arn")},
        },
    }


def build_foundation_template() -> dict[str, Any]:
    """Build the ``ff-foundation`` CloudFormation template (ECR, CloudTrail, Budgets, SNS)."""
    pinned_lifecycle = json.dumps(
        {
            "rules": [
                {
                    "rulePriority": 1,
                    "description": "Retain explicitly pinned immutable runtime tags",
                    "selection": {
                        "tagStatus": "tagged",
                        "tagPrefixList": ["pinned-"],
                        "countType": "imageCountMoreThan",
                        "countNumber": 20,
                    },
                    "action": {"type": "expire"},
                }
            ]
        }
    )
    rolling_lifecycle = json.dumps(
        {
            "rules": [
                {
                    "rulePriority": 1,
                    "description": "Expire old untagged layers after 14 days",
                    "selection": {
                        "tagStatus": "untagged",
                        "countType": "sinceImagePushed",
                        "countUnit": "days",
                        "countNumber": 14,
                    },
                    "action": {"type": "expire"},
                }
            ]
        }
    )
    resources: dict[str, Any] = {
        "TrainingRepository": {
            "Type": "AWS::ECR::Repository",
            "DeletionPolicy": "Retain",
            "UpdateReplacePolicy": "Retain",
            "Properties": {
                "RepositoryName": "ff-training",
                "ImageTagMutability": "MUTABLE",
                "LifecyclePolicy": {"LifecyclePolicyText": rolling_lifecycle},
                "Tags": TAGS,
            },
        },
        "CpuTrainingRepository": {
            "Type": "AWS::ECR::Repository",
            "DeletionPolicy": "Retain",
            "UpdateReplacePolicy": "Retain",
            "Properties": {
                "RepositoryName": "ff-training-cpu",
                "ImageTagMutability": "IMMUTABLE_WITH_EXCLUSION",
                "ImageTagMutabilityExclusionFilters": [
                    {
                        "ImageTagMutabilityExclusionFilterType": "WILDCARD",
                        "ImageTagMutabilityExclusionFilterValue": "latest",
                    }
                ],
                "LifecyclePolicy": {"LifecyclePolicyText": rolling_lifecycle},
                "Tags": TAGS,
            },
        },
        "PinnedTrainingRepository": {
            "Type": "AWS::ECR::Repository",
            "DeletionPolicy": "Retain",
            "UpdateReplacePolicy": "Retain",
            "Properties": {
                "RepositoryName": PINNED_REPOSITORY,
                "ImageTagMutability": "IMMUTABLE",
                "ImageScanningConfiguration": {"ScanOnPush": True},
                "LifecyclePolicy": {"LifecyclePolicyText": pinned_lifecycle},
                "Tags": TAGS,
            },
        },
        "ServingRepository": {
            "Type": "AWS::ECR::Repository",
            "DeletionPolicy": "Retain",
            "UpdateReplacePolicy": "Retain",
            "Properties": {
                "RepositoryName": "fantasy-predictor",
                "ImageTagMutability": "MUTABLE",
                "LifecyclePolicy": {"LifecyclePolicyText": rolling_lifecycle},
                "Tags": TAGS,
            },
        },
        "MaintenanceRepository": {
            "Type": "AWS::ECR::Repository",
            "DeletionPolicy": "Retain",
            "UpdateReplacePolicy": "Retain",
            "Properties": {
                "RepositoryName": "ff-maintenance",
                "ImageTagMutability": "IMMUTABLE",
                "LifecyclePolicy": {"LifecyclePolicyText": rolling_lifecycle},
                "Tags": TAGS,
            },
        },
        "DockerHubPullThroughCache": {
            "Type": "AWS::ECR::PullThroughCacheRule",
            "Properties": {
                "EcrRepositoryPrefix": PULL_THROUGH_PREFIX,
                "UpstreamRegistry": PULL_THROUGH_UPSTREAM_REGISTRY,
                "UpstreamRegistryUrl": PULL_THROUGH_UPSTREAM_URL,
                "CredentialArn": _ref("DockerHubCredentialArn"),
            },
        },
        "CloudTrailBucket": {
            "Type": "AWS::S3::Bucket",
            "DeletionPolicy": "Retain",
            "UpdateReplacePolicy": "Retain",
            "Properties": {
                "BucketName": _sub("ff-cloudtrail-${AWS::AccountId}-${AWS::Region}"),
                "VersioningConfiguration": {"Status": "Enabled"},
                "BucketEncryption": {
                    "ServerSideEncryptionConfiguration": [
                        {"ServerSideEncryptionByDefault": {"SSEAlgorithm": "AES256"}}
                    ]
                },
                "PublicAccessBlockConfiguration": {
                    "BlockPublicAcls": True,
                    "BlockPublicPolicy": True,
                    "IgnorePublicAcls": True,
                    "RestrictPublicBuckets": True,
                },
                "Tags": TAGS,
            },
        },
        "CloudTrailBucketPolicy": {
            "Type": "AWS::S3::BucketPolicy",
            "Properties": {
                "Bucket": _ref("CloudTrailBucket"),
                "PolicyDocument": {
                    "Version": "2012-10-17",
                    "Statement": [
                        {
                            "Sid": "CloudTrailAclCheck",
                            "Effect": "Allow",
                            "Principal": {"Service": "cloudtrail.amazonaws.com"},
                            "Action": "s3:GetBucketAcl",
                            "Resource": _getatt("CloudTrailBucket", "Arn"),
                            "Condition": {
                                "StringEquals": {"aws:SourceAccount": _ref("AWS::AccountId")}
                            },
                        },
                        {
                            "Sid": "CloudTrailWrite",
                            "Effect": "Allow",
                            "Principal": {"Service": "cloudtrail.amazonaws.com"},
                            "Action": "s3:PutObject",
                            "Resource": _sub("${CloudTrailBucket.Arn}/AWSLogs/${AWS::AccountId}/*"),
                            "Condition": {
                                "StringEquals": {
                                    "s3:x-amz-acl": "bucket-owner-full-control",
                                    "aws:SourceAccount": _ref("AWS::AccountId"),
                                }
                            },
                        },
                        {
                            "Sid": "DenyAuditDeletionByAssumedRoles",
                            "Effect": "Deny",
                            "Principal": "*",
                            "Action": ["s3:DeleteObject", "s3:DeleteObjectVersion"],
                            "Resource": _sub("${CloudTrailBucket.Arn}/*"),
                            "Condition": {
                                "ArnLike": {
                                    "aws:PrincipalArn": [
                                        _sub("arn:${AWS::Partition}:iam::${AWS::AccountId}:role/*"),
                                        _sub(
                                            "arn:${AWS::Partition}:sts::${AWS::AccountId}:assumed-role/*"
                                        ),
                                    ]
                                }
                            },
                        },
                    ],
                },
            },
        },
        "AuditTrail": {
            "Type": "AWS::CloudTrail::Trail",
            "DependsOn": "CloudTrailBucketPolicy",
            "Properties": {
                "TrailName": TRAIL_NAME,
                "S3BucketName": _ref("CloudTrailBucket"),
                "IsLogging": True,
                "IsMultiRegionTrail": True,
                "IncludeGlobalServiceEvents": True,
                "EnableLogFileValidation": True,
                "Tags": TAGS,
            },
        },
        "OperationsAlertTopic": {
            "Type": "AWS::SNS::Topic",
            "Properties": {
                "TopicName": "ff-operations",
                "Tags": TAGS,
            },
        },
        "OperationsAlertSubscription": {
            "Type": "AWS::SNS::Subscription",
            "Properties": {
                "TopicArn": _ref("OperationsAlertTopic"),
                "Protocol": "email",
                "Endpoint": _ref("AlertEmail"),
            },
        },
        "MonthlyCostBudget": {
            "Type": "AWS::Budgets::Budget",
            "Properties": {
                "Budget": {
                    "BudgetName": "ff-monthly-spend-cap",
                    "BudgetType": "COST",
                    "TimeUnit": "MONTHLY",
                    "BudgetLimit": {
                        "Amount": _ref("MonthlyBudgetUsd"),
                        "Unit": "USD",
                    },
                    "CostFilters": {
                        "TagKeyValue": [f"user:Project${PROJECT_TAG_VALUE}"],
                    },
                },
                "NotificationsWithSubscribers": [
                    {
                        "Notification": {
                            "NotificationType": "ACTUAL",
                            "ComparisonOperator": "GREATER_THAN",
                            "Threshold": 80,
                            "ThresholdType": "PERCENTAGE",
                        },
                        "Subscribers": [
                            {
                                "SubscriptionType": "EMAIL",
                                "Address": _ref("AlertEmail"),
                            }
                        ],
                    }
                ],
            },
        },
        "BatchJobLogGroup": {
            "Type": "AWS::Logs::LogGroup",
            "Properties": {
                "LogGroupName": "/aws/batch/ff-training",
                "RetentionInDays": 30,
                "Tags": TAGS,
            },
        },
    }
    return {
        "AWSTemplateFormatVersion": "2010-09-09",
        "Description": (
            "Fantasy Football ML core foundation: ECR repositories & pull-through cache, "
            "CloudTrail audit bucket, monthly cost budget, SNS alerts, and log retention."
        ),
        "Parameters": {
            "AlertEmail": {
                "Type": "String",
                "Default": alert_email(),
                "AllowedPattern": r"[^@\s]+@[^@\s]+\.[^@\s]+",
            },
            "DockerHubCredentialArn": {
                "Type": "String",
                "Default": dockerhub_credential_arn(),
                "AllowedPattern": r"arn:aws:secretsmanager:[a-z0-9-]+:[0-9]{12}:secret:ecr-pullthroughcache/[A-Za-z0-9/_+=.@-]+",
            },
            "MonthlyBudgetUsd": {
                "Type": "Number",
                "Default": 150,
                "MinValue": 10,
                "MaxValue": 5000,
            },
        },
        "Resources": resources,
        "Outputs": {
            "PinnedTrainingRepositoryUri": {
                "Value": _getatt("PinnedTrainingRepository", "RepositoryUri")
            },
            "CloudTrailBucketName": {"Value": _ref("CloudTrailBucket")},
            "OperationsAlertTopicArn": {"Value": _ref("OperationsAlertTopic")},
        },
    }


def render_all(out_dir: Path = DEFAULT_OUT_DIR) -> dict[str, str]:
    """Render all foundation templates to ``out_dir`` and return SHA-256 digests."""
    out_dir.mkdir(parents=True, exist_ok=True)
    builders = {
        "access.json": build_access_template,
        "foundation.json": build_foundation_template,
    }
    digests: dict[str, str] = {}
    for filename, builder in builders.items():
        first = json.dumps(builder(), sort_keys=True, indent=2) + "\n"
        second = json.dumps(builder(), sort_keys=True, indent=2) + "\n"
        if first != second:
            raise RuntimeError(f"non-deterministic template render for {filename}")
        target = out_dir / filename
        target.write_text(first, encoding="utf-8")
        digests[filename] = hashlib.sha256(first.encode("utf-8")).hexdigest()
    return digests


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument(
        "--check",
        action="store_true",
        help="Verify deterministic rendering and write templates for offline cfn-lint",
    )
    args = parser.parse_args(argv)
    digests = render_all(args.out_dir)
    if args.check:
        print(json.dumps({"status": "ok", "templates": digests}, sort_keys=True))
    else:
        for name, sha in sorted(digests.items()):
            print(f"{name}: {sha}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
