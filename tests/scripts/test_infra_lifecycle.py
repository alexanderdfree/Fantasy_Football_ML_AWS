"""Exercise infrastructure scripts against local AWS command stubs."""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
from pathlib import Path
from urllib.parse import urlparse

import pytest
import yaml

pytestmark = pytest.mark.unit
_ROOT = Path(__file__).resolve().parents[2]


def _stub_aws(tmp_path, source):
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir(exist_ok=True)
    aws = bin_dir / "aws"
    aws.write_text(f"#!{sys.executable}\n" + source)
    aws.chmod(0o755)
    sleep = bin_dir / "sleep"
    sleep.write_text("#!/bin/sh\nexit 0\n")
    sleep.chmod(0o755)
    return str(bin_dir) + os.pathsep + os.environ["PATH"]


@pytest.mark.parametrize(
    ("origin", "override", "expected"),
    [
        ("https://github.com/example/forecast.git", "", "example/forecast"),
        ("git@github.com:example/forecast.git", "", "example/forecast"),
        ("https://github.com/example/forecast", "team/fork", "team/fork"),
        ("https://github.com/example/forecast", "bad|value", None),
    ],
)
def test_bootstrap_sets_dashboard_repo_without_aws(tmp_path, origin, override, expected):
    source = (_ROOT / "infra/aws/bootstrap.sh").read_text()
    # Exercise the actual slug resolution and template substitution in isolation.
    slug = source[source.index("BENCHMARK_REPO_SLUG=") : source.index(': > "$OUT_FILE"')]
    render = source[source.index("TASK_DEF_JSON=") : source.index("TASK_DEF_FILE=")]
    subprocess.run(["git", "init", "-q", str(tmp_path)], check=True)
    subprocess.run(["git", "-C", str(tmp_path), "remote", "add", "origin", origin], check=True)
    result = subprocess.run(
        ["bash", "-euc", "log() { :; }\n" + slug + render + 'echo "$TASK_DEF_JSON"'],
        env={
            **os.environ,
            "REPO_ROOT": str(tmp_path),
            "SCRIPT_DIR": str(_ROOT / "infra/aws"),
            "BENCHMARK_REPO_SLUG": override,
            "GITHUB_REPOSITORY": "",
            "REGION": "us-east-1",
            "ACCOUNT_ID": "test",
            "ECR_URI": "test",
            "IMAGE_TAG": "bootstrap",
            "TASK_BUCKET_VALUE": "test",
        },
        capture_output=True,
        text=True,
    )
    if expected is None:
        assert result.returncode == 1 and not result.stdout
        return
    assert result.returncode == 0, result.stderr
    environment = json.loads(result.stdout)["containerDefinitions"][0]["environment"]
    assert [v["value"] for v in environment if v["name"] == "BENCHMARK_REPO_SLUG"] == [expected]


@pytest.mark.parametrize(
    "script",
    [
        "aws/bootstrap.sh",
        "aws/enable_bucket_versioning.sh",
        "batch/setup.sh",
        "ec2/launch-instance.sh",
    ],
)
@pytest.mark.parametrize("bucket", ["", "wild*card", "a|bad|value"])
def test_provisioning_rejects_missing_or_unsafe_bucket_before_aws(tmp_path, script, bucket):
    trace = tmp_path / "aws-called"
    path = _stub_aws(tmp_path, f"import pathlib\npathlib.Path({str(trace)!r}).touch()\nexit(1)\n")
    result = subprocess.run(
        ["bash", str(_ROOT / "infra" / script)],
        env={**os.environ, "PATH": path, "PYTHON": "aws", "S3_BUCKET": bucket},
        cwd=tmp_path,
        capture_output=True,
        text=True,
    )
    assert result.returncode != 0 and "S3_BUCKET" in result.stderr
    assert not trace.exists()


@pytest.mark.parametrize("entrypoint", ["setup", "image"])
def test_batch_checks_bucket_access_before_publication(tmp_path, entrypoint):
    trace = tmp_path / "aws-calls"
    path = _stub_aws(
        tmp_path,
        "import json, pathlib, sys\n"
        f"with pathlib.Path({str(trace)!r}).open('a') as f: print(json.dumps(sys.argv[1:]), file=f)\n"
        "sys.exit(1)\n",
    )
    if entrypoint == "setup":
        cmd = ["bash", str(_ROOT / "infra/batch/setup.sh")]
    else:
        doc = yaml.safe_load((_ROOT / ".github/workflows/batch-image.yml").read_text())
        steps = doc["jobs"]["build-and-push"]["steps"]
        preflight = next(s for s in steps if "head-bucket" in s.get("run", ""))
        credentials = next(s for s in steps if "configure-aws-credentials" in s.get("uses", ""))
        build = next(s for s in steps if s.get("id") == "build")
        assert steps.index(credentials) < steps.index(preflight) < steps.index(build)
        cmd = ["bash", "-e", "-c", preflight["run"]]
    result = subprocess.run(
        cmd,
        cwd=tmp_path,
        env={**os.environ, "PATH": path, "S3_BUCKET": "test-artifacts", "AWS_REGION": "us-east-1"},
        capture_output=True,
    )
    assert result.returncode != 0
    assert json.loads(trace.read_text()) == [
        "s3api",
        "head-bucket",
        "--bucket",
        "test-artifacts",
        "--region",
        "us-east-1",
    ]


def test_maintenance_requires_an_explicit_artifact_bucket():
    parameter = yaml.safe_load((_ROOT / "infra/maintenance/template.yaml").read_text())[
        "Parameters"
    ]["ArtifactBucket"]
    assert "Default" not in parameter
    assert re.fullmatch(parameter["AllowedPattern"], "my.test-artifacts")
    assert not re.fullmatch(parameter["AllowedPattern"], "wild*card")


@pytest.mark.parametrize(
    "policy",
    ["aws/task-role-policy.json", "batch/iam-job-policy.json", "ec2/iam-instance-policy.json"],
)
def test_provisioning_scopes_rendered_policy_to_configured_bucket(tmp_path, policy):
    path = _stub_aws(
        tmp_path,
        "import pathlib, sys\n"
        "assert sys.argv[1:3] == ['iam', 'put-role-policy']\n"
        "file = sys.argv[sys.argv.index('--policy-document') + 1]\n"
        "print(pathlib.Path(file.removeprefix('file://')).read_text())\n",
    )
    result = subprocess.run(
        [
            "bash",
            "-euc",
            'source ./artifact-bucket.sh; put_artifact_policy "$1" role policy',
            "_",
            policy,
        ],
        cwd=_ROOT / "infra",
        env={**os.environ, "PATH": path, "S3_BUCKET": "my.test-artifacts", "REGION": "us-west-2"},
        check=True,
        capture_output=True,
        text=True,
    )
    assert "__REGION__" not in result.stdout
    assert json.loads(result.stdout)["Statement"]
    buckets = re.findall(r'arn:aws:s3:::([^/"]+)', result.stdout)
    assert set(buckets) == {"my.test-artifacts"}


@pytest.mark.parametrize(
    ("existing", "proceed"),
    [
        ("current-bucket", True),
        ("current-bucket-other", False),
        ("unreadable", False),
        ("no-host", True),
    ],
)
def test_existing_trainer_cannot_switch_buckets_during_bootstrap(tmp_path, existing, proceed):
    trace = tmp_path / "calls"
    path = _stub_aws(
        tmp_path,
        """import json, os, sys
import jmespath
op = " ".join(sys.argv[1:3])
with open(os.environ["TRACE"], "a") as fh:
    print(op, file=fh)
bucket = os.environ["EXISTING"]
if op == "service-quotas get-service-quota":
    print(4)
elif op == "sts get-caller-identity":
    print("test-account")
elif op == "ec2 describe-vpcs":
    print("test-vpc")
elif op == "ec2 describe-instances":
    print("None" if bucket == "no-host" else "test-host")
elif op == "iam get-role-policy":
    if bucket == "unreadable":
        sys.exit(1)
    with open(os.environ["POLICY"]) as fh:
        policy = json.loads(fh.read().replace("__S3_BUCKET__", bucket))
    resources = jmespath.search(sys.argv[sys.argv.index("--query")+1], {"PolicyDocument":policy})
    print(chr(9).join(resources))
else:
    sys.exit(71)
""",
    )
    result = subprocess.run(
        ["bash", str(_ROOT / "infra/ec2/launch-instance.sh")],
        env={
            **os.environ,
            "PATH": path,
            "TRACE": str(trace),
            "EXISTING": existing,
            "S3_BUCKET": "current-bucket",
            "POLICY": str(_ROOT / "infra/ec2/iam-instance-policy.json"),
        },
        cwd=tmp_path,
        capture_output=True,
        text=True,
    )
    assert result.returncode == (71 if proceed else 1)
    assert trace.read_text().splitlines()[-1] == ("s3 cp" if proceed else "iam get-role-policy")


@pytest.mark.parametrize("initial_host", [False, True])
def test_ec2_bootstrap_never_launches_when_either_lookup_finds_a_trainer(tmp_path, initial_host):
    trace = tmp_path / "calls"
    path = _stub_aws(
        tmp_path,
        """import os, pathlib, sys
op = " ".join(sys.argv[1:3])
trace = pathlib.Path(os.environ["TRACE"])
with trace.open("a") as fh:
    print(op, file=fh)
if op == "ec2 describe-instances":
    after_upload = "s3 cp" in trace.read_text()
    if os.environ["INITIAL_HOST"] == "True":
        print("None" if after_upload else "existing-host")
    else:
        print("unverified-host" if after_upload else "None")
elif op == "iam get-role-policy":
    print("arn:aws:s3:::test-artifacts")
elif op == "ec2 run-instances":
    sys.exit(71)
else:
    print("4")
""",
    )
    result = subprocess.run(
        ["bash", str(_ROOT / "infra/ec2/launch-instance.sh")],
        env={
            **os.environ,
            "PATH": path,
            "TRACE": str(trace),
            "S3_BUCKET": "test-artifacts",
            "INITIAL_HOST": str(initial_host),
        },
        cwd=tmp_path,
        capture_output=True,
        text=True,
    )
    calls = trace.read_text().splitlines()
    assert "ec2 run-instances" not in calls
    if initial_host:
        assert result.returncode == 0
        assert "Instance already exists: existing-host" in result.stdout
        assert calls.count("ec2 describe-instances") == 1
    else:
        assert result.returncode == 1
        assert "A trainer appeared during setup" in result.stdout
        assert calls.count("ec2 describe-instances") == 2


def test_ec2_user_data_uses_the_configured_artifact_bucket():
    result = subprocess.run(
        ["bash", "-euc", "source ./artifact-bucket.sh; render_artifact_template ec2/user-data.sh"],
        cwd=_ROOT / "infra",
        env={**os.environ, "S3_BUCKET": "my.test-artifacts", "REGION": "us-west-2"},
        check=True,
        capture_output=True,
        text=True,
    )
    assert 'BUCKET="my.test-artifacts"' in result.stdout
    assert 'REGION="us-west-2"' in result.stdout


def test_bootstrap_requests_certificate_for_deployed_application_host(tmp_path):
    source = (_ROOT / "infra/aws/bootstrap.sh").read_text()
    declarations = "\n".join(
        line for line in source.splitlines() if re.match(r"^(DOMAIN|DOMAIN_WWW|DNS_ZONE)=", line)
    )
    request = re.search(r"CERT_ARN=\$\((aws acm request-certificate.*?)\)\n", source, re.S)[1]
    path = _stub_aws(
        tmp_path,
        "import json, os, pathlib, sys\n"
        "pathlib.Path(os.environ['TRACE']).write_text(json.dumps(sys.argv[1:]))\n"
        "print('arn:certificate')\n",
    )
    trace = tmp_path / "certificate-call.json"
    subprocess.run(
        ["bash", "-euc", declarations + "\n" + request],
        env={**os.environ, "PATH": path, "TRACE": str(trace), "REGION": "us-east-1"},
        check=True,
        capture_output=True,
        text=True,
    )
    args = json.loads(trace.read_text())
    domains = [args[args.index("--domain-name") + 1]]
    if "--subject-alternative-names" in args:
        domains.append(args[args.index("--subject-alternative-names") + 1])
    workflow = (_ROOT / ".github/workflows/deploy.yml").read_text()
    deployed_host = urlparse(
        re.search(r"SERVICE_URL:.*?(https://[^\s'\"}]+)", workflow)[1]
    ).hostname
    assert deployed_host in domains


def test_bootstrap_dns_instructions_preserve_the_portfolio_apex(tmp_path):
    source = (_ROOT / "infra/aws/bootstrap.sh").read_text()
    declarations = "\n".join(
        line for line in source.splitlines() if re.match(r"^(DOMAIN|DOMAIN_WWW|DNS_ZONE)=", line)
    )
    summary = source.split("# Summary\n", 1)[1]
    result = subprocess.run(
        ["bash", "-euc", declarations + "\n" + summary],
        env={**os.environ, "OUT_FILE": "unused", "ALB_DNS": "app.elb.amazonaws.com"},
        check=True,
        capture_output=True,
        text=True,
    )
    assert re.search(r"CNAME\s+fantasy\s+-> app.elb.amazonaws.com", result.stdout)
    assert "ALIAS  @" not in result.stdout
    assert "CNAME  www" not in result.stdout


def test_bootstrap_reconciles_existing_https_certificate(tmp_path):
    source = (_ROOT / "infra/aws/bootstrap.sh").read_text()
    https = "HTTPS_ARN=" + source.split("HTTPS_ARN=", 1)[1].split("\nHTTP_ARN=", 1)[0]
    path = _stub_aws(
        tmp_path,
        "import json, os, pathlib, sys\n"
        "args = sys.argv[1:]\n"
        "with pathlib.Path(os.environ['TRACE']).open('a') as f: f.write(json.dumps(args)+'\\n')\n"
        "print('arn:existing-listener' if args[1] == 'describe-listeners' else '{}')\n",
    )
    trace = tmp_path / "listener-calls.jsonl"
    subprocess.run(
        ["bash", "-euc", "log() { :; }; out() { :; };\n" + https],
        env={
            **os.environ,
            "PATH": path,
            "TRACE": str(trace),
            "REGION": "us-east-1",
            "ALB_ARN": "arn:alb",
            "DOMAIN": "fantasy.example.com",
            "CERT_ARN": "arn:app-certificate",
            "TG_ARN": "arn:target",
        },
        check=True,
        capture_output=True,
        text=True,
    )
    calls = [json.loads(line) for line in trace.read_text().splitlines()]
    assert any(
        call[:2] == ["elbv2", "modify-listener"] and "CertificateArn=arn:app-certificate" in call
        for call in calls
    )


def test_batch_teardown_removes_cpu_resources_and_preserves_serving_role(tmp_path):
    path = _stub_aws(
        tmp_path,
        """import json, os, pathlib, sys
args = sys.argv[1:]
with pathlib.Path(os.environ['TRACE']).open('a') as f:
    f.write(json.dumps(args) + '\\n')
state_path = pathlib.Path(os.environ['STATE'])
state = json.loads(state_path.read_text())
def value(flag):
    return args[args.index(flag) + 1] if flag in args else ''
operation = args[1]
if operation.startswith('delete-'):
    for flag in ('--job-queue', '--compute-environment'):
        if flag in args:
            state[value(flag)] = True
    state_path.write_text(json.dumps(state))
if operation == 'describe-job-definitions':
    print('1')
elif operation in ('describe-job-queues', 'describe-compute-environments'):
    name = value('--job-queues') or value('--compute-environments')
    print('None' if state.get(name) else 'VALID' if value('--query').endswith('.status') else name)
elif operation == 'describe-vpcs':
    print('vpc-test')
elif operation == 'describe-security-groups':
    print('sg-test')
elif operation == 'list-attached-role-policies':
    print('arn:aws:iam::aws:policy/service-role/AmazonECSTaskExecutionRolePolicy')
elif operation == 'list-role-policies':
    print('inline-workload')
""",
    )
    trace, state = tmp_path / "trace", tmp_path / "state"
    state.write_text("{}")
    result = subprocess.run(
        ["bash", str(_ROOT / "infra/batch/teardown.sh")],
        env={**os.environ, "PATH": path, "TRACE": str(trace), "STATE": str(state)},
        cwd=tmp_path,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert result.returncode == 0, result.stderr
    calls = [json.loads(line) for line in trace.read_text().splitlines()]
    expected = [
        ("deregister-job-definition", "--job-definition", "ff-training-cpu-job:1"),
        ("delete-job-queue", "--job-queue", "ff-cpu-training-queue"),
        ("delete-compute-environment", "--compute-environment", "ff-cpu-spot"),
    ]
    for operation, flag, resource in expected:
        assert any(
            call[1] == operation and flag in call and call[call.index(flag) + 1] == resource
            for call in calls
        )
    serving_role = json.loads((_ROOT / "infra/aws/task-definition.json").read_text())[
        "executionRoleArn"
    ].split("/")[-1]
    assert not any(serving_role in call for call in calls if call[0] == "iam")


@pytest.mark.parametrize("cpu_enabled", ["true", "false"])
def test_image_build_registers_both_families_and_pins_each_revision(tmp_path, cpu_enabled):
    from src.batch.job_definition import seed_definition

    workflow = yaml.safe_load((_ROOT / ".github/workflows/batch-image.yml").read_text())
    step = next(
        step
        for step in workflow["jobs"]["register"]["steps"]
        if step.get("name") == "Register new job definition revision"
    )
    current = seed_definition("gpu", "role", "exec", "log", "region")
    current["revision"] = 2
    current["containerProperties"]["environment"] = [
        {"name": "OMP_NUM_THREADS", "value": "12"},
        {"name": "CUSTOM", "value": "keep"},
    ]
    (tmp_path / "current.json").write_text(json.dumps(current))
    path = _stub_aws(
        tmp_path,
        """import json, sys
from pathlib import Path
args = sys.argv[1:]
if args[:2] == ["sts", "get-caller-identity"]:
    print("123")
elif args[:2] == ["batch", "describe-job-definitions"]:
    current = json.loads(Path("current.json").read_text())
    current["jobDefinitionName"] = args[args.index("--job-definition-name") + 1]
    print(json.dumps({"jobDefinitions": [current]}))
elif args[:2] == ["batch", "register-job-definition"]:
    d = json.loads(Path(args[args.index("--cli-input-json") + 1].removeprefix("file://")).read_text())
    Path(d["jobDefinitionName"] + ".json").write_text(json.dumps(d))
    print(3 if d["jobDefinitionName"] == "gpu" else 8)
else:
    assert args[:3] == ["s3", "cp", "-"]
    with open("pins", "a") as stream:
        print(args[3], sys.stdin.read(), file=stream)
""",
    )
    (tmp_path / "src").symlink_to(_ROOT / "src", target_is_directory=True)
    sha = "a" * 40
    subprocess.run(
        ["bash", "-e", "-c", step["run"]],
        cwd=tmp_path,
        env=dict(
            {**os.environ, **workflow["env"]},
            PATH=path,
            AWS_REGION="us-east-1",
            JOB_DEFINITION="gpu",
            JOB_DEFINITION_CPU="cpu",
            CPU_ENABLED=cpu_enabled,
            GITHUB_SHA=sha,
            S3_BUCKET="fixture-bucket",
        ),
        check=True,
    )
    assert (tmp_path / "pins").read_text().splitlines() == [
        f"s3://fixture-bucket/job-def-revisions/{sha}.txt 3",
        f"s3://fixture-bucket/job-def-revisions/cpu/{sha}.txt 8",
    ]
    for family in ("cpu", "gpu"):
        result = json.loads((tmp_path / f"{family}.json").read_text())
        assert "revision" not in result
        container = result["containerProperties"]
        cpu_image = family == "cpu" and cpu_enabled == "true"
        repository = "ff-training-cpu" if cpu_image else "ff-training"
        assert container["image"] == f"123.dkr.ecr.us-east-1.amazonaws.com/{repository}:{sha}"
        env = {v["name"]: v["value"] for v in container["environment"]}
        assert env["CUSTOM"] == "keep" and env["OMP_NUM_THREADS"] == "1"
        if family == "cpu":
            assert "resourceRequirements" not in container
            assert env["FF_DEVICE"] == "cpu" and container["memory"] == 7500
        else:
            assert container["resourceRequirements"] == [{"type": "GPU", "value": "1"}]
