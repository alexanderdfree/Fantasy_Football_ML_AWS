"""CI image metadata preserves provenance and branch publication boundaries."""

import json
import os
import shutil
import subprocess
from pathlib import Path

import pytest
import yaml

pytestmark = pytest.mark.unit
ROOT = Path(__file__).resolve().parents[2]


def _steps(workflow, job):
    document = yaml.safe_load((ROOT / ".github/workflows" / workflow).read_text())
    return document["jobs"][job]["steps"]


def test_pr_smoke_builds_both_devices_for_all_training_manifests():
    jobs = yaml.safe_load((ROOT / ".github/workflows/tests.yml").read_text())["jobs"]
    smoke = jobs["training-image"]
    assert set(smoke["strategy"]["matrix"]["device"]) == {"cpu", "gpu"}
    build = smoke["steps"][-1]
    assert build["env"]["TRAIN_DEVICE"] == "${{ matrix.device }}"
    assert '--build-arg TRAIN_DEVICE="$TRAIN_DEVICE"' in build["run"]
    assert "--push" not in build["run"]
    assert "training-image" in jobs["tests-pass"]["needs"]
    detect = next(step["run"] for step in jobs["detect"]["steps"] if step.get("id") == "scope")
    pattern = next(line.split("'")[1] for line in detect.splitlines() if "Dockerfile" in line)
    inputs = [
        "src/batch/Dockerfile.train",
        "src/batch/Dockerfile.train.dockerignore",
        "requirements.txt",
        ".github/workflows/refresh-splits.yml",
        *(p.relative_to(ROOT).as_posix() for p in (ROOT / "src/batch").glob("requirements*.txt")),
    ]
    selected = subprocess.check_output(
        ["grep", "-E", pattern], input="\n".join(inputs + ["README.md"]), text=True
    )
    assert selected.splitlines() == inputs


@pytest.fixture(scope="module")
def training_checkout(tmp_path_factory):
    repo = tmp_path_factory.mktemp("image-source")
    (repo / "infra/batch").mkdir(parents=True)
    shutil.copy2(ROOT / "infra/batch/training-ecr.sh", repo / "infra/batch")

    def git(*args):
        return subprocess.check_output(["git", *args], cwd=repo, text=True).strip()

    git("init", "-q", "--initial-branch=main")
    git("remote", "add", "origin", str(repo))
    git(
        "-c",
        "user.name=Test",
        "-c",
        "user.email=test@example.com",
        "commit",
        "--allow-empty",
        "-qm",
        "source",
    )
    return repo, git("rev-parse", "HEAD")


@pytest.mark.parametrize("ref", ["refs/heads/main", "refs/heads/codex/test-build"])
@pytest.mark.parametrize(
    "device,cpu_enabled,pull_through,cache_hit",
    [
        ("gpu", "false", pull_through, cache_hit)
        for pull_through in [True, False]
        for cache_hit in ["true", "false", ""]
    ]
    + [
        ("gpu", "true", True, "true"),
        ("cpu", "true", False, "true"),
        ("cpu", "true", True, "false"),
        ("cpu", "false", True, ""),
    ],
)
def test_training_build_pins_checkout_and_keeps_branch_off_latest(
    tmp_path, training_checkout, ref, pull_through, cache_hit, device, cpu_enabled
):
    steps = _steps("batch-image.yml", "build-and-push")
    build = next(step for step in steps if step.get("id") == "build")
    repo, sha = training_checkout
    bin_path = tmp_path / "bin"
    bin_path.mkdir()
    (bin_path / "aws").write_text("#!/bin/sh\necho 1\n" if pull_through else "#!/bin/sh\nexit 1\n")
    (bin_path / "docker").write_text('#!/bin/sh\nprintf "%s\\n" "$@" > "$BUILD_ARGS"\n')
    for path in bin_path.iterdir():
        path.chmod(0o755)
    captured = tmp_path / "build-args.txt"
    env = dict(
        os.environ,
        PATH=f"{bin_path}:{os.environ['PATH']}",
        ECR_REGISTRY="registry.example",
        ECR_REPOSITORY="training",
        ECR_REPOSITORY_CPU="training-cpu",
        TRAIN_DEVICE=device,
        CPU_ENABLED=cpu_enabled,
        TRAIN_GIT_SHA="not-the-checkout",
        GITHUB_REF=ref,
        GITHUB_SHA=sha,
        BUILD_ARGS=str(captured),
        AWS_REGION="us-east-1",
        CACHE_HIT=cache_hit,
    )
    result = subprocess.run(
        ["bash", "-e", "-o", "pipefail", "-c", build["run"]],
        cwd=repo,
        env=env,
        text=True,
        capture_output=True,
    )
    assert result.returncode == 0, result.stderr
    args = captured.read_text().splitlines()
    assert args[:2] == ["buildx", "build"]
    assert f"TRAIN_GIT_SHA={sha}" in args
    assert f"TRAIN_DEVICE={device}" in args
    assert "not-the-checkout" not in str(args)
    assert ("--build-arg=PULL_THROUGH_PREFIX=registry.example/dockerhub/" in args) is pull_through
    tags = [args[i + 1] for i, value in enumerate(args) if value == "--tag"]
    repo = "training-cpu" if device == "cpu" else "training"
    expected = [f"registry.example/{repo}:{sha}"]
    assert tags == expected
    assert args.count("--cache-from") == 1
    assert args[args.index("--cache-from") + 1] == "type=local,src=/tmp/.buildx-cache"
    assert args.count("--cache-to") == (0 if cache_hit == "true" else 1)
    if cache_hit != "true":
        assert (
            args[args.index("--cache-to") + 1] == "type=local,dest=/tmp/.buildx-cache-new,mode=max"
        )


def test_image_archives_have_separate_keys_and_no_cross_image_restore():
    prefixes = set()
    for workflow, job, image in [
        ("batch-image.yml", "build-and-push", "training-${{ matrix.device }}"),
        ("deploy.yml", "deploy", "serving"),
    ]:
        steps = _steps(workflow, job)
        caches = [step for step in steps if step.get("uses", "").startswith("actions/cache")]
        assert len(caches) == 1
        prefix = "buildx-" + image + "-${{ runner.os }}-${{ runner.arch }}-"
        assert caches[0]["with"]["key"].startswith(prefix)
        assert caches[0]["with"]["restore-keys"].strip() == prefix
        assert caches[0]["id"] == "buildx-cache"
        prefixes.add(prefix)
        build = next(step for step in steps if "docker buildx build" in step.get("run", ""))
        assert build["run"].count("--cache-from") == build["run"].count("--cache-to") == 1
        assert "type=gha" not in build["run"]
        assert build["env"]["CACHE_HIT"] == "${{ steps.buildx-cache.outputs.cache-hit }}"
        move = next(step for step in steps if step.get("name") == "Move BuildKit cache")
        assert "steps.buildx-cache.outputs.cache-hit != 'true'" in move["if"]
        if workflow == "batch-image.yml":
            for step in (build, move, caches[0]):
                assert "steps.preflight.outputs.reused != 'true'" in step["if"]
    assert len(prefixes) == 2


@pytest.fixture
def ecr_env(tmp_path, training_checkout):
    _, sha = training_checkout
    aws = tmp_path / "aws"
    aws.write_text(
        """#!/bin/sh
set -eu
echo "$*" >> "$TRACE"
case "$2" in
  describe-repositories)
    if [ -n "${ERR:-}" ]; then echo "$ERR" >&2; exit 1; fi
    echo "$POLICY" ;;
  create-repository) ;;
  describe-images)
    case "$*" in
      *imageTag=latest*)
        if [ "$4" = training-cpu ]; then tags=$LATEST_CPU; else tags=$LATEST; fi
        case "$tags" in
          *Exception) echo "$tags" >&2; exit 1 ;;
          *) echo "$tags" ;;
        esac ;;
      *) echo "$DIGEST" ;;
    esac ;;
  batch-get-image) echo '{"schemaVersion":2}' ;;
  put-image) ;;
  *) exit 1 ;;
esac
"""
    )
    docker = tmp_path / "docker"
    docker.write_text('#!/bin/sh\necho "$*" >> "$TRACE"\nexit "${SMOKE_RESULT:-0}"\n')
    for path in (aws, docker):
        path.chmod(0o755)
    return {
        **os.environ,
        "PATH": f"{tmp_path}{os.pathsep}{os.environ['PATH']}",
        "AWS_REGION": "us-east-1",
        "GITHUB_SHA": sha,
        "GITHUB_OUTPUT": str(tmp_path / "outputs"),
        "ECR_REGISTRY": "registry.example",
        "ECR_REPOSITORY": "training",
        "ECR_REPOSITORY_CPU": "training-cpu",
        "TRAIN_DEVICE": "cpu",
        "DIGEST": "sha256:" + "a" * 64,
        "LATEST": "ImageNotFoundException",
        "LATEST_CPU": "ImageNotFoundException",
        "TRACE": str(tmp_path / "calls"),
        "POLICY": json.dumps(
            {
                "repositories": [
                    {
                        "imageTagMutability": "IMMUTABLE_WITH_EXCLUSION",
                        "imageTagMutabilityExclusionFilters": [
                            {"filterType": "WILDCARD", "filter": "latest"}
                        ],
                    }
                ]
            }
        ),
    }


@pytest.mark.parametrize("invalid", ["MUTABLE", "latest*", "denied", "smoke", None])
def test_preflight_checks_cpu_policy_and_smokes_original_digest(
    training_checkout, ecr_env, invalid
):
    repo, sha = training_checkout
    if invalid == "MUTABLE":
        ecr_env["POLICY"] = ecr_env["POLICY"].replace("IMMUTABLE_WITH_EXCLUSION", invalid)
    elif invalid == "latest*":
        ecr_env["POLICY"] = ecr_env["POLICY"].replace("latest", invalid)
    elif invalid == "denied":
        ecr_env["ERR"] = "AccessDeniedException"
    elif invalid == "smoke":
        ecr_env["SMOKE_RESULT"] = "1"
    steps = _steps("batch-image.yml", "build-and-push")
    preflight = next(step for step in steps if step.get("id") == "preflight")
    result = subprocess.run(
        ["bash", "-c", preflight["run"]], cwd=repo, env=ecr_env, capture_output=True
    )
    trace = Path(ecr_env["TRACE"]).read_text()
    assert "create-repository" not in trace and "push" not in trace
    output = Path(ecr_env["GITHUB_OUTPUT"])
    if invalid:
        assert result.returncode != 0 and not output.exists()
    else:
        assert result.returncode == 0 and output.read_text() == "reused=true\n"
        assert f"imageTag={sha}" in trace and "registry.example/training-cpu@sha256:" in trace


def test_setup_only_creates_immutable_cpu_repo_on_confirmed_absence(training_checkout, ecr_env):
    repo, _ = training_checkout
    command = """
set -euo pipefail
source infra/batch/training-ecr.sh
check_training_cpu_repository "$AWS_REGION" "$ECR_REPOSITORY_CPU" provision
"""
    for error in ("AccessDeniedException", "RepositoryNotFoundException"):
        result = subprocess.run(
            ["bash", "-c", command], cwd=repo, env={**ecr_env, "ERR": error}, capture_output=True
        )
        trace = Path(ecr_env["TRACE"]).read_text()
        if error == "AccessDeniedException":
            assert result.returncode and "create-repository" not in trace
        else:
            assert result.returncode == 0
            assert "--image-tag-mutability IMMUTABLE_WITH_EXCLUSION" in trace
            assert (
                "--image-tag-mutability-exclusion-filters filterType=WILDCARD,filter=latest"
                in trace
            )


@pytest.mark.parametrize("cpu_enabled", ["true", "false"])
@pytest.mark.parametrize("already_promoted", [True, False])
def test_latest_promoted_once_after_complete_main_matrix(
    training_checkout, ecr_env, cpu_enabled, already_promoted
):
    repo, sha = training_checkout
    steps = _steps("batch-image.yml", "promote")
    promote = next(step for step in steps if "promote_training_image" in step.get("run", ""))
    assert steps[-1] == promote and "if" not in promote
    assert promote["env"]["CPU_ENABLED"] == "${{ needs.check-docs-only.outputs.cpu_enabled }}"
    if already_promoted:
        ecr_env["LATEST"] = ecr_env["LATEST_CPU"] = json.dumps(["latest", sha])
    subprocess.run(
        ["bash", "-c", promote["run"]],
        cwd=repo,
        env={**ecr_env, "CPU_ENABLED": cpu_enabled},
        capture_output=True,
        check=True,
    )
    calls = Path(ecr_env["TRACE"]).read_text().splitlines()
    writes = [call for call in calls if "put-image" in call]
    expected = ["training-cpu", "training"] if cpu_enabled == "true" else ["training"]
    assert [call.split()[3] for call in writes] == ([] if already_promoted else expected)
    for call in writes:
        assert "--image-tag latest" in call and ecr_env["DIGEST"] in call


@pytest.fixture(scope="module")
def promotion_history(tmp_path_factory, training_checkout):
    """Main has a newer commit, which may or may not have published an image."""
    repo, base = training_checkout
    upstream = tmp_path_factory.mktemp("promotion-history")
    subprocess.run(["git", "clone", "-q", str(repo), upstream], check=True)
    shutil.copytree(repo / "infra", upstream / "infra")
    subprocess.run(["git", "remote", "set-url", "origin", str(upstream)], cwd=upstream, check=True)
    revisions = [base]
    for changed in ["src/batch/train.py", "src/config.py", "notes.md"]:
        source = upstream / changed
        source.parent.mkdir(parents=True, exist_ok=True)
        source.touch()
        subprocess.run(["git", "add", changed], cwd=upstream, check=True)
        subprocess.run(
            [
                "git",
                "-c",
                "user.name=test",
                "-c",
                "user.email=test@example.com",
                "commit",
                "-qm",
                changed,
            ],
            cwd=upstream,
            check=True,
        )
        revisions.append(
            subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=upstream, text=True).strip()
        )
    return upstream, revisions


@pytest.mark.parametrize(
    "cpu_enabled,gpu_latest,cpu_latest,expected",
    [
        # A newer source commit without a successful promotion cannot block this one.
        ("true", 0, 0, ["training-cpu", "training"]),
        # A docs-path manual build can have a real newer alias.
        ("true", 3, 0, []),
        ("true", 0, 3, []),
        ("true", 2, 1, []),
        # Retry a partially applied promotion without rewriting the successful alias.
        ("true", 0, 1, ["training"]),
        ("true", 1, 0, ["training-cpu"]),
        # GPU-only deployments have no dependency on access to a CPU repository.
        ("false", 3, None, []),
        ("false", 0, None, ["training"]),
    ],
)
def test_promotion_compares_published_sources_before_either_write(
    promotion_history, ecr_env, cpu_enabled, gpu_latest, cpu_latest, expected
):
    repo, sources = promotion_history
    ecr_env["GITHUB_SHA"] = sources[1]
    ecr_env["LATEST"] = json.dumps([sources[gpu_latest], "latest", "debug"])
    ecr_env["LATEST_CPU"] = (
        json.dumps(["latest", sources[cpu_latest]])
        if cpu_latest is not None
        else "AccessDeniedException"
    )
    subprocess.run(
        ["bash", "-c", _steps("batch-image.yml", "promote")[-1]["run"]],
        cwd=repo,
        env={**ecr_env, "CPU_ENABLED": cpu_enabled},
        capture_output=True,
        check=True,
    )
    calls = Path(ecr_env["TRACE"]).read_text().splitlines()
    assert [call.split()[3] for call in calls if "put-image" in call] == expected


@pytest.mark.parametrize(
    "invalid",
    [
        "AccessDeniedException",
        "[]",
        '["latest"]',
        json.dumps(["latest", "e" * 40]),
        json.dumps(["latest", "e" * 40, "d" * 40]),
    ],
)
def test_unresolvable_gpu_latest_blocks_both_aliases(promotion_history, ecr_env, invalid):
    repo, sources = promotion_history
    result = subprocess.run(
        ["bash", "-c", _steps("batch-image.yml", "promote")[-1]["run"]],
        cwd=repo,
        env={**ecr_env, "CPU_ENABLED": "true", "GITHUB_SHA": sources[1], "LATEST": invalid},
        capture_output=True,
    )
    assert result.returncode != 0
    assert "put-image" not in Path(ecr_env["TRACE"]).read_text()


def test_job_definitions_use_completed_role_builds():
    workflow = yaml.safe_load((ROOT / ".github/workflows/batch-image.yml").read_text())
    jobs = workflow["jobs"]
    matrix = jobs["build-and-push"]["strategy"]["matrix"]["device"]
    assert "inputs.build_cpu_image" in matrix and "outputs.cpu_enabled" in matrix
    assert "vars.BATCH_CPU_IMAGE_ACTIVE" in jobs["check-docs-only"]["outputs"]["cpu_enabled"]
    register = jobs["register"]
    promote = jobs["promote"]
    assert "concurrency" not in workflow and "concurrency" not in register
    assert "register" in promote["needs"] and "github.ref == 'refs/heads/main'" in promote["if"]
    assert promote["concurrency"] == {"group": "batch-training-image-latest", "queue": "max"}
    assert "build-and-push" in register["needs"]
    assert "github.ref == 'refs/heads/main'" in register["if"]
    assert "BATCH_ACTIVE" not in register["if"]
    step = next(s for s in register["steps"] if "register-job-definition" in s.get("run", ""))
    assert "vars.BATCH_ACTIVE == 'true'" in step["if"]
    assert step["env"]["CPU_ENABLED"] == "${{ needs.check-docs-only.outputs.cpu_enabled }}"


@pytest.mark.parametrize("cache_hit", ["true", "false", ""])
def test_serving_exact_hit_skips_only_discarded_cache_export(tmp_path, cache_hit):
    build = next(
        step
        for step in _steps("deploy.yml", "deploy")
        if step.get("name") == "Build, tag, push image"
    )
    bin_path = tmp_path / "bin"
    bin_path.mkdir()
    (bin_path / "docker").write_text(
        "#!/usr/bin/env python3\nimport json, os, sys\n"
        'with open(os.environ["BUILD_ARGS"], "w") as stream: json.dump(sys.argv[1:], stream)\n'
    )
    (bin_path / "docker").chmod(0o755)
    captured = tmp_path / "args.json"
    env = dict(
        os.environ,
        PATH=f"{bin_path}:{os.environ['PATH']}",
        BUILD_ARGS=str(captured),
        ECR_REGISTRY="registry.example",
        ECR_REPOSITORY="serving",
        IMAGE_TAG="a" * 40,
        CACHE_HIT=cache_hit,
    )
    result = subprocess.run(
        ["bash", "-e", "-o", "pipefail", "-c", build["run"]],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr
    args = json.loads(captured.read_text())
    assert args[args.index("--platform") + 1] == "linux/arm64"
    assert "--push" in args
    assert args[args.index("--cache-from") + 1] == "type=local,src=/tmp/.buildx-cache"
    assert args.count("--cache-to") == (0 if cache_hit == "true" else 1)
    assert [args[i + 1] for i, value in enumerate(args) if value == "-t"] == [
        "registry.example/serving:" + "a" * 40,
        "registry.example/serving:latest",
    ]
