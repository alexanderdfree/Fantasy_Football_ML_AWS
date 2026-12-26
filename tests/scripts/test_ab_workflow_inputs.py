"""Run workflow input boundaries without submitting remote jobs."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

from src.tuning.ab_harness import resolve_spec
from src.tuning.launch_ab import _build_parser

pytestmark = pytest.mark.unit
_ROOT = Path(__file__).resolve().parents[2]


def _step(workflow, job, name):
    doc = yaml.safe_load((_ROOT / ".github/workflows" / workflow).read_text())
    return next(step for step in doc["jobs"][job]["steps"] if step.get("name") == name)


def _command(tmp_path, name, source):
    path = tmp_path / "bin" / name
    path.parent.mkdir(exist_ok=True)
    path.write_text(source)
    path.chmod(0o755)
    return str(path.parent) + os.pathsep + os.environ["PATH"]


def _launch_ab(tmp_path, only, spec="src.tuning.ab_example"):
    args_file = tmp_path / "args.json"
    path = _command(
        tmp_path,
        "python",
        f"#!{sys.executable}\n"
        "import json, os, pathlib, sys\n"
        "pathlib.Path(os.environ['ARGS_FILE']).write_text(json.dumps(sys.argv[1:]))\n",
    )
    _command(tmp_path, "tee", "#!/bin/sh\ncat\n")
    step = _step("ab-batch.yml", "ab", "Launch A/B + wait + aggregate")
    result = subprocess.run(
        ["bash", "-e", "-o", "pipefail", "-c", step["run"]],
        cwd=tmp_path,
        env={
            **os.environ,
            "PATH": path,
            "ARGS_FILE": str(args_file),
            "SPEC": spec,
            "POSITIONS": "RB",
            "SEEDS": "42",
            "ONLY": only,
            "IMAGE_SHA": "a" * 40,
            "CUDA_GRAPH": "auto",
            "ATTEMPT_TIMEOUT_SECONDS": "10800",
        },
        capture_output=True,
        text=True,
        timeout=10,
    )
    return result, args_file


@pytest.mark.parametrize(
    "only,expected",
    [
        ("", ["baseline", "+season_recency", "nn_dropout=0"]),
        ("baseline", ["baseline"]),
        ("+season_recency", ["baseline", "+season_recency"]),
        ("baseline +season_recency", ["baseline", "+season_recency"]),
        ("+season_recency nn_dropout=0", ["baseline", "+season_recency", "nn_dropout=0"]),
    ],
)
def test_ab_workflow_forwards_variant_names_as_argv_data(tmp_path, only, expected):
    result, args_file = _launch_ab(tmp_path, only)
    assert result.returncode == 0, result.stdout + result.stderr
    argv = json.loads(args_file.read_text())
    assert argv[:2] == ["-m", "src.tuning.launch_ab"]
    args = _build_parser().parse_args(argv[2:])
    assert args.spec == "src.tuning.ab_example"
    assert args.image_sha == "a" * 40
    assert args.positions == ["RB"]
    assert args.seeds == [42]
    assert list(resolve_spec(args.spec, only=args.only).variants) == expected


def test_ab_workflow_passes_leading_dash_as_variant_data(tmp_path, monkeypatch):
    from src.tuning import ab_example
    from src.tuning.ab_harness import Variant

    # Keep the historical name as a fixture after the study itself was archived.
    monkeypatch.setattr(ab_example, "VARIANTS", [*ab_example.VARIANTS, Variant("-opp_def")])
    result, args_file = _launch_ab(tmp_path, "-opp_def")
    assert result.returncode == 0, result.stdout + result.stderr
    args = _build_parser().parse_args(json.loads(args_file.read_text())[2:])
    assert list(resolve_spec(args.spec, only=args.only).variants) == ["baseline", "-opp_def"]


@pytest.mark.parametrize("only", ["$(touch${IFS}injected)", "baseline;touch injected", "*", "../x"])
def test_ab_workflow_rejects_non_canonical_variant_names_before_launch(tmp_path, only):
    """Rejected names never reach the launcher; ``*`` is a control for ``set -f``
    (without it, word splitting would expand the pattern to files in the cwd,
    which pass the name check)."""
    result, args_file = _launch_ab(tmp_path, only)
    assert result.returncode != 0
    assert "Invalid variant name" in result.stdout + result.stderr
    assert not args_file.exists()
    assert not (tmp_path / "injected").exists()


def _run_ec2_assembly(tmp_path, seed, *, job="ablate", release="b" * 64):
    params = tmp_path / "params.json"
    calls = tmp_path / "aws-calls"
    path = _command(
        tmp_path,
        "aws",
        f"#!{sys.executable}\n"
        "import os, pathlib\n"
        "pathlib.Path(os.environ['AWS_CALLS']).write_text('called')\n"
        "print('local-command-id')\n",
    )
    workflow, label = {
        "ablate": ("ablate-rb-gate.yml", "Run ablation via docker"),
        "retune": ("retune-lgbm.yml", "Run Optuna retune via docker"),
    }[job]
    step = _step(workflow, job, label)
    assert step["env"]["IMAGE"] == "${{ steps.img.outputs.image_uri }}"
    assert step["env"]["IMAGE_SHA"] == "${{ steps.img.outputs.image_sha }}"
    body = (
        step["run"]
        .replace("${{ steps.inst.outputs.id }}", "i-local-test")
        .replace("${{ github.sha }}", "a" * 40)
        .replace("/tmp/ssm-params.json", str(params))
    )
    result = subprocess.run(
        ["bash", "-e", "-o", "pipefail", "-c", body],
        cwd=tmp_path,
        env={
            **os.environ,
            "PATH": path,
            "AWS_CALLS": str(calls),
            "INPUT_SEED": seed,
            "INPUT_SEEDS": "42,43,44",
            "INPUT_POSITIONS": "RB WR",
            "INPUT_N_TRIALS": "10",
            "INPUT_TIMEOUT_SEC": "0",
            "S3_BUCKET": "example-bucket",
            "IMAGE": "registry.invalid/ff-training@sha256:" + "c" * 64,
            "IMAGE_SHA": "d" * 40,
            "FF_DATA_RELEASE": release,
            "FF_DATASET_ID": release,
            "FF_DATA_FORMAT": "data-release-v1",
            "AWS_REGION": "us-east-1",
            "GITHUB_OUTPUT": str(tmp_path / "outputs"),
        },
        capture_output=True,
        text=True,
        timeout=10,
    )
    return result, params, calls


@pytest.mark.parametrize("job", ["ablate", "retune"])
def test_ec2_diagnostic_passes_pinned_image_and_release_to_worker(tmp_path, job):
    result, params, calls = _run_ec2_assembly(tmp_path, "42", job=job)
    assert result.returncode == 0, result.stderr
    assert calls.exists()
    command = json.loads(params.read_text())["commands"][0]
    image = "registry.invalid/ff-training@sha256:" + "c" * 64
    assert f"docker pull {image}" in command
    docker = command.split("docker run ", 2)[2].splitlines()[0]
    options, args = docker.split(f" {image} ", 1)
    assert "-e S3_BUCKET=example-bucket" in options
    assert "-e FF_DATA_RELEASE=" + "b" * 64 in options
    assert "-e FF_DATASET_ID=" + "b" * 64 in options
    assert "-e FF_DATA_FORMAT=data-release-v1" in options
    assert "-e FF_TRAIN_GIT_SHA=" + "d" * 40 in options
    assert f"-e FF_TRAIN_IMAGE_ID={image}" in options
    assert ("--ablation rb-gate" if job == "ablate" else "-m src.tuning.tune_lgbm RB WR") in args


@pytest.mark.parametrize("job", ["ablate", "retune"])
def test_ec2_diagnostic_checks_baked_source_before_running(tmp_path, job):
    import shlex

    result, params, _ = _run_ec2_assembly(tmp_path, "42", job=job)
    assert result.returncode == 0, result.stderr
    command = json.loads(params.read_text())["commands"][0]
    preflight = next(line for line in command.splitlines() if "image_source_sha" in line)
    assert command.index("docker pull") < command.index(preflight) < command.index("flock -xn")
    assert preflight.endswith(" || exit 1")
    argv = shlex.split(preflight.removesuffix(" || exit 1"))
    assert argv[:5] == ["docker", "run", "--rm", "--entrypoint", "python"]
    assert argv[5] == "registry.invalid/ff-training@sha256:" + "c" * 64
    assert argv[6] == "-c"
    assert argv[8] == "d" * 40
    # Execute the actual in-container comparison against synthetic image identities.
    from unittest.mock import patch

    for actual, expected in [("d" * 40, 0), ("e" * 40, "Pinned image source SHA mismatch")]:
        with (
            patch("src.artifacts.source.image_source_sha", return_value=actual),
            patch.object(sys, "argv", argv[6::2]),
            pytest.raises(SystemExit) as exit_info,
        ):
            exec(argv[7], {})
        assert exit_info.value.code == expected


@pytest.mark.parametrize("job", ["ablate", "retune"])
def test_ec2_diagnostic_missing_release_never_submits(tmp_path, job):
    result, _, calls = _run_ec2_assembly(tmp_path, "42", job=job, release="")
    assert result.returncode != 0
    assert "FF_DATA_RELEASE" in result.stderr
    assert not calls.exists()


@pytest.mark.parametrize("seed,expected", [("", "42"), ("0", "0"), ("123", "123")])
def test_rb_ablation_assembles_valid_seed(tmp_path, seed, expected):
    result, params, calls = _run_ec2_assembly(tmp_path, seed)
    assert result.returncode == 0, result.stderr
    assert calls.exists()
    command = json.loads(params.read_text())["commands"][0]
    assert f"--seed '{expected}'" in command


@pytest.mark.parametrize("seed", ["-1", "1.5", "42; touch injected", "$(touch injected)", "42\n0"])
def test_rb_ablation_rejects_seed_before_ssm_assembly(tmp_path, seed):
    result, params, calls = _run_ec2_assembly(tmp_path, seed)
    assert result.returncode != 0
    assert "Invalid seed" in result.stderr
    assert not params.exists()
    assert not calls.exists()
    assert not (tmp_path / "injected").exists()
