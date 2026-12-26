"""Disposable Spot validation image for the count and reception fixes.

Explicit targets run diagnostics only. The existing A/B launcher sends
``--position POS --mode tune`` to the normal training image entrypoint.
No data production, training publication or promotion is offered here.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import os
import re
import subprocess
import sys
import tempfile
import xml.etree.ElementTree as ET
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
NUMERICAL_TESTS = (
    "tests/shared/test_ztnb_reception_expectation.py",
    "tests/shared/test_count_likelihood_precision.py",
    "tests/analysis/test_verify_count_likelihoods.py",
)
CUDA_TESTS = {
    "test_native_cuda_corrected_mean_head_capture_replay_and_vmap",
    "test_native_cuda_capture_replays_count_loss_and_gradients[nb]",
    "test_native_cuda_capture_replays_count_loss_and_gradients[poisson]",
    "test_count_probe_verifies_both_replays_on_native_cuda",
}


def test_command(target: str) -> list[str]:
    if target == "unit":
        selection = ["-m", "unit"]
    else:
        # One process owns the GPU. The CPU probe excludes both native backends.
        expr = (
            "not native_mps" if target == "numerical_gpu" else "not native_mps and not native_cuda"
        )
        selection = [*NUMERICAL_TESTS, "-k", expr]
    return [
        sys.executable,
        "-m",
        "pytest",
        *selection,
        "-n",
        "2" if target == "unit" else "0",
        "-q",
        "-p",
        "no:cacheprovider",
    ]


def test_environment(parent: dict, output: Path, device: str) -> dict:
    """Keep the remote role and publishing configuration in the parent only."""
    env = {k: v for k, v in parent.items() if not k.startswith(("AWS_", "FF_", "S3_"))}
    for key in ("ALLOW_SKIP_E2E", "PYTEST_ADDOPTS"):
        env.pop(key, None)
    empty = output / "empty-aws-config"
    empty.write_text("")
    env.update(
        AWS_ACCESS_KEY_ID="testing",
        AWS_SECRET_ACCESS_KEY="testing",
        AWS_SESSION_TOKEN="testing",
        AWS_EC2_METADATA_DISABLED="true",
        AWS_SHARED_CREDENTIALS_FILE=str(empty),
        AWS_CONFIG_FILE=str(empty),
        BOTO_CONFIG=str(empty),
        AWS_DEFAULT_REGION="us-east-1",
        AWS_REGION="us-east-1",
        FF_MODEL_S3_BUCKET="",
        FF_BENCHMARK_SYNC_INTERVAL_S="0",
        MODEL_OUTPUT_DIR=str(output / "models"),
        TMPDIR=str(output),
        PYTHONPATH=str(ROOT),
        FF_DEVICE=device,
        FF_AMP_DTYPE="fp32",
        REQUIRE_GPU="1" if device == "cuda" else "0",
        OMP_NUM_THREADS="1",
        OPENBLAS_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
    )
    if device == "cpu":
        env["CUDA_VISIBLE_DEVICES"] = ""
    return env


def junit_counts(path: Path) -> dict:
    cases = list(ET.parse(path).getroot().iter("testcase"))
    return {
        "tests": len(cases),
        "native_cuda": sorted(CUDA_TESTS.intersection(case.get("name") for case in cases)),
        **{
            name: sum(case.find(name) is not None for case in cases)
            for name in ("failure", "error", "skipped")
        },
    }


def suite_passed(target: str, exit_code: int, counts: dict) -> bool:
    return bool(
        exit_code == 0
        and counts.get("tests", 0) > counts.get("skipped", 0)
        and not counts.get("failure", 0)
        and not counts.get("error", 0)
        and (target == "unit" or not counts.get("skipped"))
        and (target != "numerical_gpu" or set(counts.get("native_cuda", [])) == CUDA_TESTS)
    )


def source_identity(root: Path) -> str:
    from src.artifacts.source import image_source_sha

    if not (root / ".training-source-sha").is_file():
        raise RuntimeError("Missing immutable training image source")
    source = image_source_sha(root=root)
    actual = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root, text=True).strip()
    if actual != source or os.environ.get("FF_TRAIN_GIT_SHA", source) != source:
        raise RuntimeError("Requested source, checkout and training image must agree")
    subprocess.run(["git", "diff", "--quiet", "HEAD", "--"], cwd=root, check=True)
    return source


def hydrate_release(s3, bucket: str, release: str) -> None:
    from src.data.release import data_producer_hashes, download_release, resolve_release

    _, manifest = resolve_release(s3, bucket, release_id=release)
    mismatch = [
        name
        for name, digest in data_producer_hashes(ROOT).items()
        if manifest.get("producer", {}).get(name) != digest
    ]
    if mismatch:
        raise ValueError(f"Sealed release differs from image producers: {mismatch}")
    download_release(
        s3,
        bucket,
        release_id=release,
        raw_dir=ROOT / "data/raw",
        splits_dir=ROOT / "data/splits",
    )


def run_suite(target: str, output: Path, receipt: dict) -> None:
    device = "cuda" if target == "numerical_gpu" else "cpu"
    env = test_environment(dict(os.environ), output, device)
    log, junit = output / "run.log", output / "junit.xml"
    receipt.update(device=device, dtype="fp32", test_credentials="dummy")
    with log.open("w") as stream:
        if device == "cuda":
            # Keep the independent Decimal receipt, including precision-specific
            # errors, in addition to asserting both native graph tests ran.
            probe = subprocess.run(
                [
                    sys.executable,
                    "-c",
                    "import json, torch; from src.analysis.verify_count_likelihoods import "
                    "verify_count_likelihoods; print(json.dumps(dict(verify_count_likelihoods(), "
                    "gpu=torch.cuda.get_device_name())))",
                ],
                cwd=ROOT,
                env=env,
                stdout=subprocess.PIPE,
                stderr=stream,
                text=True,
                check=True,
            )
            receipt["numerical_probe"] = json.loads(probe.stdout.strip().splitlines()[-1])
            receipt["gpu"] = receipt["numerical_probe"]["gpu"]
            stream.write(probe.stdout)
            stream.flush()
        result = subprocess.run(
            [*test_command(target), f"--basetemp={output / 'pytest'}", f"--junitxml={junit}"],
            cwd=ROOT,
            env=env,
            stdout=stream,
            stderr=subprocess.STDOUT,
            check=False,
        )
    counts = junit_counts(junit) if junit.exists() else {}
    receipt.update(
        counts=counts,
        pytest_exit_code=result.returncode,
        passed=suite_passed(target, result.returncode, counts),
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    route = parser.add_mutually_exclusive_group(required=True)
    route.add_argument("--target", choices=("numerical_cpu", "numerical_gpu", "unit"))
    route.add_argument("--position", choices=("QB", "RB", "WR", "TE", "K", "DST"))
    parser.add_argument("--mode", choices=("tune",))
    parser.add_argument("--data-release")
    parser.add_argument("--result-prefix", default="diagnostics/correctness/20261226")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)
    if bool(args.position) != bool(args.mode):
        parser.error("A/B dispatch requires --position POS --mode tune")
    if not re.fullmatch(
        r"diagnostics/correctness/[A-Za-z0-9_-]+(?:/[A-Za-z0-9_-]+)*", args.result_prefix
    ):
        parser.error("Use an isolated diagnostics/correctness/<run> result prefix")
    release = args.data_release
    if args.position or args.target == "unit":
        selected = os.environ.get("FF_DATA_RELEASE")
        if args.position and (args.dry_run or release):
            parser.error("Use launch_ab's --dry-run and FF_DATA_RELEASE for A/B jobs")
        if selected and release and selected != release:
            parser.error("FF_DATA_RELEASE and --data-release disagree")
        release = release or selected
        if not release:
            parser.error("A/B and unit jobs require a sealed release")
    if release is not None and not re.fullmatch(r"[0-9a-f]{64}", release):
        parser.error("Expected an immutable data release SHA256")
    if args.dry_run:
        print(
            json.dumps(
                dict(
                    target=args.target,
                    command=test_command(args.target),
                    data_release=release,
                    aws_calls=0,
                )
            )
        )
        return 0
    job = os.environ.get("AWS_BATCH_JOB_ID")
    bucket = os.environ.get("S3_BUCKET", "").strip()
    if not job or not bucket:
        parser.error("Execution requires AWS Batch and S3_BUCKET")
    source = source_identity(ROOT)
    if args.position:
        if not os.environ.get("FF_TUNE_AB_SPEC", "").strip() or any(
            os.environ.get(key, "").strip() == "1"
            for key in ("FF_TUNE_ENSEMBLE_AB", "FF_TUNE_ENSEMBLE_COMPARE")
        ):
            parser.error("Only the explicit A/B spec dispatcher is allowed")
        os.environ["FF_TRAIN_GIT_SHA"] = source
        os.execv(
            sys.executable,
            [
                sys.executable,
                "-m",
                "src.batch.train",
                "--position",
                args.position,
                "--mode",
                "tune",
            ],
        )

    import boto3

    s3 = boto3.client("s3")
    attempt = os.environ.get("AWS_BATCH_JOB_ATTEMPT", "1")
    prefix = f"{args.result_prefix}/{args.target}/{job}/attempt-{attempt}"
    receipt = dict(
        schema="correctness-batch-gates/v1",
        target=args.target,
        image_source_sha=source,
        data_release=release,
        job_id=job,
        model_history_publishing="disabled",
        passed=False,
    )
    with tempfile.TemporaryDirectory(prefix="correctness-") as directory:
        output = Path(directory)
        log, junit = output / "run.log", output / "junit.xml"
        try:
            if release:
                hydrate_release(s3, bucket, release)
            run_suite(args.target, output, receipt)
        except Exception as error:
            receipt["error"] = f"{type(error).__name__}: {error}"
            print(receipt["error"], file=sys.stderr)
        receipt["dependency_versions"] = {
            dist.metadata["Name"]: dist.version for dist in importlib.metadata.distributions()
        }
        receipt["log_sha256"] = (
            hashlib.sha256(log.read_bytes()).hexdigest() if log.exists() else None
        )
        path = output / "receipt.json"
        path.write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n")
        for file in (log, junit, Path("/opt/ml/test-environment.txt"), path):
            if file.is_file():
                s3.upload_file(str(file), bucket, f"{prefix}/{file.name}")
        print(
            json.dumps({"passed": receipt["passed"], "evidence": prefix, "data_release": release})
        )
        return 0 if receipt["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
