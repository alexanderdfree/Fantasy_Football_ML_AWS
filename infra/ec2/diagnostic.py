"""Build the remote Docker command for a non-publishing EC2 diagnostic."""

import json
import os
import re
import shlex
import sys


def argument(name, default, pattern=r"[0-9]+"):
    value = os.environ.get(f"INPUT_{name.upper()}") or default
    if not re.fullmatch(pattern, value):
        raise SystemExit(f"Invalid {name}")
    return value


def parameters(task, image, region):
    docker = ["docker", "run", "--rm"]
    if task == "ablate-rb-gate":
        docker += ["--gpus", "all", "-e", "REQUIRE_GPU=1", "-e", "LOG_EVERY=1"]
        docker += ["-v", "/opt/ff/scratch/model:/opt/ml/model"]
        args = ["--position", "RB", "--ablation", "rb-gate", "--seed", argument("seed", "42")]
        timeout = 2700
    elif task == "retune-lgbm":
        docker += ["--entrypoint", "python", "-e", "LOG_EVERY=10"]
        run_id = os.environ.get("FF_TUNE_RUN_ID", "")
        if not re.fullmatch(r"[0-9]+-[0-9]+", run_id):
            raise SystemExit("Invalid FF_TUNE_RUN_ID")
        docker += ["-e", f"FF_TUNE_RUN_ID={run_id}"]
        positions = argument("positions", "RB", r"[A-Z\s]+").split()
        if not positions or set(positions) - {"QB", "RB", "WR", "TE", "K", "DST"}:
            raise SystemExit("Invalid positions")
        args = ["-m", "src.tuning.tune_lgbm", *positions, "--n-trials", argument("n_trials", "50")]
        args += ["--origin", argument("origin", "2023", r"2022|2023")]
        args += ["--seeds", argument("seeds", "42,43,44", r"[0-9]+(,[0-9]+)*")]
        cap = argument("timeout_sec", "0")
        if cap != "0":
            args += ["--timeout", cap]
        timeout = 19800
    else:
        raise SystemExit(f"Unknown diagnostic {task}")

    for name in ("S3_BUCKET", "FF_DATA_RELEASE", "FF_DATASET_ID", "FF_DATA_FORMAT"):
        value = os.environ.get(name)
        if not value:
            raise SystemExit(f"Missing {name}")
        docker += ["-e", f"{name}={value}"]
    source = os.environ["IMAGE_SHA"]
    docker += ["-e", "S3_DATA_PREFIX=data", "-e", f"FF_TRAIN_GIT_SHA={source}"]
    docker += ["-e", f"FF_TRAIN_IMAGE_ID={image}"]
    docker += ["-e", f"AWS_DEFAULT_REGION={region}"]
    docker += ["-v", "/opt/ff/scratch/input:/opt/ml/input/data/training"]
    docker += ["-v", "/opt/ff/scratch/raw:/opt/ml/code/data/raw", image, *args]
    preflight = [
        "docker",
        "run",
        "--rm",
        "--entrypoint",
        "python",
        image,
        "-c",
        "import sys; from src.artifacts.source import image_source_sha; "
        'sys.exit(0 if image_source_sha() == sys.argv[1] else "Pinned image source SHA mismatch")',
        source,
    ]
    # AWS-RunShellScript runs under /bin/sh. Use POSIX quoting and the
    # command form of flock, preserving Docker failures and lock contention.
    command = f"""set -eu
mkdir -p /opt/ff/scratch/input /opt/ff/scratch/model /opt/ff/scratch/raw /opt/ff/logs
date -Iseconds > /opt/ff/logs/last-activity
aws ecr get-login-password --region {shlex.quote(region)} | docker login --username AWS --password-stdin {shlex.quote(image.split("/")[0])} >/dev/null
docker pull {shlex.quote(image)}
{shlex.join(preflight)} || exit 1
rc=0
flock -xn -E 99 /var/lock/ff-train.lock {shlex.join(docker)} || rc=$?
date -Iseconds > /opt/ff/logs/last-activity
if [ "$rc" -eq 99 ]; then
  echo 'train-ec2 or another diagnostic is running'
  exit 2
fi
exit "$rc"
"""
    return {"commands": [command], "executionTimeout": [str(timeout)]}


if __name__ == "__main__":
    json.dump(parameters(sys.argv[1], os.environ["IMAGE"], os.environ["AWS_REGION"]), sys.stdout)
