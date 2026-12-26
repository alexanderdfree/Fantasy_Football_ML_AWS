"""Compare the actual two-worker serving image under isolated local Docker limits.

See infra/aws/README.md. This diagnostic never updates an ECS service.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import tempfile
import time
import uuid
from pathlib import Path

from src.artifacts import serving_snapshot
from src.artifacts.deployment import SERVING_TASK_SIZES


def _docker(*args, stdin=None, timeout=60):
    return subprocess.run(
        ["docker", *args],
        input=stdin,
        text=True,
        stdout=subprocess.PIPE,
        check=True,
        timeout=timeout,
    ).stdout.strip()


def _stage(root, sources):
    """Copy only verified local generations. Never mount the supplied caches."""
    ids, datasets = [], []
    for source, pointer in zip(sources, ("current.json", "next.json"), strict=True):
        directory, files = serving_snapshot.read_generation(source)
        dest = root / "generations" / directory.name
        if directory.name in ids:
            raise ValueError("The refresh requires a different generation")
        dest.mkdir(parents=True)
        for name, body in files.items():
            (dest / name).write_bytes(body)
        manifest = (directory / "manifest.json").read_bytes()
        (dest / "manifest.json").write_bytes(manifest)
        serving_snapshot.read_generation(root, directory.name)
        datasets.append(json.loads(manifest).get("dataset_id"))
        ids.append(directory.name)
        (root / pointer).write_text(
            json.dumps(
                {
                    "generation": directory.name,
                    "schema_version": 1,
                    "manifest": f"models/predictions_cache/generations/{directory.name}/manifest.json",
                }
            )
        )
    if datasets[0] != datasets[1]:
        raise ValueError("A same-task refresh requires the same data release")
    return ids, datasets[0]


def _workers(task):
    return set(_docker("exec", task, "cat", "/proc/1/task/1/children").split())


def _wait_workers(task, previous=frozenset()):
    deadline = time.monotonic() + 90
    while time.monotonic() < deadline:
        current = _workers(task)
        if len(current) == 2 and current.isdisjoint(previous):
            return current
        time.sleep(0.25)
    raise RuntimeError("Expected two new Gunicorn workers")


def _resources(task, cpu, memory):
    """Fail if the Linux engine ignored the candidate limits or killed a worker."""
    raw = _docker(
        "exec",
        task,
        "cat",
        "/sys/fs/cgroup/cpu.max",
        "/sys/fs/cgroup/memory.max",
        "/sys/fs/cgroup/memory.peak",
        "/sys/fs/cgroup/memory.events",
    )
    cpu_max, limit, peak, *events = raw.splitlines()
    quota, period = cpu_max.split()
    if int(quota) / int(period) != cpu / 1024 or int(limit) != memory * 1024**2:
        raise RuntimeError("The effective cgroup limits differ from the requested size")
    if int(dict(row.split() for row in events)["oom_kill"]):
        raise RuntimeError("A serving task process was killed for memory pressure")
    return {"memory_peak_mib": round(int(peak) / 1024**2, 1)}


def _measure(image, root, size, dataset, *, generations, clients, count):
    task = "ff-capacity-" + uuid.uuid4().hex
    cpu, memory = map(int, SERVING_TASK_SIZES[size])
    mount = f"type=bind,source={root},target="

    def traffic(refresh):
        # The client gets its own cgroup and shares only the isolated loopback
        # network. Neither container has an AWS role or a published host port.
        script = Path(__file__).with_name("serving_load.py").read_text()
        # The client checks responses against the verified staging result, even
        # on worker reload. A stale local pointer cannot redefine success.
        args = json.dumps(
            dict(clients=clients, count=count, refresh=refresh, generations=generations)
        )
        return json.loads(
            _docker(
                "run",
                "--rm",
                "-i",
                "--pull=never",
                "--network",
                f"container:{task}",
                "--mount",
                mount + "/cache",
                "--entrypoint",
                "python",
                image,
                "-",
                args,
                stdin=script,
                timeout=600,
            )
        )

    _docker(
        "create",
        "--pull=never",
        "--name",
        task,
        "--network",
        "none",
        "--cpus",
        str(cpu / 1024),
        "--memory",
        f"{memory}m",
        "--memory-swap",
        f"{memory}m",
        "--mount",
        mount + "/app/data/serving_cache,readonly",
        "--env",
        "FF_ALLOW_RUNTIME_INFERENCE=0",
        "--env",
        "FF_MODEL_S3_BUCKET=",
        "--env",
        "AWS_EC2_METADATA_DISABLED=true",
        *(["--env", f"FF_DATA_RELEASE={dataset}"] if dataset else []),
        image,
    )
    try:
        started = time.monotonic()
        _docker("start", task)
        old = _wait_workers(task)
        startup = time.monotonic() - started
        cold = traffic(True)
        if old != _workers(task):
            raise RuntimeError("Serving workers unexpectedly restarted during refresh")
        _docker("kill", "--signal=HUP", task)
        new = _wait_workers(task, previous=old)
        restart = traffic(False)
        if new != _workers(task):
            raise RuntimeError("Serving workers unexpectedly restarted under load")
        return {
            "size": size,
            "docker_start_to_workers_seconds": round(startup, 3),
            "cold_and_refresh": cold,
            "after_worker_reload": restart,
            **_resources(task, cpu, memory),
        }
    finally:
        _docker("rm", "-f", task)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", required=True, help="Locally built serving image")
    parser.add_argument("--cache", required=True, type=Path)
    parser.add_argument("--refresh-cache", required=True, type=Path)
    parser.add_argument("--task-size", choices=SERVING_TASK_SIZES, action="append")
    parser.add_argument("--clients", type=int, default=4)
    parser.add_argument("--requests-per-path", type=int, default=100)
    args = parser.parse_args()
    if args.clients < 2 or args.requests_per_path < 2:
        parser.error("Use at least two clients and two requests per path")
    image = _docker("image", "inspect", "--format", "{{.Id}}", args.image)
    with tempfile.TemporaryDirectory(prefix="ff-capacity-") as directory:
        root = Path(directory).resolve()
        ids, dataset = _stage(root, (args.cache, args.refresh_cache))
        pointers = {p: (root / p).read_bytes() for p in ("current.json", "next.json")}
        # Deliberately serial: competing candidates would invalidate the comparison.
        for size in args.task_size or SERVING_TASK_SIZES:
            for name, value in pointers.items():
                (root / name).write_bytes(value)
            report = _measure(
                image,
                root,
                size,
                dataset,
                generations=ids,
                clients=args.clients,
                count=args.requests_per_path,
            )
            print(json.dumps({"image": image, "generations": ids, **report}), flush=True)


if __name__ == "__main__":
    main()
