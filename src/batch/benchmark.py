"""Launch AWS Batch training for all positions and collect benchmark metrics.

Runs the same pipelines as benchmark.py but on AWS Batch GPU instances
(g6.xlarge primary, g5.xlarge fallback Spot). Downloads benchmark_metrics.json
from each job's model artifacts and prints a unified comparison table.

Usage:
    python src/batch/benchmark.py                          # all 6 positions
    python src/batch/benchmark.py --positions RB WR QB     # subset
    python src/batch/benchmark.py --note "attention + LGBM on GPU"
"""

import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor
from contextlib import chdir

import boto3

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

from src.batch import launch, run_history
from src.benchmarking.benchmark import HISTORY_DIR, RESULTS_FILE, upload_history
from src.scripts.bench_fingerprint import collect_code_fingerprints
from src.shared.benchmark_utils import (
    append_to_history,
    get_git_hash,
    print_comparison_table,
    utc_now_iso,
)

# Launch resolves local inputs relative to this checkout. History paths are absolute.
_REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))


def download_metrics(positions):
    """Read exact-run metrics or, without a run identity, approved generations only."""
    bucket = launch.launch_bucket()
    s3 = boto3.client("s3", region_name=launch.AWS_REGION)

    def fetch(position):
        return position, launch.download_position(s3, bucket, position)

    with ThreadPoolExecutor(max_workers=max(1, len(positions))) as pool:
        return {pos: metrics for pos, metrics in pool.map(fetch, positions) if metrics is not None}


def record_benchmark_run(
    positions,
    *,
    backend="batch",
    instance_type="g6.xlarge/g5.xlarge (Spot)",
    note="",
    pr_number=None,
    git_hash=None,
    run_id=None,
    data_release=None,
):
    """Collect a registered row or summarize verified artifacts when no run was specified."""
    release = data_release or os.environ.get("FF_DATA_RELEASE")
    local_sha = get_git_hash(_REPO_ROOT)[:7]
    if run_id:
        bucket = launch.launch_bucket()
        entry = run_history.complete_run(
            boto3.client("s3", region_name=launch.AWS_REGION),
            bucket,
            run_id,
            positions=positions,
            git_sha=git_hash,
            data_release=release,
        )
        if entry is None:
            raise RuntimeError(f"History run {run_id} still has unfinished positions")
        eligible = entry["positions"] if entry["git_hash"] == local_sha else []
    else:
        print("\nDownloading benchmark metrics...")
        metrics = download_metrics(positions)
        if not metrics:
            print("No metrics found. Skipping benchmark history append.")
            return None

        expected = (git_hash or local_sha)[:7]
        recorded = {p: m["git_sha"][:7] for p, m in metrics.items() if m.get("git_sha")}
        diverged = [(p, sha) for p, sha in recorded.items() if sha != expected]
        if diverged:
            raise ValueError(
                f"Refusing mismatched training history (expected {expected}): {diverged}. "
                "Collect the immutable run with --run-id instead."
            )
        if release and any(m.get("data_release") != release for m in metrics.values()):
            raise ValueError("Refusing metrics from another or unknown data release")
        entry = run_history.summarize_run(
            {p: metrics[p] for p in positions if p in metrics},
            backend=backend,
            fallback=instance_type,
            timestamp=utc_now_iso(),
            git_short=expected,
            note=note or f"AWS {backend} benchmark",
        )
        print(f"Hardware label: {entry['instance_type']}")
        eligible = [p for p in entry["positions"] if recorded.get(p) == local_sha]

    # Only committed code matching the artifact can be local benchmark evidence.
    # Never write local fingerprints back to an immutable worker-published row.
    if eligible and local_sha and local_sha != "unknown":
        fingerprints = collect_code_fingerprints(eligible, repo_root=_REPO_ROOT, source="head")
        if fingerprints:
            entry = {**entry, "code_fingerprints": fingerprints}
    print_comparison_table(
        entry["results"], header="AWS Batch Benchmark Results (MAE / R2)", show_time=False
    )
    with open(os.path.join(_REPO_ROOT, RESULTS_FILE), "w") as file:
        json.dump(entry["results"], file, indent=2)
    path = append_to_history(
        os.path.join(_REPO_ROOT, HISTORY_DIR),
        entry,
        pr_number=None if run_id else pr_number,
    )
    if not run_id:
        upload_history(path, strict=True)
    return path


def main():
    parser = launch.training_parser("AWS Batch benchmark")
    parser.add_argument("--note", default="", help="Describe what changed")
    parser.add_argument(
        "--download-only",
        action="store_true",
        help="Skip launch and retrieve --run-id or validate the current artifacts' SHA",
    )
    parser.add_argument("--run-id", default=os.environ.get("FF_BENCHMARK_RUN_ID"))
    parser.add_argument("--backend", choices=["batch", "ec2"], default="batch")
    parser.add_argument("--instance-type", default="g6.xlarge/g5.xlarge (Spot)")
    parser.add_argument("--git-hash", help="Training image SHA when different from the checkout")
    args = parser.parse_args()
    if args.download_only:
        try:
            launch.launch_bucket()
        except RuntimeError as error:
            parser.error(str(error))
    else:
        with chdir(_REPO_ROOT):
            args.run_id, _, failed = launch.launch_training(parser, args)
        if failed:
            sys.exit(1)
        args.git_hash = os.environ["FF_TRAIN_GIT_SHA"]

    record_benchmark_run(
        args.positions,
        backend=args.backend,
        instance_type=args.instance_type,
        note=args.note,
        pr_number=args.pr_number,
        git_hash=args.git_hash,
        run_id=args.run_id,
    )


if __name__ == "__main__":
    main()
