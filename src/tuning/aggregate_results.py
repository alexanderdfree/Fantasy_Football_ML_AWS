"""Aggregate per-position ``tune_nn`` results from S3 into one summary.

Each Batch tune job writes
``s3://$S3_BUCKET/tune_nn/{search-space-version}/{pos}/results.json`` with a
single-key dict like ``{"RB": {"best_trial": ..., "best_params": {...}, ...}}``.
This script pulls every per-position file and merges them into a unified
``tune_nn_results.json`` + a markdown summary table suitable for
``$GITHUB_STEP_SUMMARY``. Re-emits ``BEST_PARAMS_JSON_START/END``
markers so the existing log-extraction tooling (modeled on
``src/tuning/tune_lgbm.py``'s convention) keeps working.

Usage:
    # Remote downloads require FF_S3_BUCKET, S3_BUCKET or --bucket.
    # Set FF_TUNE_RUN_ID for a workflow dispatch or FF_DATA_RELEASE for a pinned study.
    python -m src.tuning.aggregate_results --batch-cuda-graph true --origin 2022
    python -m src.tuning.aggregate_results --positions QB RB --search-space-version VERSION
    python -m src.tuning.aggregate_results --no-s3 --local-dir ./local-runs
        # for testing without S3 — reads tune_nn_*_results.json files locally.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

from src.tuning import search_protocol  # noqa: E402
from src.tuning.tune_nn_storage import (  # noqa: E402
    resolve_batch_storage_versions,
    s3_key_prefix,
    verify_search_result,
)

ALL_TUNABLE_POSITIONS = ("QB", "RB", "WR", "TE", "K", "DST")


def _download_from_s3(
    bucket: str, positions: list[str], dest_dir: str, search_space_version: str | dict[str, str]
) -> list[str]:
    """Download per-position results.json from S3 into ``dest_dir``.

    Returns the list of local paths actually downloaded (missing positions
    are skipped with a warning, not an error — a single Spot failure
    shouldn't block aggregation of the rest).
    """
    import boto3
    from botocore.exceptions import ClientError

    s3 = boto3.client("s3")
    os.makedirs(dest_dir, exist_ok=True)
    downloaded: list[str] = []
    for pos in positions:
        version = (
            search_space_version[pos]
            if isinstance(search_space_version, dict)
            else search_space_version
        )
        key = f"{s3_key_prefix(pos, version)}/results.json"
        local_path = os.path.join(dest_dir, f"tune_nn_{pos.lower()}_results.json")
        try:
            s3.download_file(bucket, key, local_path)
            downloaded.append(local_path)
            print(f"[aggregate] downloaded s3://{bucket}/{key}")
        except ClientError as e:
            code = e.response.get("Error", {}).get("Code")
            if code in ("404", "NoSuchKey", "NotFound"):
                print(
                    f"[aggregate] WARNING: no results at s3://{bucket}/{key} (job failed or pending)"
                )
                continue
            raise
    return downloaded


def _collect_local_files(local_dir: str, positions: list[str]) -> list[str]:
    """Find tune_nn_{pos}_results.json files in ``local_dir`` for the given positions."""
    found: list[str] = []
    for pos in positions:
        path = os.path.join(local_dir, f"tune_nn_{pos.lower()}_results.json")
        if os.path.exists(path):
            found.append(path)
        else:
            print(f"[aggregate] WARNING: no local file {path}")
    return found


def _merge_results(paths: list[str]) -> dict:
    """Reject misplaced entries and diagnose unreadable files before the coverage check."""
    merged: dict = {}
    for path in paths:
        try:
            with open(path) as f:
                data = json.load(f)
        except json.JSONDecodeError as e:
            print(f"[aggregate] WARNING: skipping {path}: invalid JSON ({e})")
            continue
        if not isinstance(data, dict):
            print(f"[aggregate] WARNING: skipping {path}: top-level is not a dict")
            continue
        pos = os.path.basename(path).removeprefix("tune_nn_").removesuffix("_results.json").upper()
        if set(data) != {pos} or not isinstance(data[pos], dict) or pos in merged:
            raise ValueError(f"Expected exactly one tuning result for {pos} in {path}")
        merged[pos] = data[pos]
    return merged


def _format_markdown_summary(merged: dict) -> str:
    """Markdown table suitable for ``$GITHUB_STEP_SUMMARY``: one row per
    position with best val_loss, trial count, and a compact param fingerprint.
    """
    if not merged:
        return "# Tune NN results\n\n_No per-position results found._\n"

    lines = [
        "# Tune NN results",
        "",
        "| Position | Validation metric | Best value | Trial # | Trials | Elapsed (s) | d_model / n_heads / lr |",
        "|---|---|---|---|---|---|---|",
    ]
    for pos in sorted(merged):
        entry = merged[pos]
        params = entry.get("best_params", {})
        d_model = params.get("attn_d_model", "?")
        n_heads = params.get("attn_n_heads", "?")
        lr = params.get("attn_lr", "?")
        lr_str = f"{lr:.4g}" if isinstance(lr, (int, float)) else lr
        lines.append(
            f"| {pos} "
            f"| {entry.get('objective_metric', 'combined_loss')} "
            f"| {entry.get('best_validation_rmse', entry.get('best_val_loss', 0)):.4f} "
            f"| {entry.get('best_trial', '?')} "
            f"| {entry.get('n_trials', '?')} "
            f"| {entry.get('elapsed_seconds', '?')} "
            f"| {d_model} / {n_heads} / {lr_str} |"
        )
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--positions",
        nargs="+",
        default=list(ALL_TUNABLE_POSITIONS),
        choices=list(ALL_TUNABLE_POSITIONS),
        help=f"Positions to aggregate (default: all {len(ALL_TUNABLE_POSITIONS)} tunable)",
    )
    parser.add_argument(
        "--bucket",
        type=str.strip,
        default=os.environ.get("FF_S3_BUCKET", "").strip() or os.environ.get("S3_BUCKET", ""),
        help="S3 bucket holding the per-position tuning results (default: $FF_S3_BUCKET or $S3_BUCKET)",
    )
    storage = parser.add_mutually_exclusive_group()
    storage.add_argument(
        "--search-space-version",
        help=(
            "Explicit study namespace under tune_nn/. Historical collections require "
            "their original namespace and cannot specify a development origin."
        ),
    )
    storage.add_argument(
        "--batch-cuda-graph",
        help="Collect launch_tune's default per-position namespaces with this graph override.",
    )
    parser.add_argument(
        "--no-s3",
        action="store_true",
        help="Skip S3 download; read tune_nn_*_results.json files from --local-dir.",
    )
    parser.add_argument(
        "--local-dir",
        default=".",
        help="Directory to download into (S3 mode) or read from (--no-s3 mode). Default: cwd.",
    )
    parser.add_argument(
        "--output",
        default="tune_nn_results.json",
        help="Path to write the merged JSON. Default: tune_nn_results.json",
    )
    parser.add_argument(
        "--summary-output",
        default=None,
        help="Optional path to also write the markdown summary (e.g. $GITHUB_STEP_SUMMARY).",
    )
    search_protocol.add_origin_argument(parser)
    parser.set_defaults(origin=None)
    args = parser.parse_args()
    requested = args.origin or os.environ.get("FF_TUNE_ORIGIN")
    version = args.search_space_version
    historical = bool(version and "_dev" not in version and "/" not in version)
    if not version and args.batch_cuda_graph is None and not os.environ.get("FF_TUNE_RUN_ID"):
        version = os.environ.get("TUNE_NN_STORAGE_VERSION")
    tagged = re.search(r"_dev(\d{4})_[0-9a-f]{24}$", version or "")
    if version and not historical and not tagged:
        parser.error("Use a versioned development study or explicitly name a historical namespace")
    if historical and requested:
        parser.error("Cannot request a development origin with a historical namespace")
    origin = search_protocol.validate_origin(
        int(requested or (tagged[1] if tagged else search_protocol.DEFAULT_ORIGIN))
    )
    release = os.environ.get("FF_DATA_RELEASE")
    positions = [p.upper() for p in args.positions]
    expected = dict.fromkeys(positions, version)
    if args.no_s3:
        paths = _collect_local_files(args.local_dir, positions)
    else:
        if not args.bucket:
            parser.error("Set FF_S3_BUCKET or S3_BUCKET or supply --bucket for remote downloads")
        if version:
            versions = version
        elif run := os.environ.get("FF_TUNE_RUN_ID"):
            versions = f"runs/{run}"
        elif release and release != "legacy":
            versions = expected = resolve_batch_storage_versions(
                positions,
                cuda_graph=(args.batch_cuda_graph or "true").strip().lower()
                in {"1", "true", "yes", "on"},
                release=release,
                origin=origin,
            )
        else:
            parser.error("Set FF_TUNE_RUN_ID or FF_DATA_RELEASE, or name a --search-space-version")
        paths = _download_from_s3(args.bucket, positions, args.local_dir, versions)

    merged = _merge_results(paths)
    if set(merged) != set(positions) or len(paths) != len(positions):
        raise ValueError(
            f"Incomplete tuning results: requested {positions}, received {sorted(merged)}"
        )
    for pos, entry in merged.items():
        if historical:
            recorded = entry.get("storage_version", None if args.no_s3 else version)
            if entry.get("search_protocol") is not None or recorded != version:
                raise ValueError("Result does not match the requested historical namespace")
            continue
        release = verify_search_result(
            entry, position=pos, origin=origin, release=release, version=expected[pos]
        )

    # Atomic write so a crash mid-render can't leave a half-written file
    # consumed by downstream tooling.
    tmp = f"{args.output}.tmp"
    with open(tmp, "w") as f:
        json.dump(merged, f, indent=2, default=str)
    os.replace(tmp, args.output)
    print(f"[aggregate] wrote merged JSON to {args.output}")

    summary = _format_markdown_summary(merged)
    print("\n" + summary)
    if args.summary_output:
        with open(args.summary_output, "a") as f:
            f.write(summary)
        print(f"[aggregate] appended markdown summary to {args.summary_output}")

    print("\n==== BEST_PARAMS_JSON_START ====")
    print(json.dumps(merged, indent=2, default=str))
    print("==== BEST_PARAMS_JSON_END ====")


if __name__ == "__main__":
    main()
