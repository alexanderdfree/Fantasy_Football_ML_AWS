"""Launch a shared-harness A/B (src.tuning.ab_harness spec) on AWS Batch GPU Spot.

Runs model A/Bs on the production metric path — g6.xlarge/L4 (g5/A10G
fallback) Spot hosts, FP16 AMP, CUDA graphs autodetect-ON — instead of a
local box. Mirrors [launch_tune.py](launch_tune.py): one Batch job per
position, ``wait_for_jobs`` from ``src.batch.launch``, revisionless quota
math (a six-position A/B uses 24 of the 64 Spot G+VT vCPUs, so it coexists
with a concurrent train fan-out).

Shape (owner-approved 2026-06-11; see docs/adr/0020): each per-position job
rides the ``--mode=tune`` env dispatch (``FF_TUNE_AB_SPEC`` routes
``tune_nn.main`` into [ab_batch.py](ab_batch.py), the #1142 pattern — no
``src/batch/`` edit, no retrain trigger) and runs its variant × seed cells
sequentially in-container with per-cell S3 checkpointing, so a Spot reclaim
resumes instead of restarting. This launcher then collects the per-cell
JSONs and feeds them through the harness's own ``aggregate()`` /
``print_report()`` — same tables, same Ridge-invariance sentinel as a local
run.

Images: ``containerOverrides`` cannot swap a job definition's image, so this
launcher clones the production GPU job definition (``ff-training-job``) into
a separate **``ff-ab-job``** definition with the image re-pointed at
``ff-training:{--image-sha}`` — production job-definition names never point
at branch images. For an **unmerged branch**, first dispatch batch-image.yml
on that branch (``gh workflow run batch-image.yml --ref <branch>``; non-main
builds push only the SHA tag and skip job-definition registration), then run
this launcher with ``--image-sha <branch head SHA>``. A main-SHA image needs
no extra step.

Usage:
    python -m src.tuning.launch_ab --spec src.tuning.ab_example --dry-run
    python -m src.tuning.launch_ab --spec src.tuning.ab_example                # spec grid
    python -m src.tuning.launch_ab --spec ... --positions RB WR --seeds 42 123
    python -m src.tuning.launch_ab --spec ... --image-sha <sha>                # branch image
    python -m src.tuning.launch_ab --spec ... --wait false                     # fire and forget
    python -m src.tuning.launch_ab --spec ... --collect-only --run-id <id>     # re-aggregate

Results land under ``s3://$FF_S3_BUCKET/ab_runs/{run_id}/`` (``run.json``
manifest, ``cells/*.json``, ``summary.json``). Nothing is written to
``models/`` or ``benchmark_history/``.
"""

from __future__ import annotations

import argparse
import copy
import json
import os
import re
import subprocess
import sys
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

from src.batch.launch import (  # noqa: E402
    AWS_REGION,
    JOB_DEFINITION,
    JOB_QUEUE,
    RETRY_STRATEGY,
    WAIT_TIMEOUT_SECONDS,
    data_release_environment,
    launch_bucket,
    pin_data_release,
    submit_positions,
)
from src.scripts.resolve_training_image import resolve_definition  # noqa: E402
from src.tuning.ab_batch import (  # noqa: E402
    DEFAULT_S3_PREFIX,
    ENV_ONLY,
    ENV_RUN_ID,
    ENV_S3_PREFIX,
    ENV_SEEDS,
    ENV_SPEC,
    ENV_STACKED,
    ENV_STACKED_EPOCHS,
    cell_result_key,
)
from src.tuning.ab_harness import aggregate, build_cells, print_report, resolve_spec  # noqa: E402
from src.tuning.development import (  # noqa: E402
    SEASON_ENV,
    development_season,
    recorded_development_split,
    require_split,
)
from src.tuning.launch_tune import check_screen_protocol, wait_for_positions

# Separate job-definition NAME so branch images never become a revision of the
# production ff-training-job (bare-name submissions resolve to the latest
# active revision; see src/batch/launch.py's revision-pinning rationale).
AB_JOB_DEFINITION = os.environ.get("FF_AB_JOB_DEFINITION", "") or "ff-ab-job"
# 3h attempt cap: a 10-cell position slice at ~3-8 min/cell is ~30-80 min;
# the headroom covers a slow Spot start without letting a wedged job pin a
# host all day. Submit-time override — the cloned definition's baked 1800s
# training timeout would kill multi-cell jobs.
DEFAULT_ATTEMPT_TIMEOUT_SECONDS = 10800
# Cost-ceiling sanity guard, the launcher-side analog of retune-nn-batch.yml's
# 100-trial ceiling: 120 cells x ~5 min on g6 Spot is ~$3; past that is
# usually a typo'd --seeds/--positions. Raise consciously via --max-cells.
DEFAULT_MAX_CELLS = 120
# The only tag batch-image.yml pushes is the full lowercase commit SHA. An
# abbreviated or uppercase value would still mint a real ff-ab-job revision
# pointing at a non-existent ff-training:<tag> (and only fail at submit / run
# time), so both entry points that hand the SHA to AWS reject anything else
# before any Batch/ECR call — the consumer-side twin of benchmark-batch.yml's
# dispatch-input validation.
_IMAGE_SHA = re.compile(r"[0-9a-f]{40}")


def _require_full_image_sha(image_sha: str) -> None:
    if not isinstance(image_sha, str) or not _IMAGE_SHA.fullmatch(image_sha):
        raise ValueError(f"image_sha must be the full 40-char lowercase git SHA, got {image_sha!r}")


def _git_head_sha() -> str | None:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True
        )
        return out.stdout.strip() or None
    except (OSError, subprocess.CalledProcessError):
        return None


def _swap_image_tag(image_uri: str, sha: str) -> str:
    """``...amazonaws.com/ff-training:old`` -> ``...amazonaws.com/ff-training:{sha}``."""
    base, _, _ = image_uri.partition("@")[0].rpartition(":")
    if not base:
        raise ValueError(f"job-definition image has no tag to swap: {image_uri!r}")
    return f"{base}:{sha}"


def _describe_latest_active(batch, name: str) -> dict | None:
    resp = batch.describe_job_definitions(jobDefinitionName=name, status="ACTIVE", maxResults=1)
    defs = resp.get("jobDefinitions") or []
    return defs[0] if defs else None


def resolve_job_definition(image_sha: str, batch_client, *, image_digest: str | None = None) -> str:
    """Return ``ff-ab-job:{revision}`` whose image is ``ff-training:{image_sha}``.

    Clones the production GPU job definition (resource requirements, env caps,
    role ARNs) with only the image tag swapped, registering a new ``ff-ab-job``
    revision when the latest active one doesn't already point at that image.
    Mirrors batch-image.yml's jq re-registration, minus the baked training
    ``timeout`` — A/B jobs set their attempt timeout at submit time.
    ``image_sha`` must be the full 40-char lowercase SHA (``ValueError``
    otherwise, raised before any Batch call).
    """
    _require_full_image_sha(image_sha)
    template = _describe_latest_active(batch_client, JOB_DEFINITION)
    if template is None:
        raise RuntimeError(f"no ACTIVE {JOB_DEFINITION} job definition to clone")
    desired_image = _swap_image_tag(template["containerProperties"]["image"], image_sha)
    if image_digest is not None:
        if not re.fullmatch(r"sha256:[0-9a-f]{64}", image_digest):
            raise ValueError("Image digest must be a complete sha256 digest")
        desired_image += f"@{image_digest}"

    existing = _describe_latest_active(batch_client, AB_JOB_DEFINITION)
    if existing is not None and existing["containerProperties"].get("image") == desired_image:
        resolved = f"{AB_JOB_DEFINITION}:{existing['revision']}"
        print(f"[ab] reusing job definition {resolved} (image already {desired_image})")
        return resolved

    container = copy.deepcopy(template["containerProperties"])
    container["image"] = desired_image
    register_kwargs = {
        "jobDefinitionName": AB_JOB_DEFINITION,
        "type": template["type"],
        "containerProperties": container,
        "retryStrategy": RETRY_STRATEGY,
    }
    for key in ("platformCapabilities", "propagateTags", "tags"):
        value = template.get(key)
        if value:
            register_kwargs[key] = value
    revision = batch_client.register_job_definition(**register_kwargs)["revision"]
    resolved = f"{AB_JOB_DEFINITION}:{revision}"
    print(f"[ab] registered {resolved} -> {desired_image}")
    return resolved


def check_image_exists(image_sha: str, ecr_client) -> bool | None:
    """True/False when ECR answers; None when we can't check (e.g. no
    ecr:DescribeImages permission) — the caller degrades to a warning.
    ``image_sha`` must be the full 40-char lowercase SHA (``ValueError``
    otherwise, raised before any ECR call)."""
    _require_full_image_sha(image_sha)
    try:
        ecr_client.describe_images(repositoryName="ff-training", imageIds=[{"imageTag": image_sha}])
        return True
    except ecr_client.exceptions.ImageNotFoundException:
        return False
    except Exception as e:  # noqa: BLE001 — permission/transport issues: can't check
        print(f"[ab] WARNING: could not verify image tag {image_sha} in ECR: {e!r}")
        return None


def submit_ab_job(
    position: str,
    *,
    spec_dotted: str,
    run_id: str,
    s3_prefix: str,
    job_definition: str,
    image_sha: str,
    seeds: list[int] | None,
    only: list[str] | None,
    data_prefix: str = "data",
    cuda_graph: str = "auto",
    feature_cache: bool = False,
    stacked: bool = False,
    stacked_epochs: int = 30,
    extra_env: dict[str, str] | None = None,
    attempt_timeout: int = DEFAULT_ATTEMPT_TIMEOUT_SECONDS,
    batch_client=None,
) -> tuple[str, str]:
    """Submit one per-position A/B job. Returns (position, job_id).

    ``stacked=True`` forwards FF_AB_STACKED so the in-container runner trains
    each variant's seeds as ONE vmap ensemble (owner-sanctioned opt-in; see
    ab_harness --stacked-seeds). Per-seed result keys are unchanged, so the
    collector works as-is; compare stacked runs only against stacked runs.

    ``extra_env`` forwards arbitrary KEY=VALUE container env vars (``--env``),
    e.g. the ``FF_SUBSCREEN_FAMILY`` a parametrized spec reads at import. They
    are appended last so they never silently clobber a managed var above.
    """
    options = {ENV_SPEC: spec_dotted, ENV_RUN_ID: run_id, ENV_S3_PREFIX: s3_prefix}
    if seeds:
        options[ENV_SEEDS] = ",".join(map(str, seeds))
    if only:
        options[ENV_ONLY] = ",".join(only)
    if feature_cache:
        options["FF_FEATURE_CACHE_DISABLE"] = "0"
    if stacked:
        options[ENV_STACKED] = "1"
        options[ENV_STACKED_EPOCHS] = str(int(stacked_epochs))
    return submit_experiment(
        position,
        "ab",
        options,
        job_definition,
        image_sha,
        cuda_graph,
        attempt_timeout,
        batch_client,
        data_prefix=data_prefix,
        extra_env=extra_env,
    )


def submit_experiment(
    position,
    kind,
    options,
    job_definition,
    image_sha,
    cuda_graph,
    attempt_timeout,
    batch_client,
    *,
    data_prefix="data",
    extra_env=None,
):
    """Submit a single pinned position job for either experiment launcher."""
    import boto3

    bucket = launch_bucket()
    batch = batch_client or boto3.client("batch", region_name=AWS_REGION)
    env = {
        "S3_BUCKET": bucket,
        SEASON_ENV: str(development_season()),
        "S3_DATA_PREFIX": data_prefix,
        "FF_DEVICE": "cuda",
        "FF_TRAIN_GIT_SHA": image_sha,
        "LOG_EVERY": "20",
        **options,
    }
    env.update({item["name"]: item["value"] for item in data_release_environment()})
    if cuda_graph != "auto":
        env["FF_CUDA_GRAPH"] = "1" if cuda_graph == "true" else "0"
    for key, value in (extra_env or {}).items():
        if key in env:
            raise ValueError(f"--env {key} collides with a managed A/B env var; remove it")
        env[key] = value
    response = batch.submit_job(
        jobName=f"ff-{kind}-{position.lower()}-{int(time.time())}-{uuid.uuid4().hex[:6]}",
        jobQueue=JOB_QUEUE,
        jobDefinition=job_definition,
        retryStrategy=RETRY_STRATEGY,
        timeout={"attemptDurationSeconds": int(attempt_timeout)},
        containerOverrides={
            "command": ["--position", position, "--mode", "tune"],
            "environment": [{"name": key, "value": value} for key, value in env.items()],
        },
    )
    job_id = response["jobId"]
    print(f"[{position}] Submitted {kind} job {job_id} (definition: {job_definition})")
    return position, job_id


def _run_prefix(s3_prefix: str, run_id: str) -> str:
    return f"{s3_prefix.strip('/')}/{run_id}"


def write_run_manifest(s3, *, bucket: str, s3_prefix: str, run_id: str, manifest: dict) -> str:
    key = f"{_run_prefix(s3_prefix, run_id)}/run.json"
    s3.put_object(
        Bucket=bucket,
        Key=key,
        Body=json.dumps(manifest, indent=2).encode(),
        ContentType="application/json",
    )
    return key


def load_run_manifest(s3, *, bucket: str, s3_prefix: str, run_id: str) -> dict | None:
    key = f"{_run_prefix(s3_prefix, run_id)}/run.json"
    try:
        obj = s3.get_object(Bucket=bucket, Key=key)
    except Exception:  # noqa: BLE001 — missing manifest degrades to CLI args
        return None
    return json.loads(obj["Body"].read())


def _recorded_splits(spec, manifest: dict) -> dict:
    """Validate every variant's role and retain historical per-arm origins."""
    splits = manifest.get("evaluation_splits")
    if not isinstance(splits, dict) or splits.keys() != spec.variants.keys():
        raise ValueError("Recorded evaluation splits do not match the requested A/B variants")
    development_years = set()
    for name, variant in spec.variants.items():
        if variant.retrospective_origin is None:
            development_years.add(recorded_development_split(splits[name])["season"])
        elif splits[name] != variant.evaluation_split():
            raise ValueError(f"Recorded retrospective split does not match variant {name}")
    if len(development_years) > 1:
        raise ValueError("A/B variants cannot combine different development origins")
    return splits


def collect_results(
    spec,
    *,
    bucket: str,
    s3_prefix: str,
    run_id: str,
    s3_client,
    max_workers: int = 10,
    expected_splits: dict | None = None,
) -> list[dict]:
    results = fetch_cells(
        build_cells(spec),
        bucket=bucket,
        s3_prefix=s3_prefix,
        run_id=run_id,
        s3_client=s3_client,
        max_workers=max_workers,
    )
    for result in results:
        if result.get("ok"):
            variant = result["variant"]
            expected = (
                expected_splits[variant]
                if expected_splits is not None
                else spec.variants[variant].evaluation_split()
            )
            require_split(result, expected=expected)
    return results


def fetch_cells(cells, *, bucket, s3_prefix, run_id, s3_client, max_workers=10):
    """Download every expected cell JSON; a missing one becomes a not-ok row so
    ``aggregate`` surfaces it instead of silently shrinking the grid.

    One GET per cell is pure network latency, so the grid is fetched through a
    thread pool (boto3 clients are thread-safe for API calls). A multi-family Stage-2
    report is ~2000 cells: serial collection was ~10 min of round-trips; the pool cuts
    it to seconds. ``pool.map`` preserves cell order, and ``aggregate`` /
    ``position_effects`` key by the cell fields regardless. The default ``max_workers``
    matches boto3's default ``max_pool_connections`` (10) so a stock client never warns
    on a full pool; a big collect should pass a wider-pool client AND a matching
    ``max_workers`` (see ``feature_selection_stage2.collect_effects``, which uses 32)."""

    def _fetch(cell) -> dict:
        key = cell_result_key(s3_prefix, run_id, cell.key)
        try:
            obj = s3_client.get_object(Bucket=bucket, Key=key)
            row = json.loads(obj["Body"].read())
            if (row["position"], row["variant"], row["seed"]) != (
                cell.position,
                cell.variant,
                cell.seed,
            ):
                raise ValueError("Experiment result does not match the requested cell")
            return row
        except Exception as e:  # noqa: BLE001 — record the gap, keep collecting
            return {
                "position": cell.position,
                "variant": cell.variant,
                "seed": cell.seed,
                "label": cell.variant,
                "ok": False,
                "metrics": {},
                "ridge_mae": None,
                "error": f"no result at s3://{bucket}/{key} ({type(e).__name__})",
            }

    if not cells:
        return []
    workers = max(1, min(max_workers, len(cells)))
    if workers == 1:
        return [_fetch(c) for c in cells]
    with ThreadPoolExecutor(max_workers=workers) as pool:
        return list(pool.map(_fetch, cells))


def _print_plan(spec, *, args, run_id: str, image_sha: str, cells: int) -> None:
    bucket = launch_bucket(required=False)
    print("DRY RUN — no AWS calls will be made.")
    print(f"  region:        {AWS_REGION}")
    print(f"  bucket:        {bucket}")
    print(f"  data prefix:   {args.data_prefix}")
    print(f"  queue:         {JOB_QUEUE}")
    print(
        f"  job def:       {AB_JOB_DEFINITION} (cloned from {JOB_DEFINITION}, image ff-training:{image_sha})"
    )
    print(f"  spec:          {spec.dotted}  baseline={spec.baseline}")
    print(f"  split:         {spec.variants[spec.baseline].evaluation_split()}")
    print(f"  variants:      {list(spec.variants)}")
    print(f"  positions:     {spec.positions}")
    print(f"  seeds:         {spec.seeds}")
    print(
        f"  cells:         {cells} ({len(spec.variants)} variants x {len(spec.seeds)} seeds per position)"
    )
    print(f"  run id:        {run_id}")
    print(f"  results:       s3://{bucket}/{_run_prefix(args.s3_prefix, run_id)}/")
    print(f"  cuda graph:    {args.cuda_graph} (auto = production graphed path on sm_80+)")
    print(f"  attempt cap:   {args.attempt_timeout}s")
    print("  jobs:")
    for pos in spec.positions:
        n = len(spec.variants) * len(spec.seeds)
        print(f"    - {pos:<4} -> {n} sequential cells, command --position {pos} --mode tune")


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Launch a shared-harness A/B on AWS Batch GPU Spot")
    p.add_argument(
        "--spec", required=True, help="Dotted A/B spec module (e.g. src.tuning.ab_example)"
    )
    p.add_argument("--positions", nargs="+", help="Override the spec's POSITIONS")
    p.add_argument(
        "--data-prefix",
        default="data",
        help="S3 prefix containing train/val/test.parquet; use a separate prefix for data-change validation",
    )
    p.add_argument("--seeds", type=int, nargs="+", help="Override the spec's SEEDS")
    p.add_argument("--fresh", action="store_true", help="Require fresh fits for every A/B cell")
    p.add_argument(
        "--only",
        nargs="+",
        action="extend",
        help="Run only these variant names (baseline always kept); repeat --only=NAME for names starting with '-'.",
    )
    p.add_argument(
        "--image-sha",
        default=None,
        help="ff-training image tag to run (default: local git HEAD). For an "
        "unmerged branch, dispatch batch-image.yml on that branch first.",
    )
    p.add_argument("--image-digest", help="Pin exact ECR bytes as well as the source SHA tag")
    p.add_argument(
        "--run-id",
        default=None,
        help="Run namespace under the S3 prefix (default: {spec}-{utc}-{sha7})",
    )
    p.add_argument("--s3-prefix", default=DEFAULT_S3_PREFIX, help=f"(default: {DEFAULT_S3_PREFIX})")
    p.add_argument(
        "--cuda-graph",
        choices=["auto", "true", "false"],
        default="auto",
        help="auto (default) leaves the container's sm_80+ autodetect ON — the "
        "production graphed metric path; false forces the eager path for a "
        "bit-comparable A/B.",
    )
    p.add_argument(
        "--stacked-seeds",
        action="store_true",
        help=(
            "Train each (position, variant)'s seeds as ONE vmap ensemble in-container "
            "(QB/RB/WR/TE stack; others run eager cells). Compare stacked runs only "
            "against stacked runs."
        ),
    )
    p.add_argument(
        "--stacked-epochs",
        type=int,
        default=30,
        help="Fixed epochs for stacked attention training (default 30)",
    )
    p.add_argument(
        "--feature-cache",
        action="store_true",
        help="Re-enable the in-container feature cache (off by default for A/B "
        "correctness — see ab_harness).",
    )
    p.add_argument(
        "--env",
        action="append",
        default=None,
        metavar="KEY=VALUE",
        help="Extra container env var (repeatable), e.g. --env FF_SUBSCREEN_FAMILY=rolling "
        "for a parametrized spec. Cannot override a managed A/B var.",
    )
    p.add_argument(
        "--attempt-timeout",
        type=int,
        default=DEFAULT_ATTEMPT_TIMEOUT_SECONDS,
        help=f"AWS Batch attemptDurationSeconds per position job (default {DEFAULT_ATTEMPT_TIMEOUT_SECONDS})",
    )
    p.add_argument(
        "--max-cells",
        type=int,
        default=DEFAULT_MAX_CELLS,
        help=f"Refuse grids larger than this (cost guard, default {DEFAULT_MAX_CELLS})",
    )
    p.add_argument("--wait", default="true", help="Wait for jobs + aggregate (true/false)")
    p.add_argument(
        "--wait-timeout",
        type=int,
        default=None,
        help=f"Override wait timeout in seconds (default: {WAIT_TIMEOUT_SECONDS})",
    )
    p.add_argument(
        "--skip-image-check",
        action="store_true",
        help="Skip the ECR image-existence preflight (e.g. no ecr:DescribeImages)",
    )
    p.add_argument(
        "--collect-only",
        action="store_true",
        help="Skip submission; collect + aggregate an existing --run-id from S3",
    )
    p.add_argument("--dry-run", action="store_true", help="Print the plan, touch nothing")
    return p


def _default_run_id(spec_dotted: str, image_sha: str) -> str:
    short = spec_dotted.rsplit(".", 1)[-1]
    ts = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    return f"{short}-{ts}-{image_sha[:7]}"


def _aggregate_and_report(
    spec, results, *, s3, run_id: str, s3_prefix: str, expected_splits=None
) -> int:
    agg = aggregate(spec, results)
    if expected_splits is not None:
        agg["evaluation_splits"] = expected_splits
    print_report(spec, agg, jobs=len(spec.positions))
    bucket = launch_bucket()
    summary_key = f"{_run_prefix(s3_prefix, run_id)}/summary.json"
    try:
        s3.put_object(
            Bucket=bucket,
            Key=summary_key,
            Body=json.dumps(agg, indent=2, default=str).encode(),
            ContentType="application/json",
        )
        print(f"[ab] summary -> s3://{bucket}/{summary_key}")
    except Exception as e:  # noqa: BLE001 — the printed report is the deliverable
        print(f"[ab] WARNING: summary upload failed: {e!r}")
    return len(agg["failed"])


def _parse_env_pairs(pairs: list[str] | None) -> dict[str, str]:
    """Parse repeated ``--env KEY=VALUE`` into a dict (value may contain ``=``)."""
    out: dict[str, str] = {}
    for item in pairs or []:
        if "=" not in item:
            raise SystemExit(f"--env expects KEY=VALUE, got {item!r}")
        key, _, value = item.partition("=")
        if not key:
            raise SystemExit(f"--env expects a non-empty KEY, got {item!r}")
        out[key] = value
    return out


def main() -> None:
    args = _build_parser().parse_args()
    extra_env = _parse_env_pairs(args.env)
    if SEASON_ENV in extra_env:
        raise SystemExit(f"Set {SEASON_ENV} on the launcher process, which forwards it to Batch")
    if args.fresh:
        extra_env["FF_FRESH"] = "1"
    wait = args.wait.lower() == "true"
    wait_timeout = args.wait_timeout if args.wait_timeout is not None else WAIT_TIMEOUT_SECONDS

    import boto3

    bucket = launch_bucket(required=not args.dry_run)
    s3 = None
    manifest = None
    if args.collect_only:
        if not args.run_id:
            raise SystemExit("--collect-only requires --run-id")
        if not args.dry_run:
            s3 = boto3.client("s3", region_name=AWS_REGION)
            # The manifest is authoritative for the grid (the submitting
            # invocation may have used different overrides than this one).
            manifest = load_run_manifest(
                s3, bucket=bucket, s3_prefix=args.s3_prefix, run_id=args.run_id
            )
        if manifest:
            args.spec = manifest["spec"]
            args.positions = manifest.get("positions") or args.positions
            args.seeds = manifest.get("seeds") or args.seeds
            args.only = manifest.get("only") or args.only

    image_sha = args.image_sha or _git_head_sha()
    # Collect-only never submits, so it doesn't need a resolvable image (it
    # always has --run-id, so the image-derived default run id is unused too).
    if not image_sha and not args.collect_only:
        raise SystemExit("--image-sha is required when git HEAD cannot be resolved")

    spec = resolve_spec(args.spec, positions=args.positions, seeds=args.seeds, only=args.only)
    if args.stacked_seeds and not spec.supports_stacked:
        raise SystemExit(f"{spec.name} does not support stacked execution")
    cells = build_cells(spec)
    if len(cells) > args.max_cells:
        raise SystemExit(
            f"grid is {len(cells)} cells, over the --max-cells {args.max_cells} cost guard "
            "(typo'd --seeds/--positions? raise --max-cells consciously if intended)"
        )
    run_id = args.run_id or _default_run_id(spec.dotted, image_sha)

    if args.dry_run:
        _print_plan(spec, args=args, run_id=run_id, image_sha=image_sha, cells=len(cells))
        return

    if args.collect_only:
        expected_splits = _recorded_splits(spec, manifest) if manifest is not None else None
        results = collect_results(
            spec,
            bucket=bucket,
            s3_prefix=args.s3_prefix,
            run_id=run_id,
            s3_client=s3,
            expected_splits=expected_splits,
        )
        n_failed = _aggregate_and_report(
            spec,
            results,
            s3=s3,
            run_id=run_id,
            s3_prefix=args.s3_prefix,
            expected_splits=expected_splits,
        )
        sys.exit(1 if n_failed else 0)

    batch = boto3.client("batch", region_name=AWS_REGION)
    s3 = boto3.client("s3", region_name=AWS_REGION)

    if not args.skip_image_check:
        exists = check_image_exists(image_sha, boto3.client("ecr", region_name=AWS_REGION))
        if exists is False:
            raise SystemExit(
                f"image ff-training:{image_sha} not in ECR. For an unmerged branch, build it "
                f"first: gh workflow run batch-image.yml --ref <branch> (then re-run; non-main "
                "builds push only the SHA tag). --skip-image-check bypasses this preflight."
            )

    if args.image_digest:
        from src.scripts.resolve_training_image import resolve_ec2

        selected = resolve_ec2(boto3.client("ecr", region_name=AWS_REGION), image_sha)
        if selected["image_uri"].partition("@")[2] != args.image_digest:
            raise RuntimeError("ECR source tag no longer matches the requested image digest")
    job_definition = (
        resolve_job_definition(image_sha, batch, image_digest=args.image_digest)
        if args.image_digest
        else resolve_job_definition(image_sha, batch)
    )
    binding = resolve_definition(batch, job_definition)
    if binding["image_sha"] != image_sha:
        raise RuntimeError("Resolved A/B job image differs from the requested source SHA")
    job_definition = binding["job_definition"]
    check_screen_protocol(binding["image_sha"])
    pin_data_release(s3, prefix=args.data_prefix, source_ref=binding["image_sha"])

    print(f"Submitting {len(spec.positions)} A/B jobs (run_id={run_id}): {spec.positions}")
    job_ids, submit_failures = submit_positions(
        spec.positions,
        submit_ab_job,
        spec_dotted=spec.dotted,
        run_id=run_id,
        s3_prefix=args.s3_prefix,
        job_definition=job_definition,
        image_sha=image_sha,
        seeds=args.seeds,
        only=args.only,
        data_prefix=args.data_prefix,
        cuda_graph=args.cuda_graph,
        feature_cache=args.feature_cache,
        stacked=args.stacked_seeds,
        stacked_epochs=args.stacked_epochs,
        extra_env=extra_env,
        attempt_timeout=args.attempt_timeout,
        batch_client=batch,
    )

    write_run_manifest(
        s3,
        bucket=bucket,
        s3_prefix=args.s3_prefix,
        run_id=run_id,
        manifest={
            "schema_version": 1,
            "spec": spec.dotted,
            "evaluation_splits": {name: v.evaluation_split() for name, v in spec.variants.items()},
            "positions": spec.positions,
            "seeds": args.seeds,
            "only": args.only,
            "variants": list(spec.variants),
            "baseline": spec.baseline,
            "image_sha": image_sha,
            "image_digest": args.image_digest,
            "data_prefix": args.data_prefix,
            "job_definition": job_definition,
            "cuda_graph": args.cuda_graph,
            "extra_env": extra_env or None,
            "jobs": job_ids,
            "created_at": datetime.now(UTC).isoformat(),
        },
    )

    if not wait:
        print("\nJobs submitted. Collect later with:")
        print(
            f"  python -m src.tuning.launch_ab --spec {spec.dotted} --collect-only --run-id {run_id}"
        )
        if submit_failures:
            print(f"ERROR: {len(submit_failures)} positions failed to submit: {submit_failures}")
            sys.exit(1)
        return

    succeeded = wait_for_positions(job_ids, wait_timeout, batch)

    # Collect whatever made it to S3 — per-cell checkpointing means a FAILED
    # position can still contribute completed cells, and missing cells show
    # up as not-ok rows in the report rather than vanishing.
    results = collect_results(
        spec, bucket=bucket, s3_prefix=args.s3_prefix, run_id=run_id, s3_client=s3
    )
    n_failed_cells = _aggregate_and_report(
        spec, results, s3=s3, run_id=run_id, s3_prefix=args.s3_prefix
    )

    print("\nAll done.")
    if submit_failures or len(succeeded) != len(spec.positions) or n_failed_cells:
        sys.exit(1)


if __name__ == "__main__":
    main()
