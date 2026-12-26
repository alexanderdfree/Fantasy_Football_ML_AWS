"""Paired, eager training-window experiments with a frozen confirmation phase.

See SETUP.md for the smoke, development, freeze, confirmation and forward
commands. The runner never publishes weights or authorizes a promotion.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import replace
from itertools import product
from pathlib import Path

from src.config import (
    CONFIRMATION_SEASONS,
    DEVELOPMENT_SEASONS,
    POSITIONS,
    TEST_SEASONS,
    TRAIN_SEASONS,
    VAL_SEASONS,
)
from src.contracts.api import SERVED_MODEL
from src.data.release import (
    SEAL_NAME,
    _input_files,
    _record,
    data_producer_hashes,
    producer_fingerprint,
    require_cached_sources,
)
from src.prediction.bundle import atomic_json, digest, file_digest, source_identity
from src.training.context import RunContext, current_context, use_context
from src.tuning.ablation_runner import AblationJob, resolve_max_workers, run_grid

VARIANTS = ("baseline", "refit", "refit6")
SEEDS = (42, 123, 7)


def _policy(positions, seeds):
    """Verify the source data once per launch and bind it across phases."""
    context = RunContext.defaults()
    manifest = json.loads((context.splits_dir / SEAL_NAME).read_text())
    root = Path(__file__).resolve().parents[2]
    expected = producer_fingerprint(data_producer_hashes(root))
    if manifest["data_producer_sha256"] != expected:
        raise ValueError("Rebuild or hydrate data from this producer before running the campaign")
    files = _input_files(context.raw_root, context.splits_dir)
    if {name: _record(path) for name, path in files.items()} != manifest["files"]:
        raise ValueError("Campaign data differs from the sealed release")
    code = {pos: source_identity(pos) for pos in positions}
    for name in ("config.py", "contracts/api.py", "tuning/season_campaign.py", "evaluation"):
        path = root / "src" / name
        for source in path.glob("*.py") if path.is_dir() else [path]:
            code[str(source.relative_to(root))] = file_digest(source)
    return {
        "code_id": digest(code),
        "data_id": digest(manifest["files"]),
        "positions": positions,
        "seeds": seeds,
        "development": DEVELOPMENT_SEASONS,
        "confirmation": CONFIRMATION_SEASONS,
        "served_models": {pos: SERVED_MODEL[pos] for pos in positions},
        "primary": "equal_season_ppr_rmse",
        "execution": context.metadata()["overrides"],
        "variants": list(VARIANTS),
    }


def _inputs(position, year, *, forward=False):
    """Only read shared partitions needed for this origin, retaining prior context."""
    import pandas as pd

    from src.data.split import origin_seasons, read_split, rolling_origin_folds
    from src.shared.registry import get_config

    cfg = get_config(position).copy()
    fit, validation, _ = origin_seasons(year, position=position)
    if position in ("K", "DST"):
        from src.shared.position_data import native_frame_and_config

        full, cfg = native_frame_and_config(position, cfg, through=year - int(forward))
    else:
        splits = current_context().splits_dir
        partitions = {"train": TRAIN_SEASONS, "val": VAL_SEASONS, "test": TEST_SEASONS}
        full = pd.concat(
            [
                read_split(str(splits / f"{name}.parquet"))
                for name, years in partitions.items()
                if min(years) <= year - int(forward)
            ],
            ignore_index=True,
        )
    full = full.loc[full.season_type.eq("REG") & full.season.le(year - int(forward))]
    if forward:
        return cfg, full[full.season.isin(fit)], full[full.season.isin(validation)], None
    _, train, val, test = rolling_origin_folds(full, test_seasons=[year], min_train_season=fit[0])[
        0
    ]
    if set(train.season) != set(fit) or val.empty or test.empty:
        raise ValueError(f"Incomplete {position} origin for {year}")
    return cfg, train, val, test


def _score_record(job, result):
    from src.shared.comparison_scoring import comparison_model_totals
    from src.shared.evaluation_cohorts import regular_season_rows

    model = SERVED_MODEL[job.position]
    frame = regular_season_rows(result["test_df"])
    scored = comparison_model_totals(frame.dropna(subset=["actual_projected_total"]), job.position)
    pred = f"pred_{model}_total"
    selected = scored[["player_id", "season", "week", "actual_projected_total", pred]].rename(
        columns={"actual_projected_total": "actual", pred: "prediction"}
    )
    if selected.empty or selected["prediction"].isna().any():
        raise ValueError("No complete served-model predictions for the scored population")
    execution = dict(result["execution"])
    execution.pop("run_id")
    return {
        "position": job.position,
        "seed": job.seed,
        "season": job.metadata["season"],
        "variant": job.variant,
        "model": model,
        "rows": selected.to_dict("records"),
        "cohorts": result["cohorts"],
        "unavailable_actuals": len(frame) - len(scored),
        "prepared_data_id": result["data_id"],
        "refit": {k: v for k, v in result.get("refit", {}).items() if k != "output_dir"},
        "provenance": {**job.metadata["provenance"], "execution": execution},
    }


def _fit(job):
    from src.shared.pipeline import run_pipeline
    from src.training.refit import run_refit

    context = replace(current_context(), raw_root=Path(job.metadata["raw_root"]))
    forward = job.metadata["phase"] == "forward"
    # The grid owns temporary per-cell outputs. Only prospective weights survive.
    if forward:
        context = replace(context, output_root=Path(job.metadata["output"]))
    else:
        context = replace(context, report_sink=None, artifact_sink=None)
    with use_context(context), require_cached_sources(context.raw_root):
        cfg, train, val, score = _inputs(job.position, job.metadata["season"], forward=forward)
        args = (job.position, cfg, train, val, score, job.seed)
        if job.variant == "baseline":
            result = run_pipeline(*args, context=context)
        else:
            result = run_refit(
                *args, context=context, window=6 if job.variant == "refit6" else None
            )
    if forward:
        if not result["model_bundle_ids"]:
            raise ValueError("Forward fit did not save model bundles")
        return {
            "metrics": {
                "position": job.position,
                "refit": result["refit"],
                "bundles": result["model_bundle_ids"],
            }
        }
    return {"metrics": _score_record(job, result)}


def _axes(phase, positions, seeds, candidate):
    if phase == "smoke":
        return positions[:1], DEVELOPMENT_SEASONS[:1], seeds[:1], ["refit6"]
    if phase == "forward":
        return positions, [max(TEST_SEASONS) + 1], seeds[:1], [candidate]
    if phase == "confirmation":
        return positions, CONFIRMATION_SEASONS, seeds, ["baseline", candidate]
    return positions, DEVELOPMENT_SEASONS, seeds, list(VARIANTS)


def _verified_report(path, policy):
    report = json.loads(path.read_text())
    if (
        report.get("phase") != path.stem
        or report.get("policy") != policy
        or report.get("complete") is not True
    ):
        raise ValueError(f"Missing complete results for this policy in {path}")
    return report


def _freeze(out, policy, candidate):
    report = _verified_report(out / "development.json", policy)
    frozen = {"policy": policy, "candidate": candidate, "development_id": digest(report)}
    path = out / "frozen.json"
    # One decision per experiment. Never replace it after viewing confirmation.
    with path.open("x") as stream:
        json.dump(frozen, stream, sort_keys=True, allow_nan=False)
    print(f"Frozen {candidate} for retrospective confirmation: {digest(frozen)}")


def _verify_freeze(out, policy, expected_id):
    frozen = json.loads((out / "frozen.json").read_text())
    if (
        digest(frozen) != expected_id
        or frozen["policy"] != policy
        or frozen["candidate"] not in VARIANTS[1:]
        or digest(_verified_report(out / "development.json", policy)) != frozen["development_id"]
    ):
        raise ValueError("Frozen candidate, development evidence, code or data changed")
    return frozen["candidate"]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "phase", choices=("smoke", "development", "freeze", "confirmation", "forward")
    )
    parser.add_argument("--positions", nargs="+", choices=POSITIONS, default=POSITIONS)
    parser.add_argument("--seeds", type=int, nargs="+", default=list(SEEDS))
    parser.add_argument("--candidate", choices=VARIANTS[1:])
    parser.add_argument("--frozen-id")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--jobs", default="auto")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)
    if len(set(args.seeds)) != len(args.seeds) or len(set(args.positions)) != len(args.positions):
        parser.error("Duplicate seeds or positions")
    if (args.phase == "freeze") != bool(args.candidate):
        parser.error("Select --candidate only when freezing a development decision")
    if (args.phase in ("confirmation", "forward")) != bool(args.frozen_id):
        parser.error("Confirmation and forward runs require --frozen-id")
    out = args.output.resolve()
    if args.dry_run and args.phase in ("smoke", "development"):
        axes = _axes(args.phase, args.positions, args.seeds, None)
        print(json.dumps({"phase": args.phase, "cells": len(list(product(*axes))), "axes": axes}))
        return
    policy = _policy(args.positions, args.seeds)
    if args.phase == "freeze":
        if args.dry_run:
            _verified_report(out / "development.json", policy)
            return
        return _freeze(out, policy, args.candidate)
    candidate = _verify_freeze(out, policy, args.frozen_id) if args.frozen_id else None
    if args.phase == "forward":
        confirmation = _verified_report(out / "confirmation.json", policy)
        if confirmation["frozen_id"] != args.frozen_id:
            raise ValueError("Confirmation was for another frozen candidate")
    if args.phase == "development":
        _verified_report(out / "smoke.json", policy)
        if (out / "frozen.json").exists():
            raise ValueError("Use a fresh output directory for a new development run")
    positions, years, seeds, variants = _axes(args.phase, args.positions, args.seeds, candidate)
    from src.shared.evaluation_cohorts import reference_coverage

    coverage = (
        {}
        if args.phase == "forward"
        else {
            f"{pos}-{year}": reference_coverage(pos, year)
            for pos, year in product(positions, years)
        }
    )
    provenance = {
        "code_id": policy["code_id"],
        "data_id": policy["data_id"],
        "policy_id": args.frozen_id or digest(policy),
    }
    jobs = [
        AblationJob(
            pos,
            seed,
            variant,
            _fit,
            {},
            {
                "phase": args.phase,
                "season": year,
                "output": str(out),
                "provenance": provenance,
                "raw_root": str(RunContext.defaults().raw_root),
            },
            context_aware=True,
        )
        for pos, year, seed, variant in product(positions, years, seeds, variants)
    ]
    print(json.dumps({"phase": args.phase, "cells": len(jobs), "reference_coverage": coverage}))
    if args.dry_run:
        return
    destination = out / f"{args.phase}.json"
    if destination.exists():
        raise FileExistsError(f"Refusing to replace {destination}")
    results = run_grid(
        jobs,
        max_workers=resolve_max_workers(args.jobs, job_count=len(jobs)),
        log_dir=str(out / "logs" / args.phase),
        progress=True,
    )
    if errors := [r.error for r in results if r.error]:
        raise RuntimeError(f"{len(errors)} failed jobs. First error: {errors[0]}")
    if _policy(args.positions, args.seeds) != policy:
        raise ValueError("Campaign inputs changed during execution")
    records = [r.metrics for r in results]
    if args.phase == "forward":
        summary = {"complete": len(records) == len(jobs), "artifacts": records}
    else:
        from src.evaluation.season_comparison import summarize_comparison

        summary = summarize_comparison(
            records,
            seeds=seeds,
            seasons=years,
            positions=positions,
            variants=variants if args.phase != "smoke" else ["baseline", "refit6"],
        )
        if args.phase == "smoke":
            # A smoke validates execution and row schema, never a paired comparison.
            summary = {"complete": len(records) == 1, "rows": len(records[0]["rows"])}
        for record in records:
            key = "{position}-{season}-{variant}-{seed}".format(**record)
            atomic_json(out / "cells" / args.phase / f"{key}.json", record)
    if not summary["complete"]:
        raise RuntimeError("Incomplete grid")
    atomic_json(
        destination,
        {
            "phase": args.phase,
            "policy": policy,
            "frozen_id": args.frozen_id,
            "reference_coverage": coverage,
            **summary,
        },
    )
    print(destination)


if __name__ == "__main__":
    main()
