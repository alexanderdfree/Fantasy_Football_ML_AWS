"""Read-only correctness/compatibility collector; metric changes never veto it.

Reuse the existing hash-checked archive, independent raw-input truth builder,
checkpoint rescoring and paired-control verifier. No fitting or publication.
"""

from __future__ import annotations

import argparse
import io
import json
import os
import re
from copy import deepcopy
from pathlib import Path
from statistics import mean, stdev

import numpy as np

from src.analysis import audit_development_report as audit
from src.shared.evaluation_cohorts import (
    PRIOR_IMPORTANCE_COLUMN,
    PRIOR_RANK_COLUMN,
    _identity,
    depth_chart_starters,
    elite_selection,
    prior_season_standings,
    regular_season_rows,
)
from src.shared.registry import position_config
from src.tuning.development import development_season, require_split

POSITIONS = ("QB", "RB", "WR", "TE", "K", "DST")
AFFECTED = ("RB", "WR", "TE")
ORIGINS, SEEDS = (2022, 2023), (42, 123, 7)
ARMS = ("baseline", "precision", "mean", "combined")
DEPTH = "weekly_depth_starters"
COHORTS = ("all", "elite_top24", DEPTH)
require = audit.require


def arms(position):
    return ARMS if position in AFFECTED else ("baseline", "combined")


def _split(origin):
    # The collector reads both years in one invocation. Bind to the plan,
    # independent of any launcher default in the local environment.
    require(type(origin) is int and origin in ORIGINS, "Invalid development origin")
    return {"role": "development", "season": development_season(origin)}


def expected_cells():
    return {(p, y, s, a) for p in POSITIONS for y in ORIGINS for s in SEEDS for a in arms(p)}


def _spec(positions):
    requested = set(positions)
    for name, allowed in (("affected", AFFECTED), ("qb", ("QB",)), ("native", ("K", "DST"))):
        if requested and requested <= set(allowed):
            return f"src.tuning.ab_correctness_{name}"
    raise ValueError("Run mixes provider families or has no positions")


def validate_plan(plan):
    require(plan.get("schema") == "correctness-integration-plan/v1", "Unknown plan schema")
    for name, pattern in (
        ("source_sha", r"[0-9a-f]{40}"),
        ("baseline_sha", r"[0-9a-f]{40}"),
        ("image_digest", r"sha256:[0-9a-f]{64}"),
        ("data_release", r"[0-9a-f]{64}"),
    ):
        require(re.fullmatch(pattern, plan.get(name, "")), f"Invalid {name}")
    require(
        set(plan.get("candidate_heads", {})) == {"1608", "1613"}, "Both PR source pins required"
    )
    require(
        all(re.fullmatch(r"[0-9a-f]{40}", value) for value in plan["candidate_heads"].values()),
        "Invalid PR source pin",
    )
    expected, seen, prefixes = expected_cells(), [], []
    for run in plan["runs"]:
        _spec(run["positions"])
        require(
            type(run["origin"]) is int
            and run["seeds"]
            and all(type(seed) is int for seed in run["seeds"]),
            "Invalid run axes",
        )
        prefix = run["prefix"].rstrip("/") + "/"
        require(
            prefix.startswith("ab_runs/")
            and all(p not in {"", ".", ".."} for p in prefix[:-1].split("/")),
            "Unsafe run prefix",
        )
        prefixes.append(prefix)
        for position in run["positions"]:
            for seed in run["seeds"]:
                seen.extend((position, run["origin"], seed, arm) for arm in arms(position))
    require(len(prefixes) == len(set(prefixes)), "Duplicate run prefix")
    require(
        not any(a != b and a.startswith(b) for a in prefixes for b in prefixes),
        "Overlapping run prefixes",
    )
    require(
        len(seen) == len(set(seen)) and set(seen) == expected,
        "Incomplete or overlapping 108-cell plan",
    )
    return deepcopy(plan)


def verify_run(run, planned, plan):
    positions = set(planned["positions"])
    require(run["spec"] == _spec(positions), "Wrong diagnostic spec")
    require(
        run["schema_version"] == 1
        and run["baseline"] == "baseline"
        and set(run["jobs"]) == positions
        and len(set(run["jobs"].values())) == len(positions)
        and all(run["jobs"].values()),
        "Missing or inconsistent submitted jobs",
    )
    require(
        run["image_sha"] == plan["source_sha"] and run["image_digest"] == plan["image_digest"],
        "Mixed source/image pins",
    )
    require(
        run["positions"] == planned["positions"] and run["seeds"] == planned["seeds"],
        "Wrong run axes",
    )
    require(run["variants"] == list(arms(planned["positions"][0])), "Wrong run arms")
    require(
        run.get("evaluation_splits") == {arm: _split(planned["origin"]) for arm in run["variants"]},
        "Missing or incompatible development splits in run manifest",
    )
    require(
        run["extra_env"].get("FF_CORRECTNESS_ORIGIN") == str(planned["origin"]), "Wrong run origin"
    )
    require(
        run["extra_env"].get("FF_AMP_DTYPE") == "fp32"
        and run["extra_env"].get("FF_FRESH") == "1"
        and run["cuda_graph"] == "auto",
        "Nonproduction execution settings",
    )


def _verify_restored(record, trainer, data):
    """Recompute selection on the restored validation predictions, including the hurdle law."""
    cfg = position_config(record["position"])
    weighted = 0.0
    for target in cfg.targets:
        actual, predicted = data[f"truth__{target}"], data[f"prediction__{target}"]
        require(
            actual.ndim == 1
            and actual.shape == predicted.shape
            and len(actual) > 0
            and np.isfinite(actual).all()
            and np.isfinite(predicted).all(),
            f"Missing or invalid restored values for {target}",
        )
        weighted += cfg.loss_weights[target] * float(np.abs(predicted - actual).mean())
    weighted /= sum(cfg.loss_weights[t] for t in cfg.targets)
    require(
        np.isclose(weighted, trainer["checkpoint_selection"]["score"], rtol=2e-5, atol=2e-6),
        "Restored checkpoint weighted MAE disagrees with the selected epoch",
    )
    if trainer["family"] != "attn_nn" or record["position"] not in AFFECTED:
        return
    expected = data["prediction__receptions"]
    mu, log_alpha, logit = (
        data[f"prediction__receptions_{field}"].astype(np.float64)
        for field in ("value_mu", "value_log_alpha", "gate_logit")
    )
    require(
        all(v.shape == expected.shape and np.isfinite(v).all() for v in (mu, log_alpha, logit))
        and (mu > 0).all(),
        "Missing observed count parameters",
    )
    gate = np.exp(-np.logaddexp(0.0, -logit))
    alpha = np.exp(np.maximum(log_alpha, np.log(1e-6)))
    conditional = mu / -np.expm1(-np.log1p(alpha * mu) / alpha)
    corrected = record["variant"] in {"mean", "combined"}
    require(
        ("prediction__receptions_value_conditional_mean" in data) == corrected,
        "Conditional diagnostic does not match the declared expectation",
    )
    if corrected:
        np.testing.assert_allclose(
            data["prediction__receptions_value_conditional_mean"],
            conditional,
            rtol=3e-5,
            atol=1e-6,
            equal_nan=False,
        )
    np.testing.assert_allclose(
        expected,
        gate * (conditional if corrected else mu),
        rtol=3e-5,
        atol=1e-6,
        equal_nan=False,
        err_msg="Restored reception expectation differs from the declared hurdle law",
    )


def _score_subgroups(verified, truth):
    """Rescore both forecast-free cohorts on release-derived memberships."""
    record = verified.record
    position = record["position"]
    source = regular_season_rows(truth)
    source["player_id"] = source.player_id.astype(str)
    frame = (
        source[source.season.eq(record["origin"])].sort_values(audit.KEYS).reset_index(drop=True)
    )
    # The underlying verifier already checked ordered player-weeks and actuals against the release.
    frame["fantasy_points"] = verified.rows.comparison_actual
    frame = frame[frame.fantasy_points.notna()].copy()
    prior = source.loc[source.season.eq(record["origin"] - 1)]
    frame[[PRIOR_IMPORTANCE_COLUMN, PRIOR_RANK_COLUMN]] = prior_season_standings(
        frame, [prior], position
    )
    elite, _ = elite_selection(frame, 24)
    starters, meta = depth_chart_starters(frame, position)
    depth = record["cohorts"][DEPTH]
    require(
        depth["status"] == meta["status"]
        and depth.get("unknown_membership", 0) == meta.get("unknown_membership", 0),
        "Depth starter coverage differs from release",
    )
    groups = {"all": frame, "elite_top24": frame[elite]}
    if meta["status"] in {"available", "partial"}:
        observed = frame[starters.fillna(False)]
        require(depth["n"] == int(starters.sum()) > 0, "Incomplete depth starter cohort")
        require(
            depth["cohort_hash"] == _identity(observed),
            "Depth starter membership differs from release",
        )
        groups[DEPTH] = observed
    else:
        require(
            depth["n"] is None and not depth["models"], "Missing starters must remain unavailable"
        )
    for name, sub in groups.items():
        for family in audit.FAMILIES:
            key = f"{name}:{family}"
            errors = verified.rows.loc[sub.index, f"pred_{family}_total"] - sub.fantasy_points
            values = {**audit._numbers(errors), "bias": float(errors.mean())}
            audit._same_scores(values, record["metrics"][key], key)
            if name != "all":
                reported = record["cohorts"][name]["models"][family]
                audit._same_scores(values, reported, key)
                require(
                    np.isclose(values["bias"], reported["bias"], rtol=1e-11, atol=1e-11),
                    f"Incorrect signed error for {key}",
                )
            verified.scores[key] = values


def verify_record(record, truth, read_receipt):
    require(
        record.get("schema") == "count-correctness-integration/v1",
        "Wrong correctness evidence schema",
    )
    require(record.get("candidate_prs") == [1608, 1613], "Wrong candidate PRs")
    require_split(record, expected=_split(record["origin"]))
    reuse = record.get("reuse", {})
    require(
        reuse.get("fresh_training") is True
        and reuse.get("cache_hit") is False
        and reuse.get("reason") == "fresh"
        and record.get("saved_inference_fresh") is True,
        "Fresh training and saved inference required",
    )
    require(
        record.get("saved_state_matches_restored") is True,
        "Saved checkpoint differs from restored state",
    )
    require(
        record["execution"]["overrides"].get("FF_AMP_DTYPE") == "fp32", "Expected explicit FP32"
    )
    require(
        record.get("position") in POSITIONS and record.get("variant") in arms(record["position"]),
        "Unexpected correctness position/arm",
    )
    implementation = (
        "src.shared.training.ztnb2_log_prob"
        if record["variant"] in {"precision", "combined"}
        else "src.tuning.correctness_legacy_count.ztnb2_log_prob"
    )
    require(
        record.get("count_likelihood_implementation") == implementation,
        "Wrong count likelihood implementation for arm",
    )
    require(
        all(
            trainer.get("checkpoint_selection", {}).get("metric") == "weighted_mae"
            for trainer in record["trainers"]
        ),
        "Every trainer must retain weighted_mae checkpoint selection",
    )
    require(
        record.get("probability_mean")
        == ("corrected" if record["variant"] in {"mean", "combined"} else "legacy"),
        "Wrong expectation arm",
    )
    if record["position"] in AFFECTED:
        trainers = [t for t in record["trainers"] if t["family"] == "attn_nn"]
        require(len(trainers) == 1, "Missing attention numerical observations")
        numerical = trainers[0].get("count_numerics", {})
        if record["variant"] in {"precision", "combined"}:
            require(
                numerical.get("active_numerical_defect") is False,
                "Corrected loss retains an observed numerical defect",
            )
    for trainer in record["trainers"]:
        with np.load(io.BytesIO(read_receipt(trainer["validation_raw"]))) as values:
            _verify_restored(record, trainer, values)
    verified = audit.verify_record(record, truth, read_receipt)
    verify_checkpoint_expectation(verified)
    _score_subgroups(verified, truth)
    return verified


def verify_checkpoint_expectation(verified):
    """Match persisted gated-head semantics to the exact production loss map."""
    import torch

    record = verified.record
    config = position_config(record["position"])
    gated = config.gated_targets if config.attn_gated else ()
    corrected = record["variant"] in {"mean", "combined"}
    expected = {
        f"heads.{target}._ztnb_mean_version": int(
            corrected and config.head_losses.get(target) == "hurdle_negbin"
        )
        for target in gated
    }
    actual = {
        key: value
        for key, value in verified.states["attn_nn"].items()
        if key.endswith("_ztnb_mean_version")
    }
    require(
        actual.keys() == expected.keys(),
        "Attention checkpoint expectation target map differs from production",
    )
    require(
        record.get("ztnb_mean_versions") == expected
        and all(type(value) is int for value in record["ztnb_mean_versions"].values()),
        "Saved checkpoint expectation differs from the selected model",
    )
    for key, expected_version in expected.items():
        version = actual[key]
        require(
            isinstance(version, torch.Tensor)
            and version.shape == torch.Size([])
            and version.dtype == torch.int64
            and version.item() == expected_version,
            f"Attention checkpoint expectation version disagrees with arm/loss: {key}",
        )


def summarize(cells, *, errors=()):
    index, problems = {}, list(errors)
    for cell in cells:
        record = cell.record
        key = (record["position"], record["origin"], record["seed"], record["variant"])
        require(key not in index, f"Duplicate cell: {key}")
        index[key] = cell
    expected = expected_cells()
    if set(index) != expected:
        problems.append(
            f"Incomplete grid: missing={sorted(expected - set(index))}, extra={sorted(set(index) - expected)}"
        )
    comparisons = []
    for position in POSITIONS:
        for origin in ORIGINS:
            for arm in arms(position)[1:]:
                pairs = []
                for seed in SEEDS:
                    keys = [(position, origin, seed, variant) for variant in ("baseline", arm)]
                    if not all(key in index for key in keys):
                        continue
                    baseline, candidate = (index[key] for key in keys)
                    try:
                        # Affected arms may change attention only. The existing
                        # verifier compares all raw prediction columns exactly
                        # and unchanged neural checkpoint tensors bit-for-bit.
                        audit.verify_pair(baseline, candidate, unchanged=position not in AFFECTED)
                    except (ValueError, AssertionError) as error:
                        problems.append(f"{position}/{origin}/{seed}/{arm}: {error}")
                        continue
                    pairs.append((seed, baseline, candidate))
                row = {
                    "position": position,
                    "origin": origin,
                    "arm": arm,
                    "family": "attn_nn",
                    "seeds": [p[0] for p in pairs],
                    "deltas": {},
                }
                if len(pairs) == 3:
                    for cohort in COHORTS:
                        key = f"{cohort}:attn_nn"
                        if cohort == DEPTH:
                            coverage = {
                                (
                                    c.record["cohorts"][DEPTH]["status"],
                                    c.record["cohorts"][DEPTH].get("unknown_membership", 0),
                                )
                                for _, c, _ in pairs
                            }
                            if len(coverage) != 1:
                                problems.append(
                                    f"Inconsistent depth coverage for {position}/{origin}"
                                )
                                continue
                            row["depth_starters"], row["depth_unknown"] = coverage.pop()
                            if row["depth_starters"] == "unavailable":
                                continue
                        for metric in ("mae", "rmse", "bias"):
                            before = [a.scores[key][metric] for _, a, _ in pairs]
                            after = [b.scores[key][metric] for _, _, b in pairs]
                            delta = [b - a for a, b in zip(before, after, strict=True)]
                            avg, sd = mean(delta), stdev(delta)
                            half = 4.302652729911275 * sd / np.sqrt(3)
                            row["deltas"][f"{cohort}:{metric}"] = {
                                "paired": delta,
                                "mean": avg,
                                "std": sd,
                                "baseline_mean": mean(before),
                                "candidate_mean": mean(after),
                                "ci95_seed_mean": [avg - half, avg + half],
                            }
                comparisons.append(row)
    return {
        "schema": "correctness-integration-report/v1",
        "verification_passed": not problems,
        "records": len(index),
        "expected_records": len(expected),
        "errors": problems,
        "metric_improvement_veto": False,
        "weekly_reference_top24": {
            str(year): "unavailable: genuine pre-2024 weekly-reference archive absent"
            for year in ORIGINS
        },
        "uncertainty": "Student t intervals describe variation across three paired seeds (df=2). These seasons are historical development backtests.",
        "comparisons": comparisons,
        "cells": [
            {
                **{
                    key: cell.record[key]
                    for key in (
                        "position",
                        "origin",
                        "seed",
                        "variant",
                        "source_sha",
                        "data_release",
                        "batch_job_id",
                    )
                },
                "scores": cell.scores,
                "weekly_depth_starters": cell.record["cohorts"][DEPTH]["status"],
                "depth_unknown": cell.record["cohorts"][DEPTH].get("unknown_membership", 0),
                "count_numerics": next(
                    (t["count_numerics"] for t in cell.record["trainers"] if "count_numerics" in t),
                    None,
                ),
                "checkpoint_epochs": {
                    t["family"]: t["checkpoint_selection"]["epoch"] for t in cell.record["trainers"]
                },
                "saved_inference_max_error": max(
                    cell.record["inference_parity_max_absolute_error"].values()
                ),
            }
            for cell in cells
        ],
    }


def _completed_cell(archive, plan, prefix, run, origin, identity, producer, truth):
    """Follow the completed cell's exact manifest, ignoring unfinished Spot attempts."""
    position, seed, variant = identity
    cell = f"{position}-{variant}-{seed}"
    small = json.loads(archive.read(f"{prefix}cells/{cell}.json"))
    require_split(small, expected=_split(origin))
    require(
        small["ok"] is True
        and small["fixed_epochs"] is None
        and (small["position"], small["seed"], small["variant"]) == identity,
        f"Failed or mismatched completed cell: {cell}",
    )
    metrics = dict(small["metrics"])
    repair = dict(metrics.pop("repair"))
    words = [repair.pop(f"manifest_sha256_{index}") for index in range(8)]
    require(all(type(w) is int and 0 <= w < 2**32 for w in words), "Invalid manifest digest")
    digest = "".join(f"{word:08x}" for word in words)
    require(
        repair == {"origin": origin, "trainer_count": 2, "weekly_reference_available": 0},
        "Wrong cell summary",
    )
    scope = f"{prefix}evidence/{cell}/"
    record = json.loads(archive.read(f"{scope}{digest}-manifest.json", digest=digest))
    require(
        (record["position"], record["seed"], record["variant"]) == identity
        and record["origin"] == origin
        and record["batch_job_id"] == run["jobs"][position],
        "Wrong manifest cell, origin or submitted job",
    )
    for name in ("source_sha", "baseline_sha", "candidate_heads", "data_release"):
        require(record[name] == plan[name], f"Wrong {name}")
    require(record["data_producer_sha256"] == producer, "Wrong data producer")
    evaluation = small["evaluation_record"]
    require(
        small["provenance"]["git_sha"] == plan["source_sha"] == evaluation["code_id"]
        and evaluation["dataset_id"] == plan["data_release"]
        and evaluation["run_id"] == record["execution"]["run_id"]
        and evaluation["position"] == position
        and evaluation["execution_regime"] == "eager"
        and set(evaluation["model_bundle_ids"]) == set(audit.FAMILIES)
        and all(
            re.fullmatch(r"[a-f0-9]{64}", value)
            for value in evaluation["model_bundle_ids"].values()
        ),
        "Inconsistent cell provenance or missing model bundles",
    )
    require(
        small["reuse"] == record["reuse"] and metrics == record["metrics"],
        "Inconsistent cell scores or reuse",
    )
    return verify_record(record, truth, lambda receipt: archive.receipt(receipt, scope))


def analyze(plan, archive):
    plan = validate_plan(plan)
    release = plan["data_release"]
    metadata = json.loads(archive.read(f"data/releases/{release}/manifest.json", digest=release))
    producer = metadata["data_producer_sha256"]
    require(re.fullmatch(r"[0-9a-f]{64}", producer), "Invalid release producer")
    truth_plan = {**plan, "positions": list(POSITIONS), "origins": list(ORIGINS)}
    truths = audit.hydrate_truth(archive, truth_plan)
    cells, errors = [], []
    for planned in plan["runs"]:
        prefix = planned["prefix"].rstrip("/") + "/"
        try:
            run = json.loads(archive.read(prefix + "run.json"))
            verify_run(run, planned, plan)
            keys = archive.keys(prefix)
            wanted = {
                (p, s, a) for p in planned["positions"] for s in planned["seeds"] for a in arms(p)
            }
            actual = {key for key in keys if "/cells/" in key and key.endswith(".json")}
            require(
                actual == {f"{prefix}cells/{p}-{a}-{s}.json" for p, s, a in wanted},
                "Extra or missing cell objects",
            )
        except (KeyError, ValueError, TypeError, FileNotFoundError) as error:
            errors.append(f"{prefix}: {error}")
            continue
        for identity in sorted(wanted):
            try:
                cells.append(
                    _completed_cell(
                        archive,
                        plan,
                        prefix,
                        run,
                        planned["origin"],
                        identity,
                        producer,
                        truths[identity[0]],
                    )
                )
            except (KeyError, ValueError, AssertionError, TypeError, FileNotFoundError) as error:
                errors.append(f"{prefix}{identity}: {error}")
    report = summarize(cells, errors=errors)
    report.update(plan=plan, object_proofs=archive.proofs, data_producer_sha256=producer)
    return report


def markdown(report):
    lines = [
        "# Count correctness integration",
        "",
        f"Verification **{'PASS' if report['verification_passed'] else 'FAIL'}** with {report['records']}/{report['expected_records']} cells.",
        "",
        "The technical checks cover observed likelihoods and gradients, selected checkpoints, saved inference and unchanged controls. Forecast changes are reported separately.",
        "",
        "The table shows attention-model errors on shared scoring components. Deltas subtract baseline from each arm. Bias is prediction minus actual. Elite cohorts use prior-season importance. Weekly-reference cohorts are unavailable for both development seasons.",
        "",
        report["uncertainty"],
        "",
        "| Position | Year | Arm | Cohort/metric | Baseline | Candidate | Paired delta | SD | 95% CI |",
        "|---|---:|---|---|---:|---:|---:|---:|---|",
    ]
    for row in report["comparisons"]:
        for metric, value in row["deltas"].items():
            ci = value["ci95_seed_mean"]
            lines.append(
                f"| {row['position']} | {row['origin']} | {row['arm']} | {metric} | {value['baseline_mean']:.8g} | {value['candidate_mean']:.8g} | {value['mean']:.8g} | {value['std']:.8g} | [{ci[0]:.8g}, {ci[1]:.8g}] |"
            )
    missing = sorted(
        {
            (r["position"], r["origin"])
            for r in report["comparisons"]
            if r.get("depth_starters") == "unavailable"
        }
    )
    if missing:
        lines += [
            "",
            "Depth starters unavailable for " + ", ".join(f"{p} {y}" for p, y in missing) + ".",
        ]
    partial = sorted(
        {
            (row["position"], row["origin"], row["depth_unknown"])
            for row in report["comparisons"]
            if row.get("depth_starters") == "partial"
        }
    )
    if partial:
        lines += [
            "",
            "Starter coverage is partial. Player-weeks with unknown ranks are excluded.",
            "",
            *[f"- {p} {y} had {n} unknown ranks." for p, y, n in partial],
        ]
    if report["errors"]:
        lines += ["", "## Verification errors", "", *[f"- {error}" for error in report["errors"]]]
    return "\n".join(lines) + "\n"


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--bucket", type=str.strip, default=os.environ.get("S3_BUCKET", ""))
    parser.add_argument("--offline", action="store_true")
    args = parser.parse_args(argv)
    if not args.bucket:
        parser.error("specify --bucket or set S3_BUCKET, even for offline verification")
    report = analyze(
        json.loads(args.plan.read_text()),
        audit.Archive(args.cache, args.bucket, offline=args.offline),
    )
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "report.json").write_text(
        json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n"
    )
    (args.output / "report.md").write_text(markdown(report))
    print(
        json.dumps(
            {key: report[key] for key in ("verification_passed", "records", "expected_records")}
        )
    )
    return 0 if report["verification_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
