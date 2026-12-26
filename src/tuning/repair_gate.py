"""Fail-closed paired promotion decision; no training or cloud mutations."""

from __future__ import annotations

import argparse
import json
import math
import re
from pathlib import Path
from statistics import mean, stdev

SEEDS = (42, 123, 7)
POSITIONS = ("QB", "RB", "WR", "TE", "K", "DST")
FAMILIES = ("ridge", "nn", "attn_nn", "lgbm")


def sample_count(block):
    return block.get("n") if isinstance(block, dict) else None


def complete_sample_counts(left, right, expected_left, expected_right):
    """Reject model-specific row filtering, including equal but incomplete samples."""
    counts = (sample_count(left), sample_count(right), expected_left, expected_right)
    return all(type(n) is int and n > 0 for n in counts) and len(set(counts)) == 1


def execution_signature(record):
    """Compare recorded execution settings while allowing distinct run/job IDs."""
    execution = record.get("execution")
    if not isinstance(execution, dict):
        raise ValueError("missing execution settings")
    overrides = execution.get("overrides")
    if (
        execution.get("regime") != "eager"
        or not isinstance(execution.get("device"), str)
        or not execution["device"].startswith("cuda")
        or execution.get("seed") != record.get("seed")
        or not isinstance(overrides, dict)
        or not all(isinstance(k, str) and isinstance(v, str) for k, v in overrides.items())
        or type(record.get("tf32_matmul")) is not bool
    ):
        raise ValueError("incomplete or incompatible execution settings")
    trainers = []
    recorded_trainers = record.get("trainers")
    if not isinstance(recorded_trainers, list):
        raise ValueError("missing neural trainer execution settings")
    for trainer in recorded_trainers:
        if not isinstance(trainer, dict):
            raise ValueError("missing neural trainer execution settings")
        device = trainer.get("device")
        if (
            not isinstance(device, str)
            or not device.startswith("cuda")
            or trainer.get("amp") is not False
            or type(trainer.get("graph")) is not bool
        ):
            raise ValueError("missing production FP32 trainer settings")
        trainers.append((trainer.get("family"), device, trainer["amp"], trainer["graph"]))
    if len(trainers) != 2 or {t[0] for t in trainers} != {"nn", "attn_nn"}:
        raise ValueError("missing neural trainer execution settings")
    return (
        execution["regime"],
        execution["device"],
        execution["seed"],
        tuple(sorted(overrides.items())),
        record["tf32_matmul"],
        tuple(sorted(trainers)),
    )


def promotion_gate(records, *, candidate, affected):
    """Each changed model must pass in both years; unchanged models are controls."""
    reasons, comparisons, index = [], [], {}
    for field, length in (
        ("source_sha", 40),
        ("data_release", 64),
        ("frozen_candidate_sha256", 64),
    ):
        values = [record.get(field) for record in records]
        if not values or any(
            not isinstance(value, str) or re.fullmatch(rf"[0-9a-f]{{{length}}}", value) is None
            for value in values
        ):
            reasons.append(f"missing immutable {field}")
        elif len(set(values)) != 1:
            reasons.append(f"mixed {field} across the confirmation grid")
    for record in records:
        key = tuple(record.get(k) for k in ("position", "origin", "variant", "seed"))
        if key in index:
            reasons.append(f"duplicate cell: {key}")
        index[key] = record
    if not affected or any(
        p not in POSITIONS or not models or set(models) - set(FAMILIES)
        for p, models in affected.items()
    ):
        reasons.append("affected models must be explicitly classified")
    for position in POSITIONS:
        for origin in (2024, 2025):
            pairs = []
            for seed in SEEDS:
                base = index.get((position, origin, "baseline", seed))
                proposed = index.get((position, origin, candidate, seed))
                if base is None or proposed is None:
                    reasons.append(f"missing pair: {position}/{origin}/{seed}")
                    continue
                valid = True
                try:
                    if execution_signature(base) != execution_signature(proposed):
                        raise ValueError("unmatched execution settings")
                except ValueError as error:
                    reasons.append(f"{error}: {position}/{origin}/{seed}")
                    valid = False
                for key in (
                    "source_sha",
                    "data_release",
                    "gpu",
                    "prepared_hashes",
                    "row_hash",
                    "truth_hash",
                ):
                    if not base.get(key) or base.get(key) != proposed.get(key):
                        reasons.append(f"unmatched {key}: {position}/{origin}/{seed}")
                        valid = False
                for record in (base, proposed):
                    if not isinstance(record.get("metrics"), dict):
                        reasons.append(f"missing metric evidence: {position}/{origin}/{seed}")
                        valid = False
                    if (
                        not record.get("batch_job_id")
                        or not record.get("inference_parity_passed")
                        or not record.get("frozen_candidate_sha256")
                    ):
                        reasons.append(
                            f"missing execution/parity/freeze evidence: {position}/{origin}/{seed}"
                        )
                        valid = False
                    for cohort in ("elite_top24", "weekly_reference_top24"):
                        block = record.get("cohorts", {}).get(cohort, {})
                        if (
                            block.get("status") != "available"
                            or not block.get("n")
                            or not block.get("cohort_hash")
                        ):
                            reasons.append(
                                f"unavailable cohort {cohort}: {position}/{origin}/{seed}"
                            )
                            valid = False
                for cohort in ("elite_top24", "weekly_reference_top24"):
                    a, b = (r.get("cohorts", {}).get(cohort, {}) for r in (base, proposed))
                    if (a.get("cohort_hash"), a.get("n")) != (b.get("cohort_hash"), b.get("n")):
                        reasons.append(f"unmatched cohort {cohort}: {position}/{origin}/{seed}")
                        valid = False
                if valid:
                    pairs.append((base, proposed))
            if len(pairs) != len(SEEDS):
                continue
            for family in FAMILIES:
                changed = family in affected.get(position, ())
                for cohort in ("all", "elite_top24", "weekly_reference_top24"):
                    if not all(
                        complete_sample_counts(
                            a["metrics"].get(f"{cohort}:{family}", {}),
                            b["metrics"].get(f"{cohort}:{family}", {}),
                            sample_count(a["metrics"].get("all:ridge"))
                            if cohort == "all"
                            else a["cohorts"][cohort].get("n"),
                            sample_count(b["metrics"].get("all:ridge"))
                            if cohort == "all"
                            else b["cohorts"][cohort].get("n"),
                        )
                        for a, b in pairs
                    ):
                        reasons.append(
                            f"incomplete model samples: {position}/{origin}/{family}/{cohort}"
                        )
                        continue
                    for metric in ("mae", "rmse"):
                        try:
                            values = [
                                (
                                    a["metrics"][f"{cohort}:{family}"][metric],
                                    b["metrics"][f"{cohort}:{family}"][metric],
                                )
                                for a, b in pairs
                            ]
                            if not all(
                                math.isfinite(v) and v >= 0 for pair in values for v in pair
                            ):
                                raise ValueError("nonfinite metric")
                            delta = [b - a for a, b in values]
                        except (KeyError, TypeError, ValueError):
                            reasons.append(
                                f"missing finite {metric}: {position}/{origin}/{family}/{cohort}"
                            )
                            continue
                        passed = (
                            mean(delta) < 0
                            if changed and cohort == "all"
                            else mean(delta) <= 0
                            if changed
                            else all(abs(d) <= 1e-10 for d in delta)
                        )
                        comparisons.append(
                            dict(
                                position=position,
                                origin=origin,
                                family=family,
                                cohort=cohort,
                                metric=metric,
                                delta_mean=mean(delta),
                                delta_std=stdev(delta),
                                paired_deltas=delta,
                                passed=passed,
                            )
                        )
                        if not passed:
                            reasons.append(
                                f"metric gate failed: {position}/{origin}/{family}/{cohort}/{metric}"
                            )
    return {
        "schema": "model-default-repair-gate/v1",
        "candidate": candidate,
        "passed": not reasons,
        "reasons": sorted(set(reasons)),
        "comparisons": comparisons,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("records", type=Path, help="JSON array of verified cell manifests")
    parser.add_argument("--candidate", required=True)
    parser.add_argument(
        "--affected", type=Path, required=True, help="Position-to-changed-models JSON"
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = promotion_gate(
        json.loads(args.records.read_text()),
        candidate=args.candidate,
        affected=json.loads(args.affected.read_text()),
    )
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(
        json.dumps(
            {
                "passed": report["passed"],
                "reasons": report["reasons"][:20],
                "report": str(args.output),
            }
        )
    )
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
