"""Read-only archive and independent scoring checks for count integration cells."""

from __future__ import annotations

import hashlib
import io
import json
import re
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path, PurePosixPath

import numpy as np
import pandas as pd

from src.analysis.repair_evidence import execution_signature
from src.shared.aggregate_targets import predictions_to_fantasy_points
from src.shared.comparison_scoring import (
    comparison_actuals,
    comparison_model_totals,
    scoring_components,
)
from src.shared.evaluation_cohorts import _identity, ranked_rows, regular_season_rows
from src.shared.registry import position_config

KEYS = ["player_id", "season", "week"]
FAMILIES = ("ridge", "nn", "attn_nn", "lgbm")


def require(condition, message):
    if not condition:
        raise ValueError(message)


class Archive:
    """Read-only S3 archive with hash-checked local copies; no publication API."""

    def __init__(self, root, bucket, *, offline=False, client=None):
        self.root, self.bucket, self.offline = Path(root), bucket, offline
        self.client = client
        self.proofs = {}

    def _s3(self):
        if self.client is None:
            import boto3

            self.client = boto3.client("s3")
        return self.client

    def read(self, key, *, digest=None, size=None):
        path = PurePosixPath(key)
        require(
            not path.is_absolute() and all(p not in {"", ".", ".."} for p in path.parts),
            "Unsafe object key",
        )
        local = self.root / "objects" / key
        if not local.is_file():
            require(not self.offline, f"Missing offline object: {key}")
            payload = self._s3().get_object(Bucket=self.bucket, Key=key)["Body"].read()
            local.parent.mkdir(parents=True, exist_ok=True)
            local.write_bytes(payload)
        payload = local.read_bytes()
        actual = hashlib.sha256(payload).hexdigest()
        require(digest is None or actual == digest, f"Checksum mismatch: {key}")
        require(size is None or len(payload) == size, f"Size mismatch: {key}")
        self.proofs[key] = {"sha256": actual, "bytes": len(payload)}
        return payload

    def keys(self, prefix):
        index = self.root / "indexes" / (hashlib.sha256(prefix.encode()).hexdigest() + ".json")
        if self.offline:
            require(index.is_file(), f"Missing offline listing: {prefix}")
            return json.loads(index.read_text())
        keys = [
            v["Key"]
            for page in self._s3()
            .get_paginator("list_objects_v2")
            .paginate(Bucket=self.bucket, Prefix=prefix)
            for v in page.get("Contents", [])
        ]
        index.parent.mkdir(parents=True, exist_ok=True)
        index.write_text(json.dumps(keys))
        return keys

    def receipt(self, entry, prefix):
        base = f"s3://{self.bucket}/"
        require(entry["uri"].startswith(base + prefix), "Evidence outside declared run")
        key = entry["uri"][len(base) :]
        require(re.fullmatch(r"[0-9a-f]{64}", entry["sha256"]), "Invalid evidence digest")
        require(
            PurePosixPath(key).name.startswith(entry["sha256"] + "-"),
            "Evidence is not content addressed",
        )
        require(type(entry["bytes"]) is int and entry["bytes"] > 0, "Invalid evidence size")
        return self.read(key, digest=entry["sha256"], size=entry["bytes"])


def hydrate_truth(archive, plan):
    from src.analysis.audit_development_truth import build_truth, required_files

    release = plan["data_release"]
    base = f"data/releases/{release}/"
    manifest = json.loads(archive.read(base + "manifest.json", digest=release))
    names = sorted({name for position in plan["positions"] for name in required_files(position)})

    def fetch(name):
        require(name in manifest["files"], f"Missing genuine release source: {name}")
        meta = manifest["files"][name]
        archive.read(base + name, digest=meta["sha256"], size=meta["bytes"])

    with ThreadPoolExecutor(max_workers=8) as pool:
        list(pool.map(fetch, names))
    root = archive.root / "objects" / base
    seasons = sorted(set(plan["origins"]) | {year - 1 for year in plan["origins"]})
    return {
        position: build_truth(position, root, seasons=seasons) for position in plan["positions"]
    }


def _numbers(error):
    values = np.asarray(error, dtype=float)
    require(len(values) > 0 and np.isfinite(values).all(), "Incomplete/nonfinite model samples")
    return {
        "n": len(values),
        "mae": float(np.abs(values).mean()),
        "rmse": float(np.sqrt(np.square(values).mean())),
    }


def _same_scores(actual, expected, label, *, tolerance=1e-11):
    require(
        type(expected.get("n")) is int and actual["n"] == expected["n"],
        f"Incomplete samples: {label}",
    )
    for metric in ("mae", "rmse"):
        require(
            np.isfinite(expected[metric])
            and np.isclose(actual[metric], expected[metric], rtol=tolerance, atol=tolerance),
            f"Rescore mismatch: {label}/{metric}",
        )


@dataclass
class Verified:
    record: dict
    rows: pd.DataFrame
    scores: dict
    states: dict


def verify_record(record, truth, read_receipt):
    """Rescore saved predictions and checkpoint-validation outputs independently."""
    import torch

    require(record.get("schema") == "count-correctness-integration/v1", "Unknown evidence schema")
    position, origin = record["position"], record["origin"]
    targets = tuple(position_config(position).targets)
    execution_signature(record)
    require(
        record.get("gpu")
        and record.get("tf32_matmul") is True
        and record.get("tf32_cudnn") is True,
        "Missing paired FP32/TF32 evidence",
    )
    hashes = record["prepared_hashes"]
    needed = {s for s in ("train", "val", "test")}
    needed |= {f"X_{s}" for s in ("train", "val", "test")}
    needed |= {f"y_{s}/{t}" for s in ("train", "val", "test") for t in targets}
    require(
        needed <= set(hashes) and all(re.fullmatch(r"[0-9a-f]{64}", hashes[k]) for k in needed),
        "Incomplete prepared-input fingerprints",
    )
    rows = (
        pd.read_parquet(io.BytesIO(read_receipt(record["rows"])))
        .sort_values(KEYS)
        .reset_index(drop=True)
    )
    require(
        set(rows.season.unique()) == {origin} and not rows.duplicated(KEYS).any(),
        "Wrong origin or duplicate rows",
    )
    for field, cols in (("row_hash", KEYS), ("truth_hash", [*KEYS, "comparison_actual"])):
        require(
            hashlib.sha256(
                pd.util.hash_pandas_object(rows[cols], index=False).values.tobytes()
            ).hexdigest()
            == record[field],
            f"Invalid {field}",
        )
    expected = regular_season_rows(truth)
    expected["player_id"] = expected.player_id.astype(str)
    expected["fantasy_points"] = comparison_actuals(expected, position)
    require(not expected.duplicated(KEYS).any(), "Duplicate independent truth rows")
    assessment = expected[expected.season.eq(origin)].sort_values(KEYS).reset_index(drop=True)
    pd.testing.assert_frame_equal(rows[KEYS], assessment[KEYS], check_dtype=False)
    np.testing.assert_allclose(
        rows.comparison_actual, assessment.fantasy_points, rtol=0, atol=0, equal_nan=True
    )
    frame = comparison_model_totals(rows, position, rescore=True)
    if position != "DST":
        require(
            set(targets) == set(scoring_components(position)),
            "Native aggregation has different projected components",
        )
        for family in FAMILIES:
            # K's production sign-vector aggregation retains the raw neural
            # head dtype. Promoting FP32 heads before their sum would change
            # the reported errors, even though the components are identical.
            frame[f"pred_{family}_total"] = predictions_to_fantasy_points(
                position,
                {target: rows[f"pred_{family}_{target}"].to_numpy() for target in targets},
                "ppr",
            )
    frame["fantasy_points"] = comparison_actuals(frame, position)
    np.testing.assert_allclose(
        frame.fantasy_points, assessment.fantasy_points, rtol=0, atol=0, equal_nan=True
    )
    for family in FAMILIES:
        for target in (*targets, "total"):
            require(
                np.isfinite(rows[f"pred_{family}_{target}"]).all(),
                f"Missing forecasts: {family}/{target}",
            )
        np.testing.assert_allclose(
            rows[f"pred_{family}_total"], frame[f"pred_{family}_total"], rtol=1e-12, atol=1e-12
        )
    frame = frame[frame.fantasy_points.notna()].copy()
    prior = (
        expected[expected.season.eq(origin - 1)]
        .groupby(["player_id", "season"])
        .fantasy_points.mean()
    )
    require(not prior.empty, "Missing genuine prior-season cohort coverage")
    lookup = pd.MultiIndex.from_arrays([frame.player_id, frame.season - 1])
    frame["prior_points"] = prior.reindex(lookup).to_numpy()
    players = ranked_rows(
        frame.drop_duplicates(["season", "player_id"]), "prior_points", ["season"], 24
    )
    selected = pd.MultiIndex.from_frame(players[["season", "player_id"]])
    elite = frame[pd.MultiIndex.from_frame(frame[["season", "player_id"]]).isin(selected)]
    cohort = record["cohorts"]["elite_top24"]
    require(
        cohort["status"] == "available"
        and cohort["n"] == len(elite) > 0
        and cohort["cohort_hash"] == _identity(elite),
        "Unverifiable protected cohort",
    )
    weekly = record["cohorts"]["weekly_reference_top24"]
    require(
        weekly["status"] == "unavailable" and weekly["n"] is None and not weekly["models"],
        "Pre-2024 weekly cohort must be explicitly unavailable",
    )
    scores = {}
    for name, subset in (("all", frame), ("elite_top24", elite)):
        for family in FAMILIES:
            key = f"{name}:{family}"
            scores[key] = _numbers(subset[f"pred_{family}_total"] - subset.fantasy_points)
            _same_scores(scores[key], record["metrics"][key], key)
            if name == "elite_top24":
                _same_scores(scores[key], cohort["models"][family], key)
    require(record["inference_parity_passed"] is True, "Missing saved-inference parity")
    parity = record["inference_parity_max_absolute_error"]
    require(
        set(parity) == {f"pred_{f}_{t}" for f in FAMILIES for t in (*targets, "total")},
        "Incomplete saved-inference comparison",
    )
    for column, error in parity.items():
        # The pinned observer checks per-row allclose; reject receipts outside
        # even its largest permitted absolute error at this prediction scale.
        require(
            np.isfinite(error) and 0 <= error <= 1e-5 + 1e-5 * rows[column].abs().max(),
            "Failed saved-inference tolerance",
        )
    states = {}
    for trainer in record["trainers"]:
        family = trainer["family"]
        require(
            trainer["graph"] is (not (position == "K" and family == "attn_nn")),
            "Non-production graph policy",
        )
        data = np.load(io.BytesIO(read_receipt(trainer["validation_raw"])))
        predictions = {t: data[f"prediction__{t}"] for t in targets}
        actuals = {t: data[f"truth__{t}"] for t in targets}
        if "prediction__receptions_value_mu" in data:
            numerical = trainer["count_numerics"]
            positive = data["truth__receptions"] > 0
            require(
                numerical["n_positive"] == int(positive.sum()) > 0,
                "Incomplete count numerical observations",
            )
            require(
                str(numerical["production_device"]).startswith("cuda")
                and numerical["reference_device"] == "cpu",
                "Wrong numerical-reference execution",
            )
            for label, key in (
                ("mu", "prediction__receptions_value_mu"),
                ("log_alpha", "prediction__receptions_value_log_alpha"),
            ):
                values = data[key][positive]
                np.testing.assert_allclose(
                    numerical["observed_ranges"][label],
                    [values.min(), values.max()],
                    rtol=0,
                    atol=0,
                )
            require(
                set(numerical["errors"]) == {"log_probability", "d_mu", "d_log_alpha"},
                "Missing likelihood/gradient comparisons",
            )
            failures = []
            for value in numerical["errors"].values():
                count = value["n_outside_tolerance"]
                maximum = value["max_scaled_error"]
                require(
                    type(count) is int and 0 <= count <= int(positive.sum()),
                    "Invalid gradient discrepancy count",
                )
                require(
                    maximum is None or np.isfinite(maximum) and maximum >= 0,
                    "Invalid gradient discrepancy",
                )
                require(
                    bool(count) == (maximum is None or maximum > 1e-4),
                    "Inconsistent numerical tolerance receipt",
                )
                failures.append(bool(count))
            require(
                numerical["active_numerical_defect"] is any(failures),
                "Inconsistent numerical defect flag",
            )
        errors = predictions_to_fantasy_points(position, predictions, "ppr").astype(
            float
        ) - predictions_to_fantasy_points(position, actuals, "ppr").astype(float)
        scores_at_restore = _numbers(errors)
        _same_scores(
            scores_at_restore,
            {"n": len(errors), **trainer["restored_scores"]},
            f"restored/{family}",
            tolerance=2e-5,
        )
        checkpoint = trainer["checkpoint_selection"]
        epoch, curve = checkpoint["epoch"], checkpoint["validation_curve"]
        require(
            type(epoch) is int and 1 <= epoch <= len(curve) == trainer["epochs_executed"],
            "Invalid selected checkpoint epoch",
        )
        require(
            trainer["stop_reason"] in {"budget", "patience"} and not checkpoint["fixed_epochs"],
            "Changed stopping policy",
        )
        require(
            checkpoint["score"] == curve[epoch - 1] == min(v for v in curve if v is not None),
            "Checkpoint score does not match returned epoch",
        )
        for metric in ("mae", "rmse"):
            expected_score = checkpoint["validation_metrics"][f"val_fantasy_{metric}_ppr"]
            require(
                np.isclose(expected_score, scores_at_restore[metric], rtol=2e-5, atol=2e-6),
                "Selected checkpoint independently rescored differently",
            )
        states[family] = torch.load(
            io.BytesIO(read_receipt(trainer["checkpoint"])), map_location="cpu", weights_only=True
        )
    return Verified(record, rows, scores, states)


def verify_pair(base, other, *, unchanged):
    import torch

    a, b = base.record, other.record
    require(execution_signature(a) == execution_signature(b), "Unmatched execution settings")
    for field in (
        "source_sha",
        "data_release",
        "gpu",
        "tf32_cudnn",
        "row_hash",
        "truth_hash",
        "batch_job_id",
    ):
        require(a[field] == b[field], f"Unpaired {field}")
    fields = set(a["prepared_hashes"]) | set(b["prepared_hashes"])
    require(
        all(a["prepared_hashes"].get(k) == b["prepared_hashes"].get(k) for k in fields),
        "Unpaired prepared inputs",
    )
    for name in ("elite_top24", "weekly_reference_top24", "weekly_depth_starters"):
        left, right = a["cohorts"][name], b["cohorts"][name]
        require(
            {k: v for k, v in left.items() if k != "models"}
            == {k: v for k, v in right.items() if k != "models"},
            "Unpaired cohort identity",
        )
    controls = FAMILIES if unchanged else ("ridge", "nn", "lgbm")
    for family in controls:
        columns = [c for c in base.rows if c.startswith(f"pred_{family}_")]
        pd.testing.assert_frame_equal(base.rows[columns], other.rows[columns], check_exact=True)
        if family in ("nn", "attn_nn"):
            require(
                base.states[family].keys() == other.states[family].keys(),
                "Changed control checkpoint schema",
            )
            require(
                all(
                    torch.equal(value, other.states[family][key])
                    for key, value in base.states[family].items()
                ),
                "Changed control checkpoint tensors",
            )
