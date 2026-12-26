"""Synthetic records only; no model/scaler fitting or network calls."""

import hashlib
import io
import json
from copy import deepcopy

import numpy as np
import pandas as pd
import pytest
import torch

from src.analysis import audit_development_report as audit
from src.analysis import audit_development_truth as truth_loader
from src.analysis import correctness_integration_report as report
from src.config import SCORING
from src.shared.aggregate_targets import predictions_to_fantasy_points
from src.shared.comparison_scoring import ACTUAL_BASIS, comparison_actuals, score_actual_components
from src.shared.comparison_truth import SOURCE_AVAILABLE, SOURCE_BASIS, attach_comparison_actuals
from src.shared.registry import position_config

pytestmark = pytest.mark.unit


@pytest.mark.parametrize("position", ["QB", "RB", "WR", "TE"])
def test_offense_release_uses_shared_targets_and_preserves_missing_actuals(tmp_path, position):
    rows = pd.DataFrame(
        {
            **dict.fromkeys(SCORING, 0.0),
            "player_id": ["a", "b", "c", "d"],
            "position": [position, position, position, "K"],
            "season": 2022,
            "week": [1, 2, 19, 3],
            "season_type": ["REG", "REG", "POST", "REG"],
            "pos_RB": int(position == "RB"),
            "sack_fumbles_lost": 0.0,
            "rushing_fumbles_lost": 0.0,
            "receiving_fumbles_lost": 1.0,
            "fantasy_points": -2.0,
            SOURCE_AVAILABLE: [True, False, True, True],
            SOURCE_BASIS: f"{position}:{ACTUAL_BASIS}",
        }
    )
    (tmp_path / "splits").mkdir()
    assert truth_loader.required_files(position) == ("splits/train.parquet",)
    rows.to_parquet(tmp_path / "splits/train.parquet", index=False)
    truth = truth_loader.build_truth(position, tmp_path, seasons=[2022])
    assert truth.player_id.tolist() == ["a", "b"]
    assert "pos_RB" not in truth
    assert truth.fumbles_lost.tolist() == [1.0, 1.0]
    assert truth.actual_projected_total.iloc[0] == -2.0
    assert pd.isna(truth.actual_projected_total.iloc[1])


@pytest.mark.parametrize("position", report.POSITIONS)
def test_truth_refuses_confirmation_before_any_reads(tmp_path, position):
    with pytest.raises(ValueError, match="development seasons"):
        truth_loader.build_truth(position, tmp_path, seasons=[2023, 2024])


def plan():
    return {
        "schema": "correctness-integration-plan/v1",
        "source_sha": "1" * 40,
        "baseline_sha": "2" * 40,
        "data_release": "3" * 64,
        "image_digest": "sha256:" + "4" * 64,
        "candidate_heads": {"1608": "5" * 40, "1613": "6" * 40},
        "runs": [
            {
                "prefix": f"ab_runs/correctness/{kind}-{year}",
                "positions": positions,
                "seeds": list(report.SEEDS),
                "origin": year,
            }
            for year in report.ORIGINS
            for kind, positions in (
                ("affected", list(report.AFFECTED)),
                ("qb", ["QB"]),
                ("native", ["K", "DST"]),
            )
        ],
    }


def cell(position, year, seed, arm):
    changed = position in report.AFFECTED and arm != "baseline"
    row = {
        f"pred_{family}_x": [2.0 if changed and family == "attn_nn" else 1.0]
        for family in audit.FAMILIES
    }
    record = {
        "position": position,
        "origin": year,
        "seed": seed,
        "variant": arm,
        "source_sha": "1" * 40,
        "data_release": "3" * 64,
        "batch_job_id": f"{position}-{year}",
        "gpu": "NVIDIA L4",
        "tf32_matmul": True,
        "tf32_cudnn": True,
        "row_hash": "a" * 64,
        "truth_hash": "b" * 64,
        "prepared_hashes": {"X_train": "c" * 64},
        "inference_parity_max_absolute_error": {"pred_attn_nn_x": 0.0},
        "execution": {
            "regime": "eager",
            "device": "cuda:0",
            "seed": seed,
            "overrides": {"FF_AMP_DTYPE": "fp32"},
        },
        "trainers": [
            {
                "family": family,
                "device": "cuda:0",
                "amp": False,
                "graph": position != "K" or family != "attn_nn",
                "checkpoint_selection": {"epoch": 2},
            }
            for family in ("nn", "attn_nn")
        ],
        "cohorts": {
            name: {"status": "available", "cohort_hash": "d" * 64, "models": {}}
            for name in ("elite_top24", "weekly_reference_top24", report.DEPTH)
        },
    }
    score = 2.0 if changed else 1.0
    return audit.Verified(
        record,
        pd.DataFrame(row),
        {
            f"{cohort}:attn_nn": {"mae": score, "rmse": score, "bias": score}
            for cohort in report.COHORTS
        },
        {family: {"weight": torch.tensor([1.0])} for family in ("nn", "attn_nn")},
    )


def complete_cells():
    return [cell(*identity) for identity in sorted(report.expected_cells())]


def fixture_record(position="WR", arm="baseline"):
    targets = position_config(position).targets
    truth = pd.DataFrame(
        [
            {"player_id": player, "season": year, "week": 1, **{target: 2.0 for target in targets}}
            for year in [2021, 2022]
            for player in ["a", "b"]
        ]
    )
    available = pd.Series(True, index=truth.index)
    if position == "K":
        available.iloc[-1] = False
    truth = attach_comparison_actuals(truth, position, available)
    rows = truth[truth.season.eq(2022)].copy().reset_index(drop=True)
    for family in audit.FAMILIES:
        for target in targets:
            rows[f"pred_{family}_{target}"] = rows[target] + 0.2
        rows[f"pred_{family}_total"] = (
            predictions_to_fantasy_points(
                position, {t: rows[f"pred_{family}_{t}"].to_numpy() for t in targets}, "ppr"
            )
            if position == "K"
            else score_actual_components(rows, position, prefix=f"pred_{family}_")
        )
    rows["comparison_actual"] = comparison_actuals(rows, position)
    valid = rows[rows.comparison_actual.notna()].copy()
    valid["fantasy_points"] = valid.comparison_actual
    metrics = {}
    models = {}
    for family in audit.FAMILIES:
        value = audit._numbers(valid[f"pred_{family}_total"] - valid.comparison_actual)
        metrics[f"all:{family}"] = value
        metrics[f"elite_top24:{family}"] = value
        models[family] = value
    data = {"rows": rows.to_parquet(index=False)}
    pred = {t: (rows[t] + 0.2).to_numpy() for t in targets}
    actual = {t: rows[t].to_numpy() for t in targets}
    error = predictions_to_fantasy_points(position, pred, "ppr") - predictions_to_fantasy_points(
        position, actual, "ppr"
    )
    scores = audit._numbers(error)
    npz = io.BytesIO()
    np.savez_compressed(
        npz,
        **{f"prediction__{t}": v for t, v in pred.items()},
        **{f"truth__{t}": v for t, v in actual.items()},
    )
    data["npz"] = npz.getvalue()
    state = io.BytesIO()
    torch.save({"weight": torch.tensor([1.0])}, state)
    data["state"] = state.getvalue()
    record = {
        "position": position,
        "origin": 2022,
        "seed": 42,
        "source_sha": "1" * 40,
        "baseline_sha": "2" * 40,
        "batch_job_id": "job",
        "gpu": "NVIDIA L4",
        "tf32_matmul": True,
        "tf32_cudnn": True,
        "execution": {
            "regime": "eager",
            "device": "cuda:0",
            "seed": 42,
            "overrides": {"FF_AMP_DTYPE": "fp32"},
        },
        "prepared_hashes": {
            key: "a" * 64
            for key in [
                "train",
                "val",
                "test",
                "X_train",
                "X_val",
                "X_test",
                *[f"y_{s}/{t}" for s in ("train", "val", "test") for t in targets],
            ]
        },
        "row_hash": hashlib.sha256(
            pd.util.hash_pandas_object(rows[audit.KEYS], index=False).values.tobytes()
        ).hexdigest(),
        "truth_hash": hashlib.sha256(
            pd.util.hash_pandas_object(
                rows[[*audit.KEYS, "comparison_actual"]], index=False
            ).values.tobytes()
        ).hexdigest(),
        "rows": "rows",
        "metrics": metrics,
        "cohorts": {
            "elite_top24": {
                "status": "available",
                "n": len(valid),
                "cohort_hash": audit._identity(valid),
                "models": models,
            },
            "weekly_reference_top24": {
                "status": "unavailable",
                "n": None,
                "models": {},
                "reason": "pre2024",
            },
        },
        "inference_parity_passed": True,
        "inference_parity_max_absolute_error": {
            f"pred_{f}_{t}": 0.0 for f in audit.FAMILIES for t in (*targets, "total")
        },
        "trainers": [
            {
                "family": family,
                "device": "cuda:0",
                "amp": False,
                "graph": not (position == "K" and family == "attn_nn"),
                "stop_reason": "budget",
                "epochs_executed": 1,
                "validation_raw": "npz",
                "checkpoint": "state",
                "restored_scores": {k: scores[k] for k in ("mae", "rmse")},
                "checkpoint_selection": {
                    "epoch": 1,
                    "score": 1.0,
                    "validation_curve": [1.0],
                    "fixed_epochs": False,
                    "validation_metrics": {
                        f"val_fantasy_{k}_ppr": scores[k] for k in ("mae", "rmse")
                    },
                },
            }
            for family in ("nn", "attn_nn")
        ],
    }
    record.update(
        schema="count-correctness-integration/v1",
        evaluation_split={"role": "development", "season": 2022},
        candidate_prs=[1608, 1613],
        candidate_heads=plan()["candidate_heads"],
        data_producer_sha256="6" * 64,
        data_release=plan()["data_release"],
        saved_state_matches_restored=True,
        saved_inference_fresh=True,
        reuse={"fresh_training": True, "cache_hit": False, "reason": "fresh"},
        variant=arm,
        probability_mean="corrected" if arm in {"mean", "combined"} else "legacy",
        count_likelihood_implementation=(
            "src.shared.training.ztnb2_log_prob"
            if arm in {"precision", "combined"}
            else "src.tuning.correctness_legacy_count.ztnb2_log_prob"
        ),
    )
    record["execution"]["run_id"] = "cell-id"
    # Both players are in the prior-year elite pool. Only the first is a starter.
    for family in audit.FAMILIES:
        delta = valid[f"pred_{family}_total"] - valid.fantasy_points
        record["cohorts"]["elite_top24"]["models"][family]["bias"] = float(delta.mean())
    truth["depth_chart_rank"] = np.where(truth.player_id == "a", 1, 2)
    starters = valid if position in {"K", "DST"} else valid[valid.player_id.eq("a")]
    models = {}
    for family in audit.FAMILIES:
        errors = starters[f"pred_{family}_total"] - starters.fantasy_points
        models[family] = {**audit._numbers(errors), "bias": float(errors.mean())}
        record["metrics"][f"{report.DEPTH}:{family}"] = models[family]
    record["cohorts"][report.DEPTH] = {
        "cohort_hash": audit._identity(starters),
        "n": len(starters),
        "status": "available",
        "models": models,
    }
    gated = {
        "RB": ("receptions", "rushing_tds", "receiving_tds"),
        "WR": ("receptions", "receiving_tds"),
        "TE": ("receptions", "receiving_tds"),
    }.get(position, ())
    state = {"weight": torch.tensor([1.0])}
    state.update(
        {
            f"heads.{target}._ztnb_mean_version": torch.tensor(
                int(target == "receptions" and arm in {"mean", "combined"})
            )
            for target in gated
        }
    )
    buffer = io.BytesIO()
    record["ztnb_mean_versions"] = {
        key: val.item() for key, val in state.items() if key.endswith("_ztnb_mean_version")
    }
    torch.save(state, buffer)
    data["attn_state"] = buffer.getvalue()
    for trainer in record["trainers"]:
        trainer["checkpoint_selection"]["metric"] = "weighted_mae"
        trainer["checkpoint_selection"].update(score=0.2, validation_curve=[0.2])
        if trainer["family"] == "attn_nn":
            trainer["checkpoint"] = "attn_state"
            if position in report.AFFECTED:
                with np.load(io.BytesIO(data["npz"])) as original:
                    values = {name: original[name] for name in original.files}
                n = len(values["truth__receptions"])
                corrected = arm in {"mean", "combined"}
                mu = 3.4 if corrected else 4.4
                values.update(
                    prediction__receptions_value_mu=np.full(n, mu),
                    prediction__receptions_value_log_alpha=np.zeros(n),
                    prediction__receptions_gate_logit=np.zeros(n),
                )
                if corrected:
                    values["prediction__receptions_value_conditional_mean"] = np.full(n, 4.4)
                buffer = io.BytesIO()
                np.savez_compressed(buffer, **values)
                data["attn_npz"] = buffer.getvalue()
                trainer["validation_raw"] = "attn_npz"
                trainer["count_numerics"] = {
                    "n_positive": n,
                    "active_numerical_defect": False,
                    "production_device": "cuda:0",
                    "reference_device": "cpu",
                    "observed_ranges": {"mu": [mu, mu], "log_alpha": [0.0, 0.0]},
                    "errors": {
                        name: {"n_outside_tolerance": 0, "max_scaled_error": 0.0}
                        for name in ("log_probability", "d_mu", "d_log_alpha")
                    },
                }
    return record, truth, data


def mutate_attention_state(data, mutate):
    state = torch.load(io.BytesIO(data["attn_state"]), weights_only=True)
    mutate(state)
    buffer = io.BytesIO()
    torch.save(state, buffer)
    data["attn_state"] = buffer.getvalue()


def test_full_plan_requires_all_108_cells_without_overlap():
    assert len(report.expected_cells()) == 108
    assert report.validate_plan(plan()) == plan()
    incomplete = plan()
    incomplete["runs"].pop()
    with pytest.raises(ValueError, match="108-cell"):
        report.validate_plan(incomplete)
    overlapping = plan()
    overlapping["runs"].append(deepcopy(overlapping["runs"][0]))
    with pytest.raises(ValueError, match="Duplicate"):
        report.validate_plan(overlapping)


@pytest.mark.parametrize("year", report.ORIGINS)
def test_matching_development_manifest_is_independent_of_current_launcher_year(year, monkeypatch):
    monkeypatch.setenv("FF_DEVELOPMENT_SEASON", "2023" if year == 2022 else "2022")
    pinned = plan()
    planned = next(run for run in pinned["runs"] if run["origin"] == year)
    run = {
        "schema_version": 1,
        "spec": "src.tuning.ab_correctness_affected",
        "baseline": "baseline",
        "jobs": {p: f"job-{p}" for p in planned["positions"]},
        "positions": planned["positions"],
        "seeds": planned["seeds"],
        "image_sha": pinned["source_sha"],
        "image_digest": pinned["image_digest"],
        "variants": list(report.ARMS),
        "cuda_graph": "auto",
        "evaluation_splits": {a: {"role": "development", "season": year} for a in report.ARMS},
        "extra_env": {"FF_CORRECTNESS_ORIGIN": str(year), "FF_AMP_DTYPE": "fp32", "FF_FRESH": "1"},
    }
    report.verify_run(run, planned, pinned)
    run["evaluation_splits"]["combined"]["role"] = "retrospective"
    with pytest.raises(ValueError, match="development splits"):
        report.verify_run(run, planned, pinned)


def test_partial_depth_scores_only_known_starters_from_raw_ranks():
    record, truth, data = fixture_record("WR", "combined")
    truth["depth_chart_rank_raw"] = truth["depth_chart_rank"].where(truth.player_id.eq("a"))
    truth["depth_chart_rank"] = 1
    depth = record["cohorts"][report.DEPTH]
    depth.update(status="partial", unknown_membership=1)
    verified = report.verify_record(record, truth, data.__getitem__)
    assert verified.scores[f"{report.DEPTH}:attn_nn"]["n"] == 1
    depth["unknown_membership"] = 0
    with pytest.raises(ValueError, match="Depth starter coverage"):
        report.verify_record(record, truth, data.__getitem__)


def test_top24_does_not_backfill_missing_prior_players():
    record, truth, data = fixture_record("WR", "combined")
    retired = pd.concat([truth.iloc[:1]] * 23, ignore_index=True)
    retired["player_id"] = [f"prior-{i}" for i in range(23)]
    retired["actual_projected_total"] = 1000.0
    retired["receiving_yards"] = 10000.0
    truth = pd.concat([truth, retired], ignore_index=True)
    # Two current players tie for the last spot. The fixture wrongly includes both.
    with pytest.raises(ValueError, match="protected cohort"):
        report.verify_record(record, truth, data.__getitem__)


def test_record_cannot_relabel_a_different_origin():
    record, truth, data = fixture_record("K", "combined")
    record["evaluation_split"]["season"] = 2023
    with pytest.raises(ValueError, match="evaluation split"):
        report.verify_record(record, truth, data.__getitem__)


def test_worsening_metrics_do_not_veto_valid_technical_evidence():
    result = report.summarize(complete_cells())
    assert result["verification_passed"]
    assert result["metric_improvement_veto"] is False
    affected = next(r for r in result["comparisons"] if r["position"] == "WR")
    assert affected["deltas"]["all:mae"]["mean"] == 1.0
    assert affected["deltas"]["all:mae"]["ci95_seed_mean"] == [1.0, 1.0]
    assert set(result["weekly_reference_top24"]) == {"2022", "2023"}


@pytest.mark.parametrize("field", ["prediction", "prepared_hashes", "truth_hash"])
def test_changed_control_or_input_identity_fails(field):
    cells = complete_cells()
    changed = next(
        c for c in cells if c.record["position"] == "WR" and c.record["variant"] == "combined"
    )
    if field == "prediction":
        changed.rows["pred_nn_x"] += 1e-8
    elif field == "prepared_hashes":
        changed.record[field] = {"X_train": "e" * 64}
    else:
        changed.record[field] = "e" * 64
    assert not report.summarize(cells)["verification_passed"]


def test_corrected_observed_defect_fails_before_loading_weights():
    record, _, _ = fixture_record("WR", "combined")
    next(t for t in record["trainers"] if t["family"] == "attn_nn")["count_numerics"][
        "active_numerical_defect"
    ] = True
    with pytest.raises(ValueError, match="observed numerical defect"):
        report.verify_record(record, None, lambda entry: pytest.fail("read unexpected artifact"))


def test_content_addressed_manifest_tampering_is_rejected(tmp_path):
    original = b'{"ok": true}'
    digest = hashlib.sha256(original).hexdigest()
    key = f"ab_runs/test/evidence/{digest}-manifest.json"
    path = tmp_path / "objects" / key
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps({"ok": False}))
    archive = audit.Archive(tmp_path, "bucket", offline=True)
    with pytest.raises(ValueError, match="Checksum mismatch"):
        archive.read(key, digest=digest)


@pytest.mark.parametrize("position,arm", [(p, a) for p in report.POSITIONS for a in report.arms(p)])
def test_verification_preserves_original_receipts(position, arm):
    record, truth, data = fixture_record(position, arm)
    original = deepcopy(record)
    verified = report.verify_record(record, truth, data.__getitem__)
    assert verified.record == original == record
    assert verified.scores["all:nn"]["n"] == (1 if position == "K" else 2)


@pytest.mark.parametrize("position", report.AFFECTED)
@pytest.mark.parametrize("arm", report.ARMS)
def test_checkpoint_cannot_claim_a_different_reception_mean_arm(position, arm):
    record, truth, data = fixture_record(position, arm)
    wrong = 0 if arm in {"mean", "combined"} else 1
    mutate_attention_state(
        data,
        lambda state: state.update({"heads.receptions._ztnb_mean_version": torch.tensor(wrong)}),
    )
    with pytest.raises(ValueError, match="checkpoint.*expectation"):
        report.verify_record(record, truth, data.__getitem__)


@pytest.mark.parametrize("case", ["missing", "extra", "poisson", "nonscalar", "fractional"])
def test_exact_checkpoint_target_loss_map_is_required(case):
    record, truth, data = fixture_record("WR", "mean")

    def change(state):
        if case == "missing":
            del state["heads.receptions._ztnb_mean_version"]
        elif case == "extra":
            state["heads.fumbles_lost._ztnb_mean_version"] = torch.tensor(0)
        elif case == "poisson":
            state["heads.receiving_tds._ztnb_mean_version"] = torch.tensor(1)
        else:
            state["heads.receptions._ztnb_mean_version"] = torch.tensor(
                [1, 1] if case == "nonscalar" else 0.5
            )

    mutate_attention_state(data, change)
    with pytest.raises(ValueError, match="checkpoint.*expectation"):
        report.verify_record(record, truth, data.__getitem__)


@pytest.mark.parametrize("position", ["QB", "K", "DST"])
def test_control_checkpoint_cannot_add_a_corrected_count_head(position):
    record, truth, data = fixture_record(position, "combined")
    mutate_attention_state(
        data, lambda state: state.update({"heads.receptions._ztnb_mean_version": torch.tensor(1)})
    )
    with pytest.raises(ValueError, match="checkpoint.*expectation"):
        report.verify_record(record, truth, data.__getitem__)


@pytest.mark.parametrize("arm", report.ARMS)
def test_swapped_likelihood_implementation_is_rejected(arm):
    record, truth, data = fixture_record("WR", arm)
    record["count_likelihood_implementation"] = (
        "src.tuning.correctness_legacy_count.ztnb2_log_prob"
        if arm in {"precision", "combined"}
        else "src.shared.training.ztnb2_log_prob"
    )
    with pytest.raises(ValueError, match="likelihood implementation"):
        report.verify_record(record, truth, data.__getitem__)


@pytest.mark.parametrize("family", ["nn", "attn_nn"])
def test_changed_checkpoint_selection_policy_is_rejected(family):
    record, truth, data = fixture_record()
    next(t for t in record["trainers"] if t["family"] == family)["checkpoint_selection"][
        "metric"
    ] = "fantasy_rmse"
    with pytest.raises(ValueError, match="weighted_mae"):
        report.verify_record(record, truth, data.__getitem__)


def test_missing_cells_and_mixed_source_fail():
    cells = complete_cells()
    assert not report.summarize(cells[:-1])["verification_passed"]
    changed = next(c for c in cells if c.record["variant"] == "combined")
    changed.record["source_sha"] = "e" * 40
    assert not report.summarize(cells)["verification_passed"]


def test_completed_cell_binds_evidence_to_the_finished_attempt(tmp_path):
    from src.evaluation.records import record_for_result
    from src.prediction.bundle import canonical_json

    archive = audit.Archive(tmp_path, "fixture", offline=True)
    pinned = plan()
    run = pinned["runs"][0]
    prefix = run["prefix"] + "/"
    record, truth, data = fixture_record("WR", "combined")
    scope = prefix + "evidence/WR-combined-42/"

    def put(name, payload):
        digest = hashlib.sha256(payload).hexdigest()
        key = f"{scope}{digest}-{name}"
        dest = archive.root / "objects" / key
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(payload)
        return {"uri": f"s3://{archive.bucket}/{key}", "bytes": len(payload), "sha256": digest}

    record["rows"] = put("predictions.parquet", data["rows"])
    for trainer in record["trainers"]:
        for field in ("checkpoint", "validation_raw"):
            trainer[field] = put(field, data[trainer[field]])
    # An interrupted Spot attempt may leave a second manifest without its cell JSON.
    put("manifest.json", b"{}")
    digest = put("manifest.json", canonical_json(record).encode())["sha256"]
    repair = {
        "origin": record["origin"],
        "trainer_count": 2,
        "weekly_reference_available": 0,
        **{f"manifest_sha256_{i}": int(digest[8 * i : 8 * i + 8], 16) for i in range(8)},
    }
    evaluation = record_for_result(
        "WR",
        {
            "run_id": record["execution"]["run_id"],
            "dataset_id": record["data_release"],
            "code_id": record["source_sha"],
            "execution": record["execution"],
            "model_bundle_ids": {family: "a" * 64 for family in audit.FAMILIES},
        },
    ).to_dict()
    summary = {
        **{name: record[name] for name in ("position", "variant", "seed", "reuse")},
        "evaluation_split": dict(record["evaluation_split"]),
        "ok": True,
        "fixed_epochs": None,
        "provenance": {"git_sha": record["source_sha"]},
        "metrics": {**record["metrics"], "repair": repair},
        "evaluation_record": evaluation,
    }
    target = tmp_path / "objects" / prefix / "cells/WR-combined-42.json"
    target.parent.mkdir(parents=True)

    def verify():
        target.write_text(json.dumps(summary))
        return report._completed_cell(
            archive,
            pinned,
            prefix,
            {"jobs": {"WR": record["batch_job_id"]}},
            run["origin"],
            ("WR", 42, "combined"),
            record["data_producer_sha256"],
            truth,
        )

    assert len(verify().scores) == 12
    summary["evaluation_split"]["season"] = 2025
    with pytest.raises(ValueError, match="evaluation split"):
        verify()
    summary["evaluation_split"]["season"] = 2022
    evaluation["model_bundle_ids"].pop("ridge")
    with pytest.raises(ValueError, match="bundles"):
        verify()
    repair["manifest_sha256_0"] ^= 1
    with pytest.raises(ValueError, match="Missing offline object"):
        verify()
