"""Unit tests for src/tuning/aggregate_results.py.

S3 is mocked — the tests exercise the merge + format logic against local
fixture files.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from unittest.mock import patch

import pytest

from src.tuning import aggregate_results
from src.tuning.tune_nn_storage import nn_protocol, resolve_batch_storage_versions

pytestmark = pytest.mark.unit


def _write_pos_result(tmp_path, pos, val_loss, d_model, n_heads, lr):
    """Drop a tune_nn_{pos}_results.json into ``tmp_path``."""
    payload = {
        pos: {
            "best_trial": 0,
            "best_val_loss": val_loss,
            "storage_version": "scheduler_v2",
            "best_params": {
                "attn_d_model": d_model,
                "attn_n_heads": n_heads,
                "attn_lr": lr,
                "nn_backbone_layers": [128, 64],
            },
            "n_trials": 30,
            "elapsed_seconds": 1234.5,
        }
    }
    path = tmp_path / f"tune_nn_{pos.lower()}_results.json"
    path.write_text(json.dumps(payload))
    return str(path)


def test_merge_results_combines_multiple_positions(tmp_path):
    p1 = _write_pos_result(tmp_path, "QB", 100.5, 32, 2, 0.001)
    p2 = _write_pos_result(tmp_path, "RB", 80.2, 24, 4, 0.0005)
    merged = aggregate_results._merge_results([p1, p2])
    assert set(merged) == {"QB", "RB"}
    assert merged["QB"]["best_val_loss"] == 100.5
    assert merged["RB"]["best_params"]["attn_d_model"] == 24


def test_position_file_cannot_supply_a_missing_position(tmp_path):
    path = tmp_path / "tune_nn_qb_results.json"
    path.write_text(json.dumps({"QB": {}, "K": {}}))
    with pytest.raises(ValueError, match="exactly one tuning result"):
        aggregate_results._merge_results([str(path)])


def test_merge_results_skips_non_dict_payloads(tmp_path, capsys):
    """Malformed file (not a top-level dict) is warned about, not raised."""
    bad = tmp_path / "tune_nn_qb_results.json"
    bad.write_text(json.dumps(["a", "b"]))  # list, not dict
    good = _write_pos_result(tmp_path, "RB", 80.0, 24, 2, 0.001)
    merged = aggregate_results._merge_results([str(bad), good])
    assert "QB" not in merged
    assert "RB" in merged
    assert "skipping" in capsys.readouterr().out


def test_merge_results_skips_truncated_json(tmp_path, capsys):
    """Truncated S3 upload yields invalid JSON. The aggregator must warn +
    skip rather than aborting the whole step — one Spot failure shouldn't
    block the rest of the positions' results."""
    bad = tmp_path / "tune_nn_qb_results.json"
    bad.write_text('{"QB": {"best_val_loss": 100.5, "best_par')  # truncated mid-key
    good = _write_pos_result(tmp_path, "RB", 80.0, 24, 2, 0.001)
    merged = aggregate_results._merge_results([str(bad), good])
    assert "QB" not in merged
    assert "RB" in merged
    out = capsys.readouterr().out
    assert "invalid JSON" in out
    assert "tune_nn_qb_results.json" in out


def test_format_markdown_summary_includes_each_position():
    merged = {
        "QB": {
            "best_val_loss": 100.5,
            "best_trial": 7,
            "n_trials": 30,
            "elapsed_seconds": 1234.5,
            "best_params": {"attn_d_model": 32, "attn_n_heads": 2, "attn_lr": 0.001},
        },
        "RB": {
            "best_val_loss": 80.2,
            "best_trial": 12,
            "n_trials": 30,
            "elapsed_seconds": 1000.0,
            "best_params": {"attn_d_model": 24, "attn_n_heads": 4, "attn_lr": 0.0005},
        },
    }
    s = aggregate_results._format_markdown_summary(merged)
    assert "| QB |" in s
    assert "| RB |" in s
    assert "100.5" in s
    # Markdown table header is present.
    assert "| Position |" in s
    # Compact param fingerprint format: "d_model / n_heads / lr".
    assert "32 / 2 / 0.001" in s
    assert "24 / 4 / 0.0005" in s
    assert "combined_loss" in s


def test_format_summary_labels_reported_objective_without_selecting_a_trial():
    entry = {
        "objective_metric": "fantasy_rmse_ppr",
        "best_validation_rmse": 6.25,
        "best_val_loss": 99.0,
        "best_trial": 12,
    }
    before = dict(entry)
    text = aggregate_results._format_markdown_summary({"WR": entry})
    assert "fantasy_rmse_ppr | 6.2500 | 12" in text
    assert "99.0000" not in text
    assert entry == before


def test_format_markdown_summary_handles_empty_input():
    s = aggregate_results._format_markdown_summary({})
    assert "No per-position results" in s


def test_collect_local_files_skips_missing(tmp_path, capsys):
    """Position with no file is skipped with a warning, not an error."""
    _write_pos_result(tmp_path, "QB", 100.0, 32, 2, 0.001)
    paths = aggregate_results._collect_local_files(str(tmp_path), ["QB", "RB"])
    assert len(paths) == 1
    assert "qb" in paths[0]
    assert "WARNING" in capsys.readouterr().out


def test_download_skips_404(tmp_path, capsys):
    """If S3 returns 404 for one position the aggregator continues rather
    than aborting — a single Spot failure shouldn't block the rest."""
    from botocore.exceptions import ClientError

    fake_s3 = type("FakeS3", (), {})()
    calls = []

    def _download(bucket, key, local_path):
        calls.append(key)
        if "qb" in key:
            # Pretend QB's file is missing.
            raise ClientError({"Error": {"Code": "404"}}, "GetObject")
        # Write a stub for RB so the function returns it.
        with open(local_path, "w") as f:
            json.dump({"RB": {"best_val_loss": 1.0}}, f)

    fake_s3.download_file = _download

    with patch("boto3.client", return_value=fake_s3):
        paths = aggregate_results._download_from_s3(
            "bucket", ["QB", "RB"], str(tmp_path), "scheduler_v3_fp_rmse_ppr_v1"
        )
    assert len(paths) == 1
    assert "rb" in paths[0]
    assert calls == [
        "tune_nn/scheduler_v3_fp_rmse_ppr_v1/qb/results.json",
        "tune_nn/scheduler_v3_fp_rmse_ppr_v1/rb/results.json",
    ]
    out = capsys.readouterr().out
    assert "no results at s3" in out


def test_download_from_s3_uses_requested_search_space_version(tmp_path):
    fake_s3 = type("FakeS3", (), {})()
    calls = []

    def _download(bucket, key, local_path):
        calls.append(key)
        with open(local_path, "w") as f:
            json.dump({"QB": {"best_val_loss": 1.0}}, f)

    fake_s3.download_file = _download

    with patch("boto3.client", return_value=fake_s3):
        aggregate_results._download_from_s3(
            "bucket", ["QB"], str(tmp_path), "scheduler_v3_fp_rmse_ppr_v1_mps_graph"
        )

    assert calls == ["tune_nn/scheduler_v3_fp_rmse_ppr_v1_mps_graph/qb/results.json"]


def test_aggregate_defaults_cover_all_attention_positions():
    assert aggregate_results.ALL_TUNABLE_POSITIONS == ("QB", "RB", "WR", "TE", "K", "DST")


@pytest.mark.parametrize("aggregator", ["aggregate_results", "aggregate_scheduler"])
def test_remote_download_requires_bucket(monkeypatch, capsys, aggregator):
    from src.tuning import aggregate_scheduler

    monkeypatch.setattr("sys.argv", [aggregator])
    monkeypatch.delenv("FF_S3_BUCKET", raising=False)
    monkeypatch.delenv("S3_BUCKET", raising=False)
    monkeypatch.setattr("boto3.client", lambda *a, **kw: pytest.fail("unexpected AWS request"))
    with pytest.raises(SystemExit) as exc:
        (aggregate_results if aggregator == "aggregate_results" else aggregate_scheduler).main()
    assert exc.value.code == 2
    assert "S3_BUCKET or supply --bucket" in capsys.readouterr().err


def test_main_writes_merged_and_summary(tmp_path, monkeypatch):
    """End-to-end --no-s3 happy path: writes the merged JSON + GITHUB_STEP_SUMMARY."""
    monkeypatch.delenv("FF_S3_BUCKET", raising=False)
    monkeypatch.delenv("S3_BUCKET", raising=False)
    _write_pos_result(tmp_path, "QB", 100.0, 32, 2, 0.001)
    _write_pos_result(tmp_path, "RB", 80.0, 24, 4, 0.0005)

    output = tmp_path / "out.json"
    summary = tmp_path / "summary.md"

    monkeypatch.setattr(
        "sys.argv",
        [
            "aggregate_results",
            "--positions",
            "QB",
            "RB",
            "--no-s3",
            "--search-space-version",
            "scheduler_v2",
            "--local-dir",
            str(tmp_path),
            "--output",
            str(output),
            "--summary-output",
            str(summary),
        ],
    )
    aggregate_results.main()

    assert output.exists()
    merged = json.loads(output.read_text())
    assert set(merged) == {"QB", "RB"}

    assert summary.exists()
    text = summary.read_text()
    assert "| QB |" in text
    assert "| RB |" in text


def _development_result(pos, origin=2023, release="a" * 64):
    protocol = nn_protocol(origin, release, 42, 0 if pos in {"K", "DST"} else 24)
    return {
        pos: {
            "search_protocol": protocol,
            "storage_version": resolve_batch_storage_versions(
                [pos], release=release, origin=origin
            )[pos],
            "objective_metric": "fantasy_rmse_ppr",
            "scoring_format": "ppr",
            "best_validation_rmse": 1.0,
        }
    }


def test_batch_origin_needs_release_or_dispatch_before_download(monkeypatch):
    monkeypatch.setenv("S3_BUCKET", "test-bucket")
    monkeypatch.delenv("FF_DATA_RELEASE", raising=False)
    monkeypatch.delenv("FF_TUNE_RUN_ID", raising=False)
    monkeypatch.setattr(
        "sys.argv", ["aggregate_results", "--batch-cuda-graph", "true", "--origin", "2022"]
    )
    with (
        patch.object(aggregate_results, "_download_from_s3") as download,
        pytest.raises(SystemExit),
    ):
        aggregate_results.main()
    download.assert_not_called()


@pytest.mark.parametrize(
    "kind", ["legacy", "wrong_year", "wrong_release", "wrong_recipe", "stale_version"]
)
def test_collection_rejects_uniform_but_incompatible_results(tmp_path, monkeypatch, kind):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("FF_DATA_RELEASE", "a" * 64)
    for pos in ("QB", "WR"):
        result = _development_result(pos)
        entry = result[pos]
        if kind == "legacy":
            del entry["search_protocol"]
        elif kind == "wrong_year":
            result = _development_result(pos, origin=2022)
        elif kind == "wrong_release":
            result = _development_result(pos, release="b" * 64)
        elif kind == "wrong_recipe":
            entry["search_protocol"]["validation_seasons"] = [2024]
        else:
            entry["storage_version"] = "scheduler_v2"
        (tmp_path / f"tune_nn_{pos.lower()}_results.json").write_text(json.dumps(result))
    monkeypatch.setattr(
        "sys.argv", ["aggregate_results", "--no-s3", "--positions", "QB", "WR", "--origin", "2023"]
    )
    with pytest.raises(ValueError):
        aggregate_results.main()
    assert not (tmp_path / "tune_nn_results.json").exists()


def test_workflow_retries_preserve_only_same_dispatch_successes(tmp_path, monkeypatch):
    import yaml
    from botocore.exceptions import ClientError

    workflow = Path(__file__).resolve().parents[2] / ".github/workflows/retune-nn-batch.yml"
    assert yaml.safe_load(workflow.read_text())["env"]["FF_TUNE_RUN_ID"] == "${{ github.run_id }}"
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("FF_DATA_RELEASE", raising=False)
    monkeypatch.setenv("FF_TUNE_RUN_ID", "123")
    monkeypatch.setenv("S3_BUCKET", "test-bucket")
    monkeypatch.setattr(
        "sys.argv", ["aggregate_results", "--batch-cuda-graph", "true", "--positions", "QB", "K"]
    )
    files = {
        "tune_nn/runs/123/qb/results.json": _development_result("QB"),
        "tune_nn/runs/122/k/results.json": _development_result("K"),
    }

    def download(bucket, key, path):
        if key not in files:
            raise ClientError({"Error": {"Code": "404"}}, "GetObject")
        Path(path).write_text(json.dumps(files[key]))

    with patch("boto3.client") as s3:
        s3.return_value.download_file.side_effect = download
        with pytest.raises(ValueError, match="Incomplete"):
            aggregate_results.main()
        files["tune_nn/runs/123/k/results.json"] = _development_result("K")
        aggregate_results.main()
        result = tmp_path / "tune_nn_results.json"
        assert set(json.loads(result.read_text())) == {"QB", "K"}
        result.unlink()
        aggregate_results.main()
        assert set(json.loads(result.read_text())) == {"QB", "K"}


@pytest.mark.parametrize("scope", ["full", "history"])
def test_collection_rejects_wrong_reception_law_unless_explicit(monkeypatch, tmp_path, scope):
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("FF_TUNE_RUN_ID", raising=False)
    monkeypatch.delenv("TUNE_NN_STORAGE_VERSION", raising=False)
    monkeypatch.setenv("FF_DATA_RELEASE", "a" * 64)
    result = _development_result("WR")
    # Same data, seeds, origin and execution mode, but a v4 reception recipe.
    legacy = resolve_batch_storage_versions(["QB"], scope=scope, release="a" * 64)["QB"]
    result["WR"]["storage_version"] = legacy
    (tmp_path / "tune_nn_wr_results.json").write_text(json.dumps(result))
    args = ["aggregate_results", "--no-s3", "--positions", "WR", "--origin", "2023"]
    monkeypatch.setattr("sys.argv", args)
    with pytest.raises(ValueError, match="study root for WR"):
        aggregate_results.main()
    assert not (tmp_path / "tune_nn_results.json").exists()
    monkeypatch.setattr("sys.argv", [*args, "--search-space-version", legacy])
    aggregate_results.main()
    assert json.loads((tmp_path / "tune_nn_results.json").read_text()) == result
